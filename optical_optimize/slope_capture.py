"""Record uncontacted-lighting PWM perturbations as replayable BGR8 stacks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

from hardware.led_protocol import LedSettings
from optical_optimize.__main__ import ACQUISITIONS, CONFIG, ROOT, create_run, load_camera_settings, load_preset
from optical_optimize.devices import camera_readback, camera_session, open_strip, send_pwm
from utils.config import load_config_sections


OLD_PRESET = ROOT / "optical_optimize/lightfield1_preset.json"
NEW_PRESET = ACQUISITIONS / "legacy/reference_20261123/preset.json"
RGB = ("R", "G", "B")


def write_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    contents = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    temporary.write_text(contents, encoding="utf-8")
    temporary.replace(path)


def plan_states(
    presets: dict[str, np.ndarray], restore: np.ndarray, fraction: float, seed: int
) -> tuple[list[dict], dict]:
    """Plan random channel order and alternating signs using integer PWM counts."""
    rng = np.random.default_rng(seed)
    order = [str(name) for name in rng.permutation(list(presets))]
    plans = [{"preset": None, "kind": "reference", "state": "session_before", "pwm": restore}]
    channel_orders = {}
    for name in order:
        baseline = presets[name]
        channels = np.argwhere(baseline > 0)
        channels = channels[rng.permutation(len(channels))]
        channel_orders[name] = []
        plans.append({
            "preset": name, "kind": "dark", "state": "dark", "pwm": np.zeros_like(baseline),
        })
        plans.append({"preset": name, "kind": "noise", "state": "noise", "pwm": baseline})
        for led, channel in channels:
            led, channel = int(led), int(channel)
            value = int(baseline[led, channel])
            if value == 255:
                raise ValueError(f"预设 {name} 的灯珠 {led} {RGB[channel]} 为 255，须为对称扰动保留上调空间")
            step = min(value, 255 - value, max(1, int(math.floor(fraction * value + .5))))
            first_plus = bool(rng.integers(2))
            channel_orders[name].append({
                "led": led, "rgb_index": channel, "rgb": RGB[channel],
                "baseline_pwm": value, "step_pwm": step,
                "plus_pwm": value + step, "minus_pwm": value - step,
                "effective_pwm_fraction": step / value, "first_plus": first_plus,
            })
        plans.append({"preset": name, "kind": "channel_blocks", "state": "blocks", "pwm": baseline})
        plans.append({"preset": name, "kind": "end", "state": "baseline_end", "pwm": baseline})
    plans.append({"preset": None, "kind": "reference", "state": "session_after", "pwm": restore})
    return plans, {"preset_order": order, "channels": channel_orders}


def expanded_states(plans: list[dict], channel_plan: dict, repeats: int):
    for plan in plans:
        if plan["kind"] != "channel_blocks":
            yield plan
            continue
        baseline = plan["pwm"]
        for channel in channel_plan[plan["preset"]]:
            led, rgb_index = channel["led"], channel["rgb_index"]
            plus, minus = baseline.copy(), baseline.copy()
            plus[led, rgb_index], minus[led, rgb_index] = channel["plus_pwm"], channel["minus_pwm"]
            for repeat in range(repeats):
                plus_first = channel["first_plus"] if repeat % 2 == 0 else not channel["first_plus"]
                perturbations = (("plus", plus), ("minus", minus))
                if not plus_first:
                    perturbations = perturbations[::-1]
                states = (
                    ("baseline_before", baseline), *perturbations, ("baseline_after", baseline),
                )
                for state, pwm in states:
                    yield {
                        "preset": plan["preset"], "kind": "probe", "state": state,
                        "channel": channel, "repeat": repeat, "pwm": pwm,
                    }


def capture_state(cap, device, layout, out: Path, plan: dict, index: int,
                  frame_count: int, discard_frames: int, settle: float,
                  expected_shape: tuple[int, ...] | None) -> tuple[dict, tuple[int, ...]]:
    """Switch PWM, discard settling frames, then store each decoded BGR8 frame."""
    filename = f"states/{index:05d}_{plan['preset'] or 'session'}_{plan['state']}.npy"
    record = {key: value for key, value in plan.items() if key != "pwm"}
    record.update({
        "index": index, "file": filename, "pwm_rgb": plan["pwm"].tolist(),
        "requested_frames": frame_count, "frame_times_unix_ns": [], "frame_times_monotonic_ns": [],
        "command_started_unix_ns": time.time_ns(),
    })
    frames = None
    read_count = 0
    discarded = 0
    try:
        send_pwm(device, layout, plan["pwm"])
        record["command_ack_unix_ns"] = time.time_ns()
        deadline = time.monotonic() + settle
        while discarded < discard_frames or time.monotonic() < deadline:
            if not cap.grab():
                raise RuntimeError("清空相机队列时读取失败")
            discarded += 1
        for _ in range(frame_count):
            ok, frame = cap.read()
            unix_ns, monotonic_ns = time.time_ns(), time.monotonic_ns()
            if not ok or frame is None:
                raise RuntimeError("相机读取失败")
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("相机需要返回 BGR8 图像")
            if expected_shape is None:
                expected_shape = frame.shape
            if frame.shape != expected_shape:
                raise ValueError("采集过程中相机分辨率发生变化")
            if frames is None:
                frames = np.empty((frame_count, *expected_shape), dtype=np.uint8)
            frames[read_count] = frame
            read_count += 1
            record["frame_times_unix_ns"].append(unix_ns)
            record["frame_times_monotonic_ns"].append(monotonic_ns)
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if read_count:
            temporary = out / (filename + ".tmp")
            with temporary.open("wb") as handle:
                np.save(handle, frames[:read_count], allow_pickle=False)
            temporary.replace(out / filename)
        else:
            record["file"] = None
        record["discarded_frames"] = discarded
        record["captured_frames"] = read_count
        record["complete"] = read_count == frame_count
        with (out / "states.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record, expected_shape


def run_capture(args: argparse.Namespace) -> Path:
    camera = load_camera_settings(args.config, args.camera)
    (led_section,) = load_config_sections(args.config, "led_controller")
    layout = LedSettings.from_mapping(led_section).layout
    paths = {"old": args.old_preset, "new": args.new_preset}
    presets = {name: load_preset(path, layout) for name, path in paths.items()}
    restore = load_preset(args.restore_preset, layout)
    plans, ordering = plan_states(presets, restore, args.fraction, args.seed)
    states = list(expanded_states(plans, ordering["channels"], args.repeats))
    out = create_run(args.output, directory=ACQUISITIONS)
    (out / "states").mkdir()
    manifest = {
        "format_version": 1,
        "status": "initializing",
        "pixel_format": "BGR8",
        "array_shape": "(frames, height, width, 3)",
        "states_file": "states.jsonl",
        "config": str(args.config.resolve()),
        "camera_requested": asdict(camera),
        "layout": asdict(layout),
        "presets": {name: {"path": str(paths[name].resolve()), "pwm_rgb": pwm.tolist()}
                    for name, pwm in presets.items()},
        "restore_preset": {"path": str(args.restore_preset.resolve()), "pwm_rgb": restore.tolist()},
        "requested_pwm_fraction": args.fraction,
        "fraction_interpretation": "fraction of PWM command; optical power change not measured",
        "noise_frames": args.noise_frames,
        "frames_per_state": args.frames,
        "discard_frames": args.discard_frames,
        "settle_seconds": args.settle,
        "repeats": args.repeats,
        "seed": args.seed,
        "ordering": ordering,
        "planned_states": len(states),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out / "manifest.json"
    write_manifest(manifest_path, manifest)
    with camera_session(camera) as cap:
        manifest["camera_readback"] = camera_readback(cap)
        write_manifest(manifest_path, manifest)
        with open_strip(args.port) as device:
            failure = None
            try:
                manifest["status"] = "capturing"
                write_manifest(manifest_path, manifest)
                shape = None
                for index, state in enumerate(states):
                    count = args.noise_frames if state["kind"] == "noise" else args.frames
                    _, shape = capture_state(cap, device, layout, out, state, index, count,
                                             args.discard_frames, args.settle, shape)
                    if state["kind"] != "probe" or state["state"] == "baseline_after":
                        channel = state.get("channel")
                        detail = ""
                        if channel:
                            detail = f" LED {channel['led']} {channel['rgb']} 第 {state['repeat'] + 1} 块"
                        print(f"{index + 1}/{len(states)} {state['preset'] or 'session'} "
                              f"{state['state']}{detail}", flush=True)
                manifest["status"] = "complete"
            except BaseException as error:
                failure = error
                interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
                manifest["status"] = "interrupted" if interrupted else "failed"
                manifest["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                previous_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
                previous_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
                try:
                    send_pwm(device, layout, restore)
                    manifest["restore"] = "acknowledged"
                    print(f"灯带已恢复 {args.restore_preset}", flush=True)
                except Exception as error:
                    manifest["restore"] = f"failed: {error}"
                    if failure is None:
                        manifest["status"] = "restore_failed"
                    print(f"恢复灯带失败：{error}", file=sys.stderr, flush=True)
                    if failure is None:
                        raise
                finally:
                    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
                    write_manifest(manifest_path, manifest)
                    signal.signal(signal.SIGINT, previous_int)
                    signal.signal(signal.SIGTERM, previous_term)
    return out


def terminate(signum, _frame) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description="采集两个预设的逐通道 PWM 微扰 BGR8 图像")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--camera", type=int)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--old-preset", type=Path, default=OLD_PRESET)
    parser.add_argument("--new-preset", type=Path, default=NEW_PRESET)
    parser.add_argument("--restore-preset", type=Path, default=NEW_PRESET)
    parser.add_argument("--fraction", type=float, default=.05)
    parser.add_argument("--noise-frames", type=int, default=200)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--discard-frames", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--settle", type=float, default=.15)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()
    if not (math.isfinite(args.fraction) and 0 < args.fraction <= 1
            and args.noise_frames > 0 and args.frames > 0 and args.discard_frames >= 0
            and args.repeats > 0 and math.isfinite(args.settle) and args.settle >= 0
            and args.seed >= 0):
        parser.error("比例须在 (0, 1]，帧数及重复数须为正，丢帧、等待时间和随机种子须非负")
    previous_term = signal.signal(signal.SIGTERM, terminate)
    try:
        output = run_capture(args)
        print(f"采集记录：{output}")
    except (ValueError, RuntimeError, OSError, KeyError, cv2.error) as error:
        parser.exit(1, f"采集失败：{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "采集已中断\n")
    finally:
        signal.signal(signal.SIGTERM, previous_term)


if __name__ == "__main__":
    main()
