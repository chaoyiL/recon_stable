"""Send complete LED frames and read the Arduino refresh acknowledgement."""

from contextlib import contextmanager
from pathlib import Path
import time

import serial

from hardware.led_presets import load_led_preset, resolve_lightfield
from hardware.led_protocol import BAUD, encode_frame


@contextmanager
def open_strip(port: str):
    """Wait for the Arduino to finish its serial reset before writing."""
    with serial.Serial(port, BAUD, timeout=1, write_timeout=1, exclusive=True) as device:
        time.sleep(2)
        yield device


def write_frame(device: serial.Serial, frame: bytes) -> bytes:
    device.reset_input_buffer()
    if device.write(frame) != len(frame):
        raise serial.SerialTimeoutException("灯带串口发送了不完整的数据帧")
    return device.read(1)


def send_frame(device: serial.Serial, frame: bytes) -> None:
    ack = write_frame(device, frame)
    if ack != b"K":
        raise RuntimeError(f"灯带未确认刷新，串口应答 {ack!r}")


def apply_lightfield(config: Path, selection: str | None = None, *, port: str | None = None) -> Path | None:
    path, configured_port = resolve_lightfield(config, selection)
    if path is None:
        return None
    preset = load_led_preset(path)
    frame = encode_frame(preset.layout, preset.colors)
    with open_strip(port or configured_port) as device:
        send_frame(device, frame)
    return path
