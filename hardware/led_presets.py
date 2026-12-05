"""Resolve lightfield presets and load their exact wire-level RGB values."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path

from hardware.led_protocol import LAYOUT_FIELDS, LedColor, LedLayout, encode_frame
from utils.config import ConfigError, load_config


@dataclass(frozen=True)
class LedPreset:
    path: Path
    layout: LedLayout
    colors: tuple[LedColor, ...]


def load_led_preset(path: Path) -> LedPreset:
    """Load a v1 preset whose layout and PWM values have already been measured."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("format_version")) is not int or data["format_version"] != 1:
        raise ValueError(f"灯光预设版本无效: {path}")
    raw_layout = data.get("layout")
    if not isinstance(raw_layout, dict) or raw_layout.keys() != set(LAYOUT_FIELDS):
        raise ValueError(f"灯光预设必须记录完整灯珠布局: {path}")
    layout = LedLayout.from_mapping(raw_layout)
    pwm = data.get("pwm_rgb")
    if not isinstance(pwm, list) or any(not isinstance(rgb, list) or len(rgb) != 3 for rgb in pwm):
        raise ValueError(f"灯光预设必须为每颗有效灯珠记录三个 RGB PWM 值: {path}")
    colors = tuple((*rgb, 100) for rgb in pwm)
    encode_frame(layout, colors)
    return LedPreset(path, layout, colors)


def resolve_lightfield(config_path: Path, selection: str | None = None) -> tuple[Path | None, str]:
    """Resolve a configured preset name, an explicit file or the startup default."""
    config_path = config_path.expanduser().resolve()
    settings = load_config(config_path).get("lightfield", {})
    if not isinstance(settings, Mapping):
        raise ConfigError("lightfield 必须是字典")
    port = settings.get("port", "/dev/ttyACM0")
    aliases = settings.get("presets", {})
    if not isinstance(port, str) or not port.strip():
        raise ConfigError("lightfield.port 必须是非空串口名称")
    if not isinstance(aliases, Mapping):
        raise ConfigError("lightfield.presets 必须是字典")
    if selection is not None and selection not in aliases:
        return Path(selection).expanduser().resolve(), port
    raw = aliases[selection] if selection is not None else settings.get("default_preset")
    if raw is None and selection is None:
        return None, port
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError("光场预设必须是非空文件路径")
    path = Path(raw).expanduser()
    return (config_path.parent / path).resolve(), port
