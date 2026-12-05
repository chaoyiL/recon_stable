"""Fingerprints for frozen calibration inputs and legacy configurations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from utils.config import load_config


CONFIG_SCOPE = 'resolved_config_excluding_video_evaluation_v1'


def calibration_config_sha256(path: str | Path) -> str:
    """Hash the fully resolved configuration except video-only evaluation settings."""
    config = load_config(path)
    config.pop('video_evaluation', None)
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def matches_legacy_config(path: str | Path, expected_sha256: str) -> bool:
    """Verify old byte hashes, including files with a newly added video section.

    A removed section is accepted only when the remaining original bytes hash
    exactly to the recorded legacy value. Adjacent blank/comment lines may
    belong to either the old file or the newly added section.
    """
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() == expected_sha256:
        return True
    try:
        text = content.decode('utf-8')
        root = yaml.compose(text)
    except (UnicodeDecodeError, yaml.YAMLError):
        return False
    if not isinstance(root, yaml.MappingNode):
        return False
    nodes = root.value
    indices = [i for i, (key, _) in enumerate(nodes) if key.value == 'video_evaluation']
    if len(indices) != 1:
        return False
    index = indices[0]
    start = nodes[index][0].start_mark.line
    lines = text.splitlines(keepends=True)
    end = nodes[index + 1][0].start_mark.line if index + 1 < len(nodes) else len(lines)
    if end <= start:
        return False
    starts = [start]
    while starts[-1] > 0:
        previous = lines[starts[-1] - 1].strip()
        if previous and not previous.startswith('#'):
            break
        starts.append(starts[-1] - 1)
    ends = [end]
    while ends[-1] > start + 1 and not lines[ends[-1] - 1].strip():
        ends.append(ends[-1] - 1)
    for first in starts:
        for last in ends:
            candidate = ''.join(lines[:first] + lines[last:]).encode('utf-8')
            if hashlib.sha256(candidate).hexdigest() == expected_sha256:
                return True
    return False
