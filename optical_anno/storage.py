"""Store annotation manifests, audit tables and the current publication."""

import csv
import fcntl
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
from typing import Any


ASSETS = Path(__file__).resolve().with_name('assets')
PASS = '通过'
ARCHIVE = '异常归档'


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_audit_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(chain.from_iterable(row.keys() for row in rows)))
    if not fields:
        fields = ['image', 'state', 'reason']
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def replace_publication(stage: Path, assets: Path, *, replace_existing: bool = True) -> None:
    fd = os.open(assets.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        previous = stage.with_name('previous-assets')
        if assets.exists():
            if not replace_existing:
                raise FileExistsError(f'新批次目录已存在：{assets}')
            if assets.is_symlink() or any(item.name not in (PASS, ARCHIVE) or not item.is_dir() or item.is_symlink()
                                          for item in assets.iterdir()):
                raise ValueError(f'{assets} 中有额外内容，请移出后再发布')
            assets.rename(previous)
        try:
            stage.rename(assets)
        except BaseException:
            if previous.exists():
                previous.rename(assets)
            raise
    finally:
        os.close(fd)
