"""Command-line entry points for optical annotation and Agent review."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp

from optical_anno.annotation import annotate_batch
from optical_anno.dataset import CONFIG, geometry_settings
from optical_anno.pipeline import FRAME_ERRORS, finalize, prepare, probe
from utils.region_annotations import save_regions


def _add_annotation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--config', type=Path, default=CONFIG, help='胶皮和压球参数的 YAML 配置')
    parser.add_argument('--geometry-dir', type=Path, help='已准备的几何缓存目录')
    parser.add_argument('--images', nargs='+', help='新一批压入图路径、目录或 glob')
    parser.add_argument('--geometry-image', type=Path, help='准备新几何时的几何锚点图')
    parser.add_argument('--output', type=Path,
                        help='新建草稿目录，默认建立临时目录')
    parser.add_argument('--compare-with', type=Path, help='生成与另一份标注草稿的叠加图')
    parser.add_argument('--review', action='store_true', help='生成草稿后打开原标注窗口实时复核')
    parser.set_defaults(run_action=_annotate)


def _annotate(args: argparse.Namespace) -> None:
    if args.geometry_dir is not None and (args.images or args.geometry_image):
        raise ValueError('--geometry-dir 读取已有几何。用 --images 或 --geometry-image 准备新几何。')

    output = (args.output or Path(mkdtemp(prefix='optical-anno-')) / 'automatic').expanduser().resolve()
    geometry_dir = args.geometry_dir
    output.mkdir(parents=True, exist_ok=False)
    settings, manifest = geometry_settings(
        args.config.expanduser().resolve(), output,
        geometry_dir=geometry_dir.expanduser().resolve() if geometry_dir is not None else None,
        geometry_image=args.geometry_image, images=args.images,
    )
    regions = annotate_batch(output, settings, manifest, args.compare_with)
    drafts = sum(region.status == 'draft' for region in regions)
    pending = len(manifest['images']) - drafts
    print(f'已生成 {drafts} 张球面草稿，{pending} 张待复核，保存到 {output}', flush=True)
    if args.review:
        from calibrate.utils.manual_norm_regions import annotate_images

        reviewed = output / 'reviewed_regions.yaml'
        save_regions(reviewed, regions, image_root=manifest['image_root'])
        annotate_images(replace(settings, annotations_file=reviewed), observed_only=True)


def _run(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> None:
    args = parser.parse_args(argv)
    try:
        args.run_action(args)
    except (KeyError, *FRAME_ERRORS) as error:
        parser.exit(1, f'标注流程失败：{error}\n')


def annotate_main() -> None:
    parser = argparse.ArgumentParser(description='批量自动标注压球接触区')
    _add_annotation_arguments(parser)
    _run(parser)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='python -m optical_anno', description='压球标定的自动标注、复核与发布')
    commands = parser.add_subparsers(dest='command', required=True)
    annotate = commands.add_parser('annotate', help='生成球面标注草稿和预览')
    _add_annotation_arguments(annotate)
    setup = commands.add_parser('prepare', help='运行自动标注并生成 Agent 逐图复核材料')
    setup.add_argument('--images', type=Path, required=True)
    setup.add_argument('--output', type=Path, help='复核工作目录，默认建立临时目录')
    setup.add_argument('--config', type=Path, default=CONFIG)
    setup.add_argument('--reference', type=Path, help='已有复核标注')
    setup.add_argument('--groups', type=Path, help='图像相对路径到预设名的 JSON 映射')
    setup.add_argument('--workers', type=int, default=1, help='独立逐帧标注的并行进程数')
    reuse = setup.add_mutually_exclusive_group()
    reuse.add_argument('--geometry-dir', type=Path, help='复用已有几何并重跑自动标注')
    reuse.add_argument('--auto-run', type=Path, help='复用已有自动标注及几何，用于复跑和对照')
    setup.set_defaults(run_action=prepare)
    finish = commands.add_parser('finalize', help='验证 Agent 决策并发布通过与异常归档')
    finish.add_argument('--run', type=Path, required=True)
    finish.add_argument('--decisions', type=Path, required=True)
    finish.add_argument('--output', type=Path, help='发布到新批次目录，省略时更新当前发布')
    finish.add_argument('--workers', type=int, default=1, help='独立逐帧验证的并行进程数')
    finish.set_defaults(run_action=finalize)
    check = commands.add_parser('probe', help='重算单张候选球面，返回投影尺寸及有效点数')
    check.add_argument('--run', type=Path, required=True)
    check.add_argument('--image', required=True)
    check.add_argument('--source', choices=('reference', 'automatic'), default='reference')
    check.add_argument('--center', nargs=2, type=float, required=True)
    check.add_argument('--depth', type=float, required=True)
    check.add_argument('--preview', type=Path)
    check.set_defaults(run_action=probe)
    _run(parser, argv)
