"""从已有压球标注训练 ReLU 32×2 Background 和 MLP8 32×3 LUT。"""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from calibrate.utils.norm_pipeline import load_frame_calibration_data, load_manifest, parse_settings
from optical_anno.storage import ASSETS as ANNOTATION_ASSETS, PASS
from optical_learning.calibration import GENERATION, load_contact_record, train_model_bundle
from utils.config import get_curvature_smoothing_half_width_mm, load_config
from utils.region_annotations import load_regions


ASSETS = Path(__file__).resolve().parent / 'assets'
ROOT = ASSETS.parents[1]


def _contact_records(entries, regions, settings, anchor):
    for index, entry in enumerate(entries, 1):
        key = entry['key']
        try:
            record = load_contact_record(entry, regions[key], settings, anchor, verify_source=True)
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f'{key} 的训练样本准备失败（{error}）') from error
        print(f"{index}/{len(entries)} {key} 有效球面标签 {record['metrics']['sample_count']}", flush=True)
        yield record


def _annotation_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(report, dict) or not isinstance(report.get('geometry_dir'), str):
        raise ValueError(f'{path} 需要由球面标注程序生成，须包含几何目录')
    return report


def _latest_annotation_run(assets: Path) -> Path:
    published = assets / PASS
    path = published / 'report.json'
    if not path.is_file() or not (published / 'regions.yaml').is_file():
        raise ValueError(f'请先将球面标注发布到 {published}')
    report = _annotation_report(path)
    if report.get('trainable') is False or not (published / report['geometry_dir'] / 'manifest.json').is_file():
        raise ValueError(f'{published} 需要一批通过验证且具备几何缓存的标注')
    return published


def train_from_annotation_run(
    config: Path, annotation_run: Path, *, annotations: Path | None = None, run_name: str | None = None,
) -> dict:
    """Fit the paired models and return their whole-image validation report."""
    config = config.expanduser().resolve()
    annotation_run = annotation_run.expanduser().resolve()
    if run_name is not None and (run_name in ('', '.', '..') or Path(run_name).name != run_name):
        raise ValueError('--run-name 须为一个目录名')
    published = annotation_run == ANNOTATION_ASSETS / PASS
    batch = run_name or ('current' if published else annotation_run.name)
    annotation_report = _annotation_report(annotation_run / 'report.json')
    work = (annotation_run / annotation_report['geometry_dir']).resolve()
    reviewed = annotation_run / 'reviewed_regions.yaml'
    labels = annotations or (reviewed if not published and reviewed.is_file() else annotation_run / 'regions.yaml')
    labels = labels.expanduser().resolve()
    labels_digest = sha256(labels.read_bytes()).hexdigest()

    settings = replace(parse_settings(config), work_dir=work, method='mlp8', export_output=False)
    settings.require_sphere()
    for field in ('sphere_radius_mm', 'sphere_side'):
        if field in annotation_report and annotation_report[field] != getattr(settings, field):
            raise ValueError(f'标注报告中的 {field} 与训练配置不一致，请使用该批标注的球参数')
    manifest = load_manifest(settings)
    anchor = load_frame_calibration_data(work / 'reference_surface.npz', settings)
    if anchor.chart.chart_id != manifest['coordinate_chart_id']:
        raise ValueError('几何锚点与清单的材料坐标不一致，请重新准备几何')
    settings = replace(settings, reference_image=anchor.source_image)
    regions = load_regions(labels, image_root=manifest['image_root'])
    if sha256(labels.read_bytes()).hexdigest() != labels_digest:
        raise ValueError('标注文件在读取期间发生变化，请重新运行训练')
    entries = [entry for entry in manifest['images'] if entry['status'] == 'prepared'
               and entry['key'] in regions and regions[entry['key']].status in ('accepted', 'draft')]
    if len(entries) < 3:
        raise ValueError(f'{labels} 中只有 {len(entries)} 张标注具备几何，整图留出训练至少需要 3 张')

    counts = Counter(regions[entry['key']].status for entry in entries)
    print(f"训练使用 {len(entries)} 张图（已确认 {counts['accepted']}，草稿 {counts['draft']}）", flush=True)
    print(f'标注文件 {labels}', flush=True)
    half_width = get_curvature_smoothing_half_width_mm(load_config(config))
    annotation_source = dict(annotation_run=str(annotation_run), regions_file=str(labels),
                             regions_sha256=labels_digest, geometry_manifest=str(work / 'manifest.json'),
                             reference_image=str(anchor.source_image), region_counts_by_status=dict(counts))
    print(f'开始 {GENERATION} 背景 MLP + MLP8 训练及整图留出验证', flush=True)
    return train_model_bundle(
        _contact_records(entries, regions, settings, anchor), settings, anchor,
        lut_workspace=ASSETS / 'lut_cali' / batch,
        background_workspace=ASSETS / 'background_cali' / batch,
        curvature_smoothing_half_width_mm=half_width, annotation_source=annotation_source,
    )


def _print_validation_metrics(report: dict) -> None:
    """Print the same whole-image validation metrics stored in training.json."""
    background_model = report['background']
    normal_model = report['normal']
    background = background_model['validation']
    normal = normal_model['validation']
    thresholds = normal['thresholds']
    passed = sum(row['passed'] for row in normal['images'])
    r, g, b = background['channel_rmse']

    print(f"\n背景 MLP + MLP8 整图留出评估"
          f"（拟合 {len(report['training_images'])} 张，留出 {len(report['validation_images'])} 张）")
    print(f"最终全量拟合样本　背景 {background_model['all_samples']:,} 点，接触 {normal_model['all_samples']:,} 点")
    print(f"背景　线性 RGB RMSE {background['rgb_rmse']:.6f}，"
          f"MAE {background['rgb_mae']:.6f}，绝对误差 P95 {background['rgb_abs_p95']:.6f}，"
          f"R {r:.6f} / G {g:.6f} / B {b:.6f}（留出 {background['sample_count']:,} 点）")
    sampling = background['sampling']
    print(f"背景留出选区　球体投影按欧氏距离外扩 {sampling['contact_exclusion_margin_px']} px，"
          f"右缘缺陷排除 {background['defect_excluded_samples']:,} 点")
    core_fraction = normal.get('contact_core_radius_fraction', report.get('contact_core_radius_fraction', 1.0))
    print(f"核心区(u≤{core_fraction:g}) 法向角 RMS {normal['rms_degrees']:.2f}°，中位数 {normal['median_degrees']:.2f}°，"
          f"P95 {normal['p95_degrees']:.2f}°（留出 {normal['sample_count']:,} 点）")
    bg_slope = normal.get('background_false_slope')
    if bg_slope is not None:
        print(f"背景假斜率 RMS {bg_slope['angle_rms_degrees']:.2f}°，"
              f"中位数 {bg_slope['angle_median_degrees']:.2f}°（|slope|={bg_slope['slope_median']:.4f}），"
              f"P95 {bg_slope['angle_p95_degrees']:.2f}°（留出 {bg_slope['sample_count']:,} 点）")
    print(f"色差超范围 {normal['out_of_range_fraction']:.2%}，模型不支持 {normal['unsupported_fraction']:.2%}")
    print(f"逐图门槛　RMS ≤ {thresholds['rms_degrees']:g}°，"
          f"色差超范围 ≤ {thresholds['maximum_out_of_range_fraction']:.2%}，"
          f"模型不支持 ≤ {thresholds['maximum_unsupported_fraction']:.2%}")
    print(f"逐图通过 {passed}/{len(normal['images'])} 张，整批状态 {report['status']}")

    background_rows = {row['image_key']: row for row in background['images']}
    print('\n逐图留出结果')
    for row in normal['images']:
        key = row['image_key']
        rgb = background_rows[key]
        status = '通过' if row['passed'] else '超限'
        print(f"{key}　{status}")
        print(f"  背景 {rgb['samples']:,} 点，RGB RMSE {rgb['rgb_rmse']:.6f}")
        print(f"  法向 {row['sample_count']:,} 点，RMS {row['rms_degrees']:.2f}°，"
              f"中位数 {row['median_degrees']:.2f}°，P95 {row['p95_degrees']:.2f}°，"
              f"色差超范围 {row['out_of_range_fraction']:.2%}，模型不支持 {row['unsupported_fraction']:.2%}")
    print(f"\n背景 MLP {background_model['model_file']}")
    print(f"MLP8 LUT {normal_model['model_file']}")
    print(f"训练报告 {Path(normal_model['model_file']).with_name('training.json')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml', help='训练配置 YAML')
    parser.add_argument('--annotation-run', type=Path, help='标注目录，默认使用 optical_anno/assets/通过')
    parser.add_argument('--annotations', type=Path, help='指定标注 YAML')
    parser.add_argument('--run-name', help='输出批次目录名，默认发布批次使用 current')
    args = parser.parse_args()
    try:
        source = args.annotation_run or _latest_annotation_run(ANNOTATION_ASSETS)
        report = train_from_annotation_run(
            args.config, source, annotations=args.annotations, run_name=args.run_name,
        )
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'光学模型训练失败（{error}）\n')
    _print_validation_metrics(report)


if __name__ == '__main__':
    main()
