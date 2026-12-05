"""Test image-guided recovery of sphere centers on a held-out trajectory segment."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import (
    _finalize_contact_geometry, parse_settings, prepare_image, prepare_reference,
)
from experiments.indentation_analysis.depth_fitting import DepthScanOptions
from optical_anno.background import fit_material_background
from optical_anno.evidence import sphere_evidence
from optical_anno.fit import fit_contact
from optical_learning.model import OpticalPair
from reconstruction.accelerated import GPUReconstructionSession
from reconstruction.get_surface import build_reconstruction_provider
from reconstruction.local_recon import load_local_reconstruction_settings, reconstruct_local_surface
from utils.region_annotations import region_masks
from utils.surface_projection import CameraModel, project_points
from utils.surface_sampling import sample_mask_to_surface

from .diagnostics import write_csv
from .report import rigid_transform
from .runner import CAP_THRESHOLD_MM, OUTPUT_ROOT, fit_cap, frame_record, read_samples, reconstruction_for_cap


GUARD_PX = 5


def image_contacts(config, reference, radius, session, targets, donors):
    """Find independent image-space footprints using non-target exposures as background."""
    with TemporaryDirectory(prefix='trajectory-contact-') as directory:
        work = Path(directory)
        settings = parse_settings(config, dict(work_dir=work, reference_image=reference,
                                               sphere_radius_mm=radius))
        settings = replace(settings, single_frame_markers=True, image_root=session)
        anchor = prepare_reference(config, settings)
        prepared = [prepare_image(config, settings, anchor, session / item.image_name) for item in donors]
        background = fit_material_background(prepared)
        for sample in targets:
            frame = prepare_image(config, settings, anchor, session / sample.image_name)
            evidence = sphere_evidence(frame, background.for_frame(frame), settings)
            region, diagnostics = fit_contact(frame, anchor, settings, evidence.seed_px,
                                               evidence.score_boundary, radius_hint_px=evidence.radius_hint_px)
            if region is None:
                yield sample, None, None, diagnostics
                continue
            final, contact, region, _ = _finalize_contact_geometry(frame, anchor, region, settings)
            diagnostics['image_seed_px'] = evidence.seed_px
            diagnostics['refitted_marker_count'] = int(final.marker_fit_valid.sum())
            yield sample, region, contact, diagnostics


def cap_in_footprint(reconstruction, footprint, radius, options):
    restricted = replace(reconstruction, valid=reconstruction.valid & footprint,
                         photometric_valid=reconstruction.photometric_valid & footprint)
    return fit_cap(restricted, dict(frame_record(), status='contact_failed'), radius, options,
                   threshold_mm=CAP_THRESHOLD_MM, strict_convergence=False)


def reconstruct_with_colors(image, config, model, reference):
    with GPUReconstructionSession.from_files(
            image, config, reference_image=str(reference), calibration_file=str(model)) as session:
        result, colors = session.reconstruct_with_residual(image)
    return result, reconstruction_for_cap(result), colors


def solve_with_color(geometry, colors, lut, st, settings, *, trusted=None, use_color_protection=True):
    protection = dict(zero_color_inner_radius=settings.zero_color_inner_radius,
                      zero_color_outer_radius=settings.zero_color_outer_radius,
                      zero_color_negative_inner_radius=settings.zero_color_negative_inner_radius,
                      zero_color_negative_outer_radius=settings.zero_color_negative_outer_radius)
    if not use_color_protection:
        protection = dict.fromkeys(protection, 0.)
    return reconstruct_local_surface(
        geometry.baseline_xyz, colors, lut, st=st, valid_mask=geometry.valid,
        photometric_valid_mask=geometry.photometric_valid, trusted_no_contact_mask=trusted,
        trusted_no_contact_confidence=settings.trusted_no_contact_confidence,
        displacement_zero_lambda_per_mm2=settings.displacement_zero_lambda_per_mm2,
        screened_poisson_lambda_per_mm2=settings.screened_poisson_lambda_per_mm2,
        lsmr_atol=settings.lsmr_atol, lsmr_btol=settings.lsmr_btol,
        lsmr_max_iterations=settings.lsmr_max_iterations, linear_solver=settings.linear_solver, **protection,
    )


def evaluate(method, center, radius_rmse, fit_points, selection, point_id, score, camera):
    if center is None:
        return dict(point_id=point_id, method=method, status=selection, error_3d_mm=None,
                    cap_rmse_mm=None, fit_points=None, center_xyz_mm=None, center_uv_px=None)
    uv, _ = project_points(center, camera)
    return dict(point_id=point_id, method=method, status=selection, error_3d_mm=score(center),
                cap_rmse_mm=radius_rmse, fit_points=fit_points, center_xyz_mm=np.asarray(center).tolist(),
                center_uv_px=uv.tolist())


def run(source: Path, output: Path, target_ids: tuple[int, ...], donor_ids: tuple[int, ...]) -> None:
    inputs = json.loads((source / 'metrics.json').read_text(encoding='utf-8'))['inputs']
    config, reference, model = (Path(inputs[key]) for key in ('config', 'reference_image', 'model'))
    session = Path(inputs['session_directory'])
    radius = inputs['sphere_diameter_mm'] / 2
    options = DepthScanOptions(**inputs['depth_scan'])
    all_samples = {sample.point_id: sample for sample in read_samples(session)}
    targets = [all_samples[index] for index in target_ids]
    donors = [all_samples[index] for index in donor_ids]
    if set(target_ids) & set(donor_ids):
        raise ValueError('底色参考帧须与目标帧分开')
    with (source / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        saved = {int(row['point_id']): row for row in csv.DictReader(stream)}
    anchor_ids = [index for index, row in saved.items() if index not in target_ids and row['status'] == 'fitted']
    anchor_camera = np.array([[float(saved[index][f'camera_{axis}_mm']) for axis in 'xyz'] for index in anchor_ids])
    rotation, translation = rigid_transform(anchor_camera, np.stack([all_samples[index].truth_mm for index in anchor_ids]))
    provider = build_reconstruction_provider(config).session
    camera = CameraModel(provider.camera, provider.distortion, provider.expected_size[::-1])
    pair = OpticalPair.load(model.parent)
    local = load_local_reconstruction_settings(config, input_override=str(source / 'frames.csv'),
                                               calibration_override=str(model))
    output.mkdir(parents=True, exist_ok=False)
    print(f'输出目录 {output}', flush=True)
    metrics, evaluations, panels = [], [], {}
    for sample, region, contact, diagnostics in image_contacts(config, reference, radius, session, targets, donors):
        point_id = sample.point_id
        image = session / sample.image_name
        result, original, colors = reconstruct_with_colors(image, config, model, reference)
        selected = fit_cap(original, dict(frame_record(), status='contact_failed'), radius, options,
                           threshold_mm=inputs['contact_threshold_mm'], strict_convergence=False)
        stored_center = [float(saved[point_id][f'camera_{axis}_mm']) for axis in 'xyz']
        center = selected['center_mm']
        baseline_delta = float(np.linalg.norm(np.asarray(center) - stored_center)) if center is not None else None

        def score(center):
            return float(np.linalg.norm(np.asarray(center) @ rotation.T + translation - sample.truth_mm))

        def append_cap(method, fitted):
            item = evaluate(method, fitted['center_mm'], fitted['cap_rmse_mm'], fitted['fit_points'],
                            fitted['selection_method'] or fitted['status'], point_id, score, camera)
            evaluations.append(item)
            return item

        baseline = append_cap('current', selected)
        record = dict(point_id=point_id, status=diagnostics['status'],
                      archived_center_delta_mm=baseline_delta)
        if region is None:
            metrics.append(record)
            continue
        uv = project_points(original.baseline_xyz, camera)[0]
        masks = region_masks(region, camera.image_shape, outer_margin_px=GUARD_PX)
        footprint = sample_mask_to_surface(masks['contact'], uv)
        guard = sample_mask_to_surface(masks['exclusion'], uv)
        photo = original.photometric_valid & footprint
        record.update(
            image_anchor_uv_px=region.center_px, image_indent_mm=region.indentation_depth_mm,
            photo_points=int(photo.sum()), supported_points=int((photo & result.model_valid_mask).sum()),
            equation_points=int((photo & result.equation_valid_mask).sum()),
            inferred_points=int((photo & result.inferred_mask).sum()),
        )
        metrics.append(record)
        image_fit = evaluate('image_sphere', contact.sphere.center, None, None, 'image_contour',
                             point_id, score, camera)
        evaluations.append(image_fit)
        restricted = append_cap('image_region_only', cap_in_footprint(original, footprint, radius, options))
        trusted = original.photometric_valid & ~guard
        solved = solve_with_color(original, colors, pair.lut, result.st, local, trusted=trusted)
        constrained = reconstruction_for_cap(solved)
        gate = append_cap('guarded_reconstruction', cap_in_footprint(constrained, footprint, radius, options))
        unprotected = reconstruction_for_cap(solve_with_color(original, colors, pair.lut, result.st, local,
                                                             trusted=trusted, use_color_protection=False))
        free = append_cap('guarded_without_color_protection', cap_in_footprint(unprotected, footprint, radius, options))

        if point_id in (12, 13, 14, 15):
            photo_rgb8 = cv2.cvtColor(cv2.imread(str(image), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            panels[point_id] = dict(photo=photo_rgb8, region=region, uv=uv, footprint=footprint, guard=guard,
                                   original=original, constrained=constrained, unprotected=unprotected,
                                   result=result, methods=(baseline, image_fit, restricted, gate, free),
                                   expected_uv=project_points((sample.truth_mm - translation) @ rotation, camera)[0])
        print(f'#{point_id:02d}  ' + '  '.join(f"{row['method']}={row['error_3d_mm']}" for row in
                                               (baseline, image_fit, restricted, gate, free)), flush=True)
        write_csv(output / 'centers.csv', evaluations)

    (output / 'metrics.json').write_text(json.dumps(dict(
        source=str(source), target_ids=target_ids, donor_ids=donor_ids, registration_anchor_ids=anchor_ids,
        rotation=rotation.tolist(), translation_mm=translation.tolist(), guard_px=GUARD_PX,
        constrained_fit_threshold_mm=CAP_THRESHOLD_MM, frames=metrics, fits=evaluations,
    ), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    from .contact_recovery_plots import plot_recovery

    if panels:
        plot_recovery(output, panels)


def main() -> None:
    parser = argparse.ArgumentParser(description='用原图接触轮廓评估指定轨迹段的球心与重建位移')
    parser.add_argument('source', type=Path, help='用于冻结配准基准的轨迹实验目录')
    parser.add_argument('--point-ids', type=int, nargs='+', default=tuple(range(10, 19)))
    parser.add_argument('--donor-ids', type=int, nargs='+', default=(1, 4, 7, 20, 23, 26, 29, 32))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = args.output or OUTPUT_ROOT / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    run(args.source.resolve(), output.resolve(), tuple(args.point_ids), tuple(args.donor_ids))


if __name__ == '__main__':
    main()
