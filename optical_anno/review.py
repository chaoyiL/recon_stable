"""Check first-pass contact centers against independently sampled RGB bands."""

from __future__ import annotations

from dataclasses import asdict, replace

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import (
    CalibrationSettings,
    FrameCalibrationData,
    _finalize_contact_geometry,
)
from optical_anno.background import (
    MINIMUM_REVIEW_DONORS,
    MaterialBackground,
    MaterialContactBackground,
    fit_material_background,
    split_review_donors,
)
from optical_anno.center import ColorBandCenter, find_color_band_center
from optical_anno.dataset import capture_sessions, load_initial_frame
from optical_anno.evidence import ContactEvidence, sphere_evidence
from optical_anno.fit import FrameFit, _footprint_limit
from optical_anno.parallel import frame_results
from utils.region_annotations import RegionAnnotation
from utils.sphere_contact import SphereSurfaceContact


_MINIMUM_SHIFT_PX = 8.0
_RIM_ANGLES = np.arange(48) * (2 * np.pi / 48)
_RIM_DIRECTIONS = np.column_stack((np.cos(_RIM_ANGLES), np.sin(_RIM_ANGLES)))


def _color_band_evidence(frame: FrameCalibrationData, background: MaterialContactBackground,
                         evidence: ContactEvidence) -> ContactEvidence:
    # A reconstructed marker hole or saturated RGB peak can masquerade as a ridge.
    excluded = frame.marker_image_mask | np.any(frame.linear_rgb >= 1, axis=-1)
    guarded = cv2.dilate(excluded.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    visible = (evidence._mask > .99) & (background.donor_support_count >= 4) & ~guarded
    return replace(evidence, _mask=visible)


def _find_band(evidence: ContactEvidence, center: tuple[float, float], max_radius: float) -> ColorBandCenter | None:
    candidate = find_color_band_center(evidence, center, max_radius)
    if candidate is not None:
        return candidate
    for seed in (evidence.seed_px, evidence.component_center_px):
        if np.linalg.norm(np.subtract(seed, center)) >= .3 * max_radius:
            candidate = find_color_band_center(evidence, seed, max_radius)
            if candidate is not None:
                return candidate
    return None


def _score(evidence: ContactEvidence, region: RegionAnnotation, probe_radius: float) -> dict:
    edge = evidence.score_boundary(np.asarray(region.center_px), np.asarray(region.contour_px),
                                   use_center_prior=False)
    return dict(boundary_score=float(edge) if np.isfinite(edge) else None,
                weakest_response=evidence.weakest_color_response(region.center_px, probe_radius))


def _rim_coverage(evidence: ContactEvidence, center: tuple[float, float], radius: float) -> float:
    samples = (np.asarray(center) + radius * _RIM_DIRECTIONS).astype(np.float32)
    valid = cv2.remap(evidence._mask.astype(np.float32), samples[:, 0, None], samples[:, 1, None],
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return float(np.mean(valid > 0.99))


def _review_depth(frame: FrameCalibrationData, region: RegionAnnotation, settings: CalibrationSettings,
                  evidence: list[ContactEvidence]) -> dict:
    """Report a coarse fixed-center depth profile using the final material surface."""
    radius = float(settings.sphere_radius_mm)
    depths = sorted(set([region.indentation_depth_mm, *(radius * factor for factor in
                        (0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0))]))
    projector = SphereSurfaceContact(frame.surface, frame.camera, frame.systems.geometry)
    position = np.asarray(region.center_px)
    rows = []
    for depth in depths:
        try:
            boundary = projector.compute(position, depth, radius, settings.side).boundary_px
        except (ValueError, RuntimeError, cv2.error):
            continue
        scores = [item.score_boundary(position, boundary, use_center_prior=False) for item in evidence]
        rows.append(dict(depth_mm=depth, footprint_radius_px=float(np.sqrt(np.prod(np.ptp(boundary, axis=0))) / 2),
                         scores=[float(score) if np.isfinite(score) else None for score in scores]))
    peaks = []
    for axis in range(len(evidence)):
        available = [row for row in rows if row['scores'][axis] is not None]
        if not available:
            peaks.append(None)
            continue
        peaks.append(max(available, key=lambda row: row['scores'][axis])['depth_mm'])
    localized = (all(peak is not None for peak in peaks)
                 and max(abs(peak - region.indentation_depth_mm) for peak in peaks) <= .2 * radius)
    confidence = 'retained_supported' if localized and region.indentation_depth_mm < .98 * radius else 'uncertain'
    return dict(confidence=confidence, retained_depth_mm=region.indentation_depth_mm,
                best_profile_depths_mm=peaks, samples=rows)


def _pending(region: RegionAnnotation, diagnostics: dict, review: dict, reason: str) -> FrameFit:
    return replace(region, status='skip'), dict(
        diagnostics, status='review', reason=reason, center_review=dict(review, outcome='pending'),
    )


def _review_frame(frame: FrameCalibrationData, anchor: FrameCalibrationData, settings: CalibrationSettings,
                  models: list[MaterialBackground], region: RegionAnnotation, diagnostics: dict) -> FrameFit:
    backgrounds = [model.for_frame(frame) for model in models]
    evidence = [sphere_evidence(frame, background, settings) for background in backgrounds]
    band_evidence = [_color_band_evidence(frame, background, item)
                     for background, item in zip(backgrounds, evidence, strict=True)]
    max_radius = min(item.diagnostics['maximum_seed_radius_px'] for item in evidence)
    candidates = [_find_band(item, region.center_px, max_radius) for item in band_evidence]
    review = dict(first_pass_center_px=region.center_px,
                  first_pass_depth_mm=region.indentation_depth_mm,
                  donor_frame_counts=[background.training_frames for background in backgrounds],
                  candidates=[asdict(c) if c is not None else None for c in candidates])
    if any(candidate is None for candidate in candidates):
        if any(np.linalg.norm(np.subtract(candidate.center_px, region.center_px)) >= _MINIMUM_SHIFT_PX
               for candidate in candidates if candidate is not None):
            return _pending(region, diagnostics, review, 'single_color_band_disagrees')
        review['outcome'] = 'insufficient_color_band_support'
        if diagnostics.get('depth_near_maximum', False):
            review['depth'] = dict(confidence='uncertain', retained_depth_mm=region.indentation_depth_mm)
        return region, dict(diagnostics, center_review=review)

    centers = np.asarray([candidate.center_px for candidate in candidates])
    consensus = centers.mean(axis=0)
    uncertainty = float(np.linalg.norm(centers[0] - centers[1]))
    shift = float(np.linalg.norm(consensus - region.center_px))
    footprint_radius = float(np.sqrt(np.prod(region.semi_axes_px)))
    review['donor_center_gap_px'] = uncertainty
    if uncertainty > max(4.0, 0.15 * footprint_radius):
        return _pending(region, diagnostics, review, 'center_evidence_disagrees')
    col, row = np.rint(consensus).astype(int)
    if not (0 <= row < frame.linear_rgb.shape[0] and 0 <= col < frame.linear_rgb.shape[1]):
        return _pending(region, diagnostics, review, 'candidate_center_outside_image')
    support = [int(background.donor_support_count[row, col]) for background in backgrounds]
    review.update(candidate_center_px=consensus.tolist(), center_shift_px=shift, donor_support_at_center=support)
    if shift < _MINIMUM_SHIFT_PX:
        review['outcome'] = 'first_pass_supported'
        if diagnostics.get('depth_near_maximum', False):
            review['depth'] = _review_depth(frame, region, settings, evidence)
        return region, dict(diagnostics, center_review=review)
    if min(support) < 4:
        return _pending(region, diagnostics, review, 'candidate_center_insufficient_support')

    try:
        candidate = replace(region, center_px=tuple(map(float, consensus)))
        final, contact, candidate, masks = _finalize_contact_geometry(frame, anchor, candidate, settings)
        if np.any(masks['contact'] & ~final.surface_mask):
            return _pending(region, diagnostics, review, 'recentered_contact_outside_rubber')
        candidate = replace(candidate, contour_px=contact.boundary_px.tolist(),
                            semi_axes_px=tuple(map(float, np.ptp(contact.boundary_px, axis=0) / 2)))
        limit = _footprint_limit(final, contact, candidate, float(settings.sphere_radius_mm), settings.side)
        if limit['within_maximum_footprint'] is False:
            return _pending(region, diagnostics, review, 'recentered_contact_exceeds_maximum')
    except (ValueError, RuntimeError, cv2.error) as error:
        review['detail'] = str(error)
        return _pending(region, diagnostics, review, 'recentered_geometry_failed')

    probe_radius = float(min(footprint_radius, np.sqrt(np.prod(candidate.semi_axes_px))))
    before = [_score(item, region, probe_radius) for item in evidence]
    after = [_score(item, candidate, probe_radius) for item in evidence]
    rim_radius = float(np.mean([item.radius_px for item in candidates]))
    coverage = [(_rim_coverage(item, region.center_px, rim_radius),
                 _rim_coverage(item, candidate.center_px, rim_radius)) for item in band_evidence]
    review.update(first_pass_scores=before, candidate_scores=after, rim_coverage=coverage)
    if region.indentation_depth_mm >= 0.85 * settings.sphere_radius_mm:
        review['depth'] = _review_depth(frame, region, settings, evidence)
        review['candidate_depth'] = _review_depth(final, candidate, settings, evidence)
    return _pending(region, diagnostics, review, 'first_pass_and_color_band_disagree')


def _review_job(settings, anchor, models, job):
    entry, (region, diagnostics), prepared = job
    try:
        frame = prepared or load_initial_frame(entry, settings, anchor)
        return _review_frame(frame, anchor, settings, models, region, diagnostics)
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        review = dict(outcome='independent_evidence_unavailable', detail=str(error))
        return region, dict(diagnostics, center_review=review)


def review_centers(settings: CalibrationSettings, manifest: dict, anchor: FrameCalibrationData,
                   fits: list[FrameFit], *, workers: int = 1) -> list[FrameFit]:
    """Use disjoint, contact-masked donor groups to review the first pass.

    The initial contours supply donor masks. When the estimated centers differ,
    retain the first-pass geometry as an unapproved proposal and report the
    independent estimates and photometric measurements for Agent review.
    """
    entries = manifest['images']
    revised = list(fits)
    sessions, unknown = capture_sessions(entries, groups=None)
    positions = {entry['key']: index for index, entry in enumerate(entries)}
    index_groups = [range(len(entries))] if unknown else [
        [positions[entry['key']] for entry in session] for session in sessions
    ]
    for indices in index_groups:
        available = [index for index in indices if fits[index][0] is not None]
        donors = split_review_donors(available)
        if min(map(len, donors)) < MINIMUM_REVIEW_DONORS:
            for index in available:
                region, diagnostics = fits[index]
                revised[index] = region, dict(diagnostics, center_review=dict(outcome='insufficient_independent_donors'))
            continue
        print(f'独立球心复核 {len(available)} 张，底色供体 {len(donors[0])} + {len(donors[1])} 张', flush=True)
        try:
            donor_frames = {index: load_initial_frame(entries[index], settings, anchor) for group in donors for index in group}
            masks = {entries[index]['key']: fits[index][0] for index in donor_frames}
            models = [fit_material_background([donor_frames[index] for index in group], exclude_regions=masks)
                      for group in donors]
        except (ValueError, RuntimeError, OSError, cv2.error) as error:
            for index in available:
                region, diagnostics = fits[index]
                review = dict(outcome='independent_background_unavailable', detail=str(error))
                revised[index] = region, dict(diagnostics, center_review=review)
            continue
        jobs = [(entries[index], fits[index], donor_frames.pop(index, None) if workers == 1 else None)
                for index in available]
        donor_frames.clear()
        for count, (index, result) in enumerate(zip(
                available, frame_results(_review_job, (settings, anchor, models), jobs, workers), strict=True), 1):
            revised[index] = result
            if count % 20 == 0:
                print(f'独立球心复核 {count}/{len(available)}', flush=True)
    return revised
