"""P6E sidecar measurement of a finite, straight projected contact rim."""

import cv2
import numpy as np

from .image_cad_gate import LOCAL_SEARCH_PX, MAX_LOCAL_EDGE_PX
from .p6b_image_gate import measure


SEARCH_RADIUS = int(LOCAL_SEARCH_PX)  # Native pixels, as in the CAD gate.
MIN_INLIER_FRACTION = .75
WINDOW_PIXELS = 2 * int(MAX_LOCAL_EDGE_PX) + 1
MIN_NORMAL_ALIGNMENT = np.cos(np.deg2rad(35))
OCCLUSION_MIN_IOU = .95
OCCLUSION_MAX_GLOBAL_EDGE_PX = 2.


def _oriented_edges(rgb, normal):
    """Keep Canny responses whose same-channel gradient agrees with the CAD normal."""
    edges = np.zeros(rgb.shape[:2], bool)
    for channel in cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)):
        dx = cv2.Sobel(channel, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(channel, cv2.CV_32F, 0, 1)
        projection = np.abs(dx * normal[1] + dy * normal[0])
        aligned = projection >= MIN_NORMAL_ALIGNMENT * np.hypot(dx, dy)
        edges |= (cv2.Canny(channel, 20, 48) > 0) & aligned & (projection > 0)
    return edges


def _tangent_tracks(hits, adjacent):
    """Require three consecutive rim stations with offsets consistent to a raster pixel."""
    # Each row is one CAD station, each column a signed normal offset.
    kernel = np.ones((1, 3), np.uint8)
    neighbors = cv2.dilate(hits.astype(np.uint8), kernel).astype(bool)
    contiguous = adjacent[:-1] & adjacent[1:]
    middle = hits[1:-1] & neighbors[:-2] & neighbors[2:] & contiguous[:, None]
    beside_middle = cv2.dilate(middle.astype(np.uint8), kernel).astype(bool)
    tracks = np.zeros_like(hits)
    tracks[1:-1] = middle
    tracks[:-2] |= hits[:-2] & beside_middle
    tracks[2:] |= hits[2:] & beside_middle
    return tracks


def _normal_matches(rgb, rim, person, blocked):
    # The kit projects one straight CAD segment. Estimate its tangent from the
    # entire rasterized segment so foreground holes cannot rotate the search.
    points = np.column_stack(np.nonzero(rim))
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    tangent = axes[0]
    points = points[np.argsort(centered @ tangent)]
    normal = np.array([-tangent[1], tangent[0]])
    adjacent = np.max(np.abs(np.diff(points, axis=0)), axis=1) <= 1

    steps = np.arange(-SEARCH_RADIUS, SEARCH_RADIUS + 1)
    shifts = np.rint(steps[:, None] * normal).astype(int)
    distances = np.linalg.norm(shifts, axis=1)
    grid = points[:, None, :] + shifts
    in_frame = np.all((grid >= 0) & (grid < rim.shape), axis=2)
    y, x = np.clip(grid, 0, np.array(rim.shape) - 1).transpose(2, 0, 1)
    reachable = in_frame & ~blocked[y, x]
    # Stop each ray at its first masked or out-of-frame pixel.
    for ray in (slice(SEARCH_RADIUS, None), slice(SEARCH_RADIUS, None, -1)):
        reachable[:, ray] = np.logical_and.accumulate(reachable[:, ray], axis=1)

    edges = _oriented_edges(rgb, normal)[y, x]
    candidates = edges & reachable & (distances <= SEARCH_RADIUS)
    tracks = _tangent_tracks(candidates, adjacent)
    errors = np.where(tracks, distances, np.inf).min(axis=1)
    # A raw, near, oriented edge on an actual person pixel is evidence that
    # masking removed a possible correspondence. It never counts as a match.
    masked_near = (edges & person[y, x] & in_frame & (distances <= MAX_LOCAL_EDGE_PX)).any(axis=1)
    return reachable[:, SEARCH_RADIUS], adjacent, errors, masked_near


def _worst_window(visible, adjacent, inlier):
    """Count bad stations in the worst fully visible, contiguous local window."""
    if len(visible) < WINDOW_PIXELS:
        return None
    window = np.ones(WINDOW_PIXELS, int)
    usable = np.convolve(visible, window, 'valid') == WINDOW_PIXELS
    usable &= np.convolve(adjacent, window[1:], 'valid') == WINDOW_PIXELS - 1
    if not usable.any():
        return None
    return int(np.convolve(~inlier, window, 'valid')[usable].max())


def measure_rim(rgb, expected, rim, person):
    """Apply frozen global/visibility gates, then test visible CAD rim stations in native pixels.

    Local error mean and median describe bounded matches only. At least 75% of
    visible stations must match within 6 px. Any fully visible 13-station window
    with a majority of missing or displaced matches vetoes acceptance.
    The occlusion label is diagnostic and never changes the decision.
    """
    expected = np.asarray(expected, dtype=bool)
    rim = np.asarray(rim, dtype=bool)
    if person is not None:
        person = np.asarray(person, dtype=bool)
    result = measure(rgb, expected, rim, person)
    local = result['local']
    if local is None:
        return result

    metrics = result['global_metrics']
    strong_global = (metrics['iou'] >= OCCLUSION_MIN_IOU
                     and metrics['symmetric_edge_px'] <= OCCLUSION_MAX_GLOBAL_EDGE_PX)
    total = int(rim.sum())
    covered = int((rim & person).sum())
    local.update(
        frozen_mean_edge_px=local['mean_edge_px'], frozen_median_edge_px=local['median_edge_px'],
        rim_pixels=total, foreground_rim_pixels=covered,
        guard_only_rim_pixels=total - covered - local['visible_pixels'],
        search_radius_px=SEARCH_RADIUS, matched_pixels=None, unmatched_pixels=None,
        offset_pixels=None, inlier_pixels=None, inlier_fraction=None,
        worst_window_bad_pixels=None, masked_near_unmatched_pixels=None, occlusion_label=None,
    )
    if 'global_silhouette_mismatch' in result['reasons']:
        return result
    if 'interaction_rim_occluded' in result['reasons']:
        if strong_global and total >= 32 and covered >= .30 * total:
            local['occlusion_label'] = 'foreground_supported'
        return result

    # Same three-pixel foreground guard used by the frozen visibility gate.
    blocked = cv2.dilate(person.astype(np.uint8), None, iterations=3).astype(bool)
    visible, adjacent, errors, masked_near = _normal_matches(rgb, rim, person, blocked)
    matched = visible & np.isfinite(errors)
    inlier = matched & (errors <= MAX_LOCAL_EDGE_PX)
    unmatched = visible & ~matched
    offset = matched & ~inlier
    distances = errors[matched]
    median = float(np.median(distances)) if distances.size else None
    mean = float(distances.mean()) if distances.size else None
    fraction = float(inlier.sum() / visible.sum())
    worst = _worst_window(visible, adjacent, inlier)
    hidden = int((unmatched & masked_near).sum())
    local.update(
        mean_edge_px=mean, median_edge_px=median, matched_pixels=int(matched.sum()),
        unmatched_pixels=int(unmatched.sum()), offset_pixels=int(offset.sum()),
        inlier_pixels=int(inlier.sum()), inlier_fraction=fraction,
        worst_window_bad_pixels=worst, masked_near_unmatched_pixels=hidden,
    )

    failed = (fraction < MIN_INLIER_FRACTION or (worst is not None and 2 * worst > WINDOW_PIXELS)
              or mean is None or max(mean, median) > MAX_LOCAL_EDGE_PX)
    reasons = []
    if failed:
        if unmatched.any():
            reasons.append('interaction_rim_no_match')
        if offset.any():
            reasons.append('interaction_rim_offset')
        if strong_global and 2 * hidden > (visible & ~inlier).sum():
            local['occlusion_label'] = 'foreground_supported'
    result.update(status='reject' if failed else 'pass', reasons=reasons)
    return result
