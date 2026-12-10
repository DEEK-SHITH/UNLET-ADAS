"""
Unit tests for src/lane_detection.py -- classical CV lane detection
(Canny + Hough), previously with zero test coverage anywhere in the
suite (only exercised indirectly by the e2e Video tab test, which
doesn't assert anything about the lane geometry itself).

Uses synthetic frames with two straight lines drawn on a plain
background rather than real road photos, since the point here is
testing the geometry/math (averaging, extrapolation, the
never-cross invariant), not the underlying edge/line detection.
"""
import numpy as np
import pytest

from src.lane_detection import (
    _fit_lane_curve, check_lane_departure, detect_lanes, draw_lanes,
    estimate_dashboard_cutoff,
)


def _synthetic_lane_frame(w=400, h=300):
    """A dark road with two bright, converging lane lines painted on
    it -- Canny+Hough should pick these up as one segment cluster per
    side without needing a real photo."""
    import cv2
    frame = np.full((h, w, 3), 30, dtype=np.uint8)
    # Left line: bottom-left up to top-center-ish.
    cv2.line(frame, (40, h - 1), (int(w * 0.45), int(h * 0.55)),
              (220, 220, 220), 4)
    # Right line: bottom-right up to top-center-ish.
    cv2.line(frame, (w - 40, h - 1), (int(w * 0.55), int(h * 0.55)),
              (220, 220, 220), 4)
    return frame


def test_detect_lanes_finds_both_sides_on_a_clean_synthetic_frame():
    frame = _synthetic_lane_frame()
    left, right = detect_lanes(frame)

    assert left is not None
    assert right is not None
    # Left line's x-coordinates should stay left of right's, both ends.
    assert left[0] < right[0]
    assert left[2] < right[2]


def test_detect_lanes_returns_none_none_on_a_blank_frame():
    frame = np.full((300, 400, 3), 30, dtype=np.uint8)
    left, right = detect_lanes(frame)
    assert left is None
    assert right is None


def test_detect_lanes_does_not_crash_on_tiny_frame():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    left, right = detect_lanes(frame)
    assert left is None
    assert right is None


def test_fit_lane_curve_none_for_empty_input():
    assert _fit_lane_curve([], h=300) is None


def test_fit_lane_curve_uses_median_not_mean():
    # One wild outlier segment shouldn't swing the linear baseline
    # far off from where the consistent segments point.
    h = 300
    consistent = [(100, 300, 120, 200)] * 5
    outlier = [(100, 300, 500, 0)]  # near-horizontal outlier slope
    line_with_outlier = _fit_lane_curve(consistent + outlier, h)
    line_without_outlier = _fit_lane_curve(consistent, h)

    assert line_with_outlier is not None
    assert line_without_outlier is not None
    # Bottom point (y1=h) should match closely since the median slope
    # is barely perturbed by a single outlier among five consistent
    # segments.
    assert line_with_outlier[0] == pytest.approx(
        line_without_outlier[0], abs=2)


def test_fit_lane_curve_never_extrapolates_above_topmost_segment():
    # y_top_frac would put the line very high up, but no segment was
    # seen that high -- the line must stop at the topmost evidence,
    # not stretch past it (the "lines crossing high in the sky" defect
    # this function guards against).
    h = 300
    lines = [(100, 300, 110, 280)]  # only seen down to y=280
    result = _fit_lane_curve(lines, h, y_top_frac=0.1)  # would be y=30
    assert result is not None
    _, _, _, y2, curve_pts = result
    assert y2 >= 280
    assert curve_pts is not None and len(curve_pts) > 0


def test_never_cross_invariant_suppresses_a_crossing_pair():
    # Directly construct a left/right pair that crosses (left's x
    # ends up right of right's) and confirm detect_lanes' own
    # never-cross check would reject it -- exercised indirectly via a
    # frame engineered to trigger a bad Hough fit is unreliable, so
    # this pins the documented invariant at the unit level instead.
    from src.lane_detection import detect_lanes as _dl
    # Use a frame where left/right segments are deliberately swapped
    # in screen position while keeping their "left-slope"/"right-slope"
    # classification the same, so the crossing check has to fire.
    import cv2
    h, w = 300, 400
    frame = np.full((h, w, 3), 30, dtype=np.uint8)
    # A left-sloping (slope < 0) segment placed on the right side, and
    # a right-sloping (slope > 0) segment placed on the left side --
    # this is exactly the "X" crossing geometry the invariant guards.
    cv2.line(frame, (w - 40, h - 1), (w - 10, int(h * 0.55)),
              (220, 220, 220), 4)
    cv2.line(frame, (40, h - 1), (10, int(h * 0.55)),
              (220, 220, 220), 4)
    left, right = _dl(frame)
    # Whatever detect_lanes concludes, it must never report a pair
    # that crosses.
    if left is not None and right is not None:
        assert left[0] < right[0]
        assert left[2] < right[2]


def test_draw_lanes_draws_something_when_lines_present():
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    out = draw_lanes(frame, (40, 299, 180, 165), (360, 299, 220, 165))
    assert out.sum() > 0
    assert out.shape == frame.shape


def test_draw_lanes_no_op_with_no_lines():
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    out = draw_lanes(frame, None, None)
    assert np.array_equal(out, frame)


def test_draw_lanes_fill_alpha_requires_both_lines():
    # fill_alpha > 0 with only one line present shouldn't crash or
    # attempt to build a polygon from a missing line.
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    out = draw_lanes(frame, (40, 299, 180, 165), None, fill_alpha=0.2)
    assert out.shape == frame.shape


def test_roi_bottom_excludes_a_dashboard_region():
    # Regression test for a real report: a dashboard/steering-wheel
    # mounted camera has the dashboard filling the lower part of the
    # frame instead of road. Its high-contrast edges (gauge rings,
    # wheel silhouette) get picked up as fake "lane lines" when the
    # ROI's bottom edge is left at the frame's actual bottom. Lowering
    # roi_bottom to end the ROI above that region must exclude those
    # edges from consideration entirely.
    import cv2
    h, w = 300, 400
    frame = np.full((h, w, 3), 30, dtype=np.uint8)
    # A strong diagonal edge low in the frame (y > 0.8h) standing in
    # for a dashboard/wheel edge -- steep enough to pass the
    # near-horizontal filter, so with the full ROI it would normally
    # contribute to a detected line.
    cv2.line(frame, (150, h - 1), (250, int(h * 0.82)), (220, 220, 220), 4)

    left_full, right_full = detect_lanes(frame, roi_bottom=1.0)
    left_excl, right_excl = detect_lanes(frame, roi_bottom=0.8)

    # With the dashboard region excluded, that low-lying edge must not
    # produce a detection extending down into the excluded area.
    for line in (left_excl, right_excl):
        if line is not None:
            assert line[1] <= int(h * 0.8) + 1
            assert line[3] <= int(h * 0.8) + 1


def test_detect_lanes_roi_bottom_changes_result_vs_default():
    frame = _synthetic_lane_frame()
    default_left, default_right = detect_lanes(frame)
    restricted_left, restricted_right = detect_lanes(frame, roi_bottom=0.6)

    # Restricting roi_bottom below where the synthetic lines actually
    # are (they run down to h-1) should stop finding them, since none
    # of their pixels fall inside the narrowed ROI any more.
    assert default_left is not None and default_right is not None
    assert restricted_left is None and restricted_right is None


def _frames_with_static_bottom(n=5, w=200, h=300, static_frac=0.4, seed=0):
    """n frames sharing an identical bottom static_frac (a fake
    dashboard) with random noise above it (a fake moving road)."""
    rng = np.random.default_rng(seed)
    split = int(h * (1 - static_frac))
    static_bottom = rng.integers(0, 255, size=(h - split, w, 3), dtype=np.uint8)
    frames = []
    for _ in range(n):
        top = rng.integers(0, 255, size=(split, w, 3), dtype=np.uint8)
        frames.append(np.concatenate([top, static_bottom], axis=0))
    return frames


def test_estimate_dashboard_cutoff_finds_a_static_bottom_region():
    frames = _frames_with_static_bottom(static_frac=0.4)
    cutoff = estimate_dashboard_cutoff(frames)
    assert 0.55 <= cutoff <= 0.65  # ~0.6 = 1 - 0.4, some tolerance


def test_estimate_dashboard_cutoff_no_exclusion_when_everything_moves():
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, size=(300, 200, 3), dtype=np.uint8)
              for _ in range(5)]
    assert estimate_dashboard_cutoff(frames) == 1.0


def test_estimate_dashboard_cutoff_no_exclusion_when_whole_frame_static():
    # A stationary/parked camera (or a frozen/duplicated clip): the
    # entire frame is "static", not just a dashboard. Trusting that
    # would exclude almost everything, so this must bail out to 1.0
    # rather than returning a near-zero cutoff.
    frame = np.zeros((300, 200, 3), dtype=np.uint8)
    frames = [frame.copy() for _ in range(5)]
    assert estimate_dashboard_cutoff(frames) == 1.0


def test_estimate_dashboard_cutoff_needs_at_least_three_frames():
    frames = _frames_with_static_bottom(n=2, static_frac=0.4)
    assert estimate_dashboard_cutoff(frames) == 1.0


def test_estimate_dashboard_cutoff_ignores_a_tiny_static_sliver():
    # A couple of incidentally-static rows (e.g. a very dark, low-
    # texture strip right at the bottom) shouldn't be mistaken for a
    # real dashboard region.
    frames = _frames_with_static_bottom(static_frac=0.03)
    assert estimate_dashboard_cutoff(frames) == 1.0


def test_lane_tracker_bridges_short_dropout_and_expires():
    from src.lane_detection import LaneTracker
    tracker = LaneTracker(alpha=0.5, max_missing=2)
    clean_frame = _synthetic_lane_frame()
    blank_frame = np.full((300, 400, 3), 30, dtype=np.uint8)

    # Frame 1: both lanes detected
    l1, r1 = detect_lanes(clean_frame, tracker=tracker)
    assert l1 is not None and r1 is not None

    # Frame 2 & 3 (dropouts <= max_missing): tracker holds previous lines
    l2, r2 = detect_lanes(blank_frame, tracker=tracker)
    assert l2[:4] == l1[:4] and r2[:4] == r1[:4]
    assert np.array_equal(l2[4], l1[4]) and np.array_equal(r2[4], r1[4])
    l3, r3 = detect_lanes(blank_frame, tracker=tracker)
    assert l3[:4] == l1[:4] and r3[:4] == r1[:4]

    # Frame 4 (exceeds max_missing=2): tracker expires held lines
    l4, r4 = detect_lanes(blank_frame, tracker=tracker)
    assert l4 is None and r4 is None


def test_lane_tracker_ema_smooths_jitter():
    from src.lane_detection import LaneTracker
    tracker = LaneTracker(alpha=0.5, max_missing=2)
    l1, r1 = tracker.update((40, 300, 180, 165), (360, 300, 220, 165))
    assert l1 == (40, 300, 180, 165)

    # Second update shifts x by +20 -> EMA (0.5) should land halfway (+10)
    l2, r2 = tracker.update((60, 300, 200, 165), (380, 300, 240, 165))
    assert l2 == (50, 300, 190, 165)
    assert r2 == (370, 300, 230, 165)


def test_detect_lanes_windshield_fallback_above_dashboard():
    import cv2
    h, w = 400, 300
    # Dark interior cabin + dashboard in bottom half, lit road with converging lines in upper band
    frame = np.full((h, w, 3), 20, dtype=np.uint8)
    frame[int(h * 0.34):int(h * 0.52), :] = (90, 90, 90)
    cv2.line(frame, (int(w * 0.16), int(h * 0.50)), (int(w * 0.42), int(h * 0.36)), (240, 240, 240), 4)
    cv2.line(frame, (int(w * 0.84), int(h * 0.50)), (int(w * 0.58), int(h * 0.36)), (240, 240, 240), 4)

    left, right = detect_lanes(frame)
    assert left is not None and right is not None
    assert left[0] < right[0]
    assert left[2] < right[2]
    assert left[1] <= int(h * 0.52) and right[1] <= int(h * 0.52)


