"""
Unit tests for src/benchmark_multi_video.py and src/google_studio_eval.py.
"""

import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.benchmark_multi_video import (
    MultiVideoBenchmark,
    box_iou,
    compute_contrast,
    compute_frame_luminance,
    create_scenario_test_videos,
    discover_video_dir_scenarios,
    laplacian_variance,
    read_training_detector_metrics,
)
from src.google_studio_eval import (
    compare_raw_vs_enhanced_with_google_studio,
    evaluate_with_google_studio,
)


def test_laplacian_variance_detects_blur():
    sharp = np.zeros((100, 100, 3), dtype=np.uint8)
    sharp[::4, ::4] = 255
    blurred = cv2.GaussianBlur(sharp, (7, 7), 2.0)
    assert laplacian_variance(sharp) > laplacian_variance(blurred) * 2.0


def test_luminance_contrast_and_iou():
    black = np.zeros((50, 50, 3), dtype=np.uint8)
    white = np.full((50, 50, 3), 255, dtype=np.uint8)
    assert compute_frame_luminance(black) == 0.0
    assert compute_frame_luminance(white) == pytest.approx(1.0, abs=0.01)
    assert compute_contrast(black) == 0.0
    assert compute_contrast(white) == 0.0
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_read_training_detector_metrics():
    metrics = read_training_detector_metrics()
    assert 'vehicles_lowlight' in metrics
    assert 'potholes' in metrics
    assert 'indian_signs' in metrics
    assert metrics['vehicles_lowlight']['mAP50_pct'] > 50.0


def test_scenario_video_generation(tmp_path):
    dummy_base = str(tmp_path / 'dummy_base.mp4')
    w = cv2.VideoWriter(dummy_base, cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (128, 72))
    for _ in range(10):
        w.write(np.full((72, 128, 3), 20, dtype=np.uint8))
    w.release()

    out_dir = str(tmp_path / 'scenarios')
    meta = create_scenario_test_videos(dummy_base, out_dir, num_frames=6, force_rebuild=True)
    assert len(meta) == 5
    for name, info in meta.items():
        assert os.path.exists(info['path']), f"Missing {name}"
        assert os.path.getsize(info['path']) > 500


def test_google_studio_offline_fallbacks(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    img = np.full((64, 64, 3), 40, dtype=np.uint8)
    enh = np.full((64, 64, 3), 120, dtype=np.uint8)
    res1 = evaluate_with_google_studio(enh, api_key="", mock_fallback=True)
    assert 'enhancement_quality_score' in res1
    assert 'adas_safety_verdict' in res1

    res2 = compare_raw_vs_enhanced_with_google_studio(img, enh, api_key="", mock_fallback=True)
    assert 'visibility_improvement_score' in res2
    assert 'recommended_verdict' in res2


def test_google_studio_http_error_falls_back_without_recursion(monkeypatch):
    import src.google_studio_eval as gse

    calls = {'n': 0}

    def fake_call(*args, **kwargs):
        calls['n'] += 1
        raise RuntimeError("HTTP 404: simulated")

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSimulatedKey")
    monkeypatch.setattr(gse, "_call_gemini_vision", fake_call)
    img = np.full((32, 32, 3), 30, dtype=np.uint8)
    enh = np.full((32, 32, 3), 90, dtype=np.uint8)
    res = compare_raw_vs_enhanced_with_google_studio(img, enh, mock_fallback=True)
    assert calls['n'] == 1
    assert res['source'].startswith("offline_heuristic_fallback")


def test_multivideo_eval_honest_scoring(tmp_path):
    clip = str(tmp_path / 'clip.mp4')
    w = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (256, 144))
    for _ in range(4):
        f = np.full((144, 256, 3), 15, dtype=np.uint8)
        f[80:140, 60:66] = 210
        f[80:140, 190:196] = 210
        w.write(f)
    w.release()

    bench = MultiVideoBenchmark(device='cpu')
    res = bench.evaluate_video(clip, max_frames=4, expect_lanes=True)
    assert 'operational_score' in res
    assert 0.0 <= res['operational_score'] <= 100.0
    assert res['status'] in ('PASS', 'CONDITIONAL', 'FAIL')
    assert res['enhancement']['sharpness_ratio'] > 0.0
    if bench.midas is not None:
        assert res['depth']['valid_frames'] >= 1


def test_discover_video_dir_scenarios(tmp_path):
    for name in ('alpha.mp4', 'beta.mp4', 'notes.txt'):
        p = tmp_path / name
        p.write_bytes(b'dummy')
    found = discover_video_dir_scenarios(str(tmp_path))
    assert set(found.keys()) == {'alpha', 'beta'}
    assert found['alpha']['even_sample'] is True
