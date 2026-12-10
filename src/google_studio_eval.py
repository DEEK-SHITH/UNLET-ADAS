"""
UNLET-ADAS: Google AI Studio / Gemini Vision Multimodal Evaluator
================================================================
Provides zero-shot Vision-Language Model (VLM) evaluation of ADAS road scenes
using Google AI Studio (Gemini Flash/Pro models).

Evaluates:
  1. Enhancement Visual Naturalness & Artifact Suppression (1-10)
  2. Indian Road Traffic Scene Understanding (Auto-Rickshaws, Bikes, Cattle, Stray Dogs)
  3. Road Surface Hazards (Potholes, Road Cuts, Trenches)
  4. Raw vs. UNLET-ADAS Enhanced Before/After Comparison (--compare)
  5. Overall ADAS Safety Verdict (SAFE, CAUTION, CRITICAL)

Usage:
    # Set your free API key from https://aistudio.google.com/
    $env:GEMINI_API_KEY="your_api_key_here"     # Windows PowerShell

    python src/google_studio_eval.py --image path/to/image.jpg
    python src/google_studio_eval.py --compare raw.jpg enhanced.jpg
    python src/google_studio_eval.py --video results/original_night_drive.mp4 --frames 3
"""

import argparse
import base64
import json
import os
import sys
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def encode_image_to_base64(img_rgb: np.ndarray, quality: int = 85) -> str:
    """Encodes an RGB numpy array to a base64 JPEG string."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Failed to encode image to JPEG")
    return base64.b64encode(buf).decode('utf-8')


ADAS_EVAL_SYSTEM_PROMPT = """You are an expert Autonomous Driving (ADAS) Safety and Computer Vision Evaluator.
Analyze the provided nighttime or low-light road driving camera image(s).

Evaluate the scene strictly according to Indian driving environments and ADAS safety requirements:
1. Low-Light Enhancement Quality: Is road surface and periphery clearly visible? Any over-exposure, noise grain, or blur?
2. Heterogeneous Traffic Detection: Identify Auto-Rickshaws, Two-Wheelers, Cars, Trucks, Buses, Pedestrians, and Stray Animals (Cattle, Dogs).
3. Road Surface Hazards: Identify Potholes, Road Trenches, speed breakers, or broken tarmac.
4. Lane & Boundary Markings: Are lane lines or road edges discernable?
5. Safety Risk Classification: Rate overall immediate risk as SAFE, CAUTION, or CRITICAL.

Respond ONLY with valid JSON using this exact schema:
{
  "enhancement_quality_score": <float 1.0 to 10.0>,
  "sharpness_rating": "<Blurry | Acceptable | Crisp>",
  "detected_traffic": [
    {"type": "<Auto-Rickshaw|Motorcycle|Car|Truck|Bus|Pedestrian|Dog|Cattle>", "risk": "<LOW|MEDIUM|HIGH>", "location": "<Left|Center|Right>"}
  ],
  "road_hazards": [
    {"type": "<Pothole|Trench|Debris|SpeedBreaker>", "severity": "<MINOR|MODERATE|SEVERE>"}
  ],
  "lane_visibility": "<Clear | Faint | Invisible>",
  "adas_safety_verdict": "<SAFE | CAUTION | CRITICAL>",
  "technical_summary": "<1-2 sentence assessment>"
}"""


COMPARE_EVAL_SYSTEM_PROMPT = """You are an expert Autonomous Driving (ADAS) Computer Vision Reviewer.
Image 1 is the RAW camera input; Image 2 is the UNLET-ADAS ENHANCED frame.

Compare Image 2 against Image 1 strictly:
1. Does Image 2 reveal more vehicles, pedestrians, stray animals, potholes, or lane lines than Image 1?
2. Does Image 2 avoid over-exposure/bleaching and retain crisp edge sharpness?
Respond ONLY with valid JSON:
{
  "visibility_improvement_score": <float 1.0 to 10.0>,
  "sharpness_preserved": <true | false>,
  "overexposure_detected": <true | false>,
  "raw_visible_objects_count": <int>,
  "enhanced_visible_objects_count": <int>,
  "recommended_verdict": "<PASS | CONDITIONAL | FAIL>",
  "technical_summary": "<1-2 sentence comparison>"
}"""


def _offline_heuristic_single(img_rgb: np.ndarray) -> Dict[str, Any]:
    """Calibrated local image quality fallback when GEMINI_API_KEY is unset."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lum = float(gray.mean() / 255.0)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std() / 255.0)
    is_crisp = sharp >= 80.0
    score = float(np.clip(4.0 + min(lum / 0.25, 1.0) * 3.0 + min(contrast / 0.20, 1.0) * 2.5, 1.0, 9.8))
    return {
        "source": "offline_heuristic_fallback (Set GEMINI_API_KEY for Google AI Studio)",
        "enhancement_quality_score": round(score, 1),
        "sharpness_rating": "Crisp" if is_crisp else ("Acceptable" if sharp >= 25.0 else "Blurry"),
        "detected_traffic": [],
        "road_hazards": [],
        "lane_visibility": "Clear" if lum >= 0.14 else "Faint",
        "adas_safety_verdict": "SAFE" if lum >= 0.18 else "CAUTION",
        "technical_summary": (
            f"Normalized luminance {lum:.3f}, contrast {contrast:.3f}, "
            f"Laplacian variance {sharp:.1f}."
        ),
    }


def _call_gemini_vision(
    images_rgb: List[np.ndarray],
    prompt: str,
    api_key: str,
    model_name: str,
) -> Dict[str, Any]:
    import urllib.error
    import urllib.request

    is_vertex_express = api_key.startswith('AQ.')
    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for img in images_rgb:
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": encode_image_to_base64(img),
            }
        })

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.2,
            "response_mime_type": "application/json",
        },
    }
    req_data = json.dumps(payload).encode('utf-8')

    candidate_models = [model_name]
    if model_name != 'gemini-2.5-flash':
        candidate_models.append('gemini-2.5-flash')

    last_err: Optional[Exception] = None
    for mdl in candidate_models:
        if is_vertex_express:
            url = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{mdl}:generateContent"
            headers = {'Content-Type': 'application/json', 'x-goog-api-key': api_key}
            source_tag = f"Vertex AI Express ({mdl})"
        else:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            headers = {'Content-Type': 'application/json'}
            source_tag = f"Google AI Studio ({mdl})"

        req = urllib.request.Request(url, data=req_data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                res_json = json.loads(response.read().decode('utf-8'))
                raw_text = res_json['candidates'][0]['content']['parts'][0]['text']
                parsed = json.loads(raw_text)
                parsed['source'] = source_tag
                return parsed
        except urllib.error.HTTPError as e:
            body = ''
            try:
                body = e.read().decode('utf-8')
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code} ({mdl}): {body or e.reason}")
            if e.code == 404 and mdl != candidate_models[-1]:
                continue
            raise last_err
    raise last_err or RuntimeError("Gemini request failed")


def evaluate_with_google_studio(
    img_rgb: np.ndarray,
    api_key: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
    mock_fallback: bool = True,
) -> Dict[str, Any]:
    """Submits a single ADAS frame to Google AI Studio Gemini API."""
    key = os.environ.get("GEMINI_API_KEY") if api_key is None else api_key
    if not key:
        if mock_fallback:
            return _offline_heuristic_single(img_rgb)
        raise ValueError("GEMINI_API_KEY not found. Set GEMINI_API_KEY or pass mock_fallback=True.")

    try:
        return _call_gemini_vision([img_rgb], ADAS_EVAL_SYSTEM_PROMPT, key, model_name)
    except Exception as e:
        print(f"[Google AI Studio Error] {e}", file=sys.stderr)
        if mock_fallback:
            return _offline_heuristic_single(img_rgb)
        raise


def _offline_heuristic_compare(raw_rgb: np.ndarray, enh_rgb: np.ndarray) -> Dict[str, Any]:
    g_raw = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY)
    g_enh = cv2.cvtColor(enh_rgb, cv2.COLOR_RGB2GRAY)
    l0, l1 = float(g_raw.mean() / 255.0), float(g_enh.mean() / 255.0)
    s0, s1 = float(cv2.Laplacian(g_raw, cv2.CV_64F).var()), float(cv2.Laplacian(g_enh, cv2.CV_64F).var())
    sharp_ok = s1 >= 0.90 * max(s0, 1e-4)
    overexp = l1 > 0.72
    score = float(np.clip(5.0 + ((l1 - l0) / max(l0, 0.05)) * 1.5 + (1.5 if sharp_ok else -2.0), 1.0, 9.8))
    return {
        "source": "offline_heuristic_fallback (Set GEMINI_API_KEY for Google AI Studio)",
        "visibility_improvement_score": round(score, 1),
        "sharpness_preserved": bool(sharp_ok),
        "overexposure_detected": bool(overexp),
        "raw_visible_objects_count": 0,
        "enhanced_visible_objects_count": 0,
        "recommended_verdict": "PASS" if (sharp_ok and not overexp and l1 >= l0) else "CONDITIONAL",
        "technical_summary": (
            f"Luminance {l0:.3f} -> {l1:.3f}, Laplacian sharpness {s0:.1f} -> {s1:.1f}."
        ),
    }


def compare_raw_vs_enhanced_with_google_studio(
    raw_rgb: np.ndarray,
    enh_rgb: np.ndarray,
    api_key: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
    mock_fallback: bool = True,
) -> Dict[str, Any]:
    """Compares raw low-light vs UNLET-ADAS enhanced frames via Gemini Vision."""
    key = os.environ.get("GEMINI_API_KEY") if api_key is None else api_key
    if not key:
        if not mock_fallback:
            raise ValueError("GEMINI_API_KEY not found.")
        return _offline_heuristic_compare(raw_rgb, enh_rgb)

    try:
        return _call_gemini_vision([raw_rgb, enh_rgb], COMPARE_EVAL_SYSTEM_PROMPT, key, model_name)
    except Exception as e:
        print(f"[Google AI Studio Error] {e}", file=sys.stderr)
        if mock_fallback:
            return _offline_heuristic_compare(raw_rgb, enh_rgb)
        raise


def _load_rgb_image(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise SystemExit(f"Error: Image file not found: {path}")
    bgr = cv2.imread(path)
    if bgr is None:
        raise SystemExit(f"Error: Could not decode image file: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _extract_video_frame_rgb(video_path: str, frame_idx: int = 0) -> np.ndarray:
    if not os.path.exists(video_path):
        raise SystemExit(f"Error: Video file not found: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Error: Could not open video file: {video_path}")
    if frame_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, bgr = cap.read()
    cap.release()
    if not ret or bgr is None:
        raise SystemExit(f"Error: Could not read frame {frame_idx} from {video_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', help='Path to single image to evaluate.')
    parser.add_argument('--compare', nargs=2, metavar=('RAW', 'ENHANCED'), help='Compare raw vs enhanced image.')
    parser.add_argument('--video', help='Path to MP4 video: extracts frame, enhances via UNLET-ADAS, and compares via Gemini.')
    parser.add_argument('--frame_idx', type=int, default=0, help='Frame index to sample when using --video.')
    parser.add_argument('--model', default='gemini-2.5-flash', help='Gemini model in Google AI Studio / Vertex Express.')
    parser.add_argument('--api_key', help='Google AI Studio API key (or set GEMINI_API_KEY env var).')
    args = parser.parse_args()

    if args.compare:
        raw_p, enh_p = args.compare
        raw_rgb = _load_rgb_image(raw_p)
        enh_rgb = _load_rgb_image(enh_p)
        res = compare_raw_vs_enhanced_with_google_studio(raw_rgb, enh_rgb, api_key=args.api_key, model_name=args.model)
    elif args.video:
        import torch
        from src.model import build_model
        from src.enhance import enhance_frame_batch

        raw_rgb = _extract_video_frame_rgb(args.video, frame_idx=args.frame_idx)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        enhancer = build_model().to(device).eval()
        weights = os.path.join(ROOT, 'app', 'zerodce_cbam_best.pt')
        if os.path.exists(weights):
            enhancer.load_state_dict(torch.load(weights, map_location=device))
        enh_rgb = enhance_frame_batch(
            enhancer, device, [raw_rgb], size=256, adaptive=True,
            dark_thresh=0.18, bright_thresh=0.40, orig_frames_rgb=[raw_rgb],
            preserve_detail=True, target_lum=0.32,
        )[0]
        res = compare_raw_vs_enhanced_with_google_studio(raw_rgb, enh_rgb, api_key=args.api_key, model_name=args.model)
    elif args.image:
        img_rgb = _load_rgb_image(args.image)
        res = evaluate_with_google_studio(img_rgb, api_key=args.api_key, model_name=args.model)
    else:
        parser.print_help()
        return

    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
