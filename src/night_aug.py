"""
UNLET-ADAS: Nighttime Photometric & Zero-DCE++ Domain Augmentation for YOLO
=========================================================================
Shared helper used by train_pothole.py, train_signs.py, and
train_indian_adas.py so daytime-heavy datasets (Chitholian Potholes,
Indian Traffic Signs, IDD/Indian Vehicles) generalize to real low-light
dashcam frames and Zero-DCE++ enhanced outputs.
"""

import os
import shutil
import cv2
import numpy as np
import yaml


NIGHT_YOLO_AUG_KWARGS = {
    'hsv_h': 0.02,
    'hsv_s': 0.70,
    'hsv_v': 0.65,
    'degrees': 5.0,
    'translate': 0.10,
    'scale': 0.50,
    'fliplr': 0.50,
    'mosaic': 1.0,
    'mixup': 0.15,
    'erasing': 0.20,
}


def synthesize_night_dashcam_frame(
    bgr: np.ndarray,
    rng: np.random.Generator,
    enhancer_model=None,
    device=None,
) -> np.ndarray:
    """Apply realistic underexposure, sensor noise, optional glare spot, and optional Zero-DCE++ pass."""
    f = bgr.astype(np.float32) / 255.0
    gamma = float(rng.uniform(1.8, 3.0))
    scale = float(rng.uniform(0.28, 0.55))
    dark = np.power(np.clip(f, 1e-4, 1.0), gamma) * scale

    noise = rng.normal(0.0, float(rng.uniform(0.008, 0.025)), size=dark.shape).astype(np.float32)
    dark = np.clip(dark + noise, 0.0, 1.0)

    if rng.random() < 0.45:
        h, w = dark.shape[:2]
        cx = int(rng.uniform(0.15 * w, 0.85 * w))
        cy = int(rng.uniform(0.10 * h, 0.50 * h))
        rad = int(rng.uniform(18, max(24, min(h, w) // 8)))
        glare = np.zeros((h, w), dtype=np.float32)
        cv2.circle(glare, (cx, cy), rad, 1.0, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), sigmaX=max(rad * 0.6, 5.0))
        dark = np.clip(dark + glare[:, :, None] * np.array([[[0.75, 0.90, 1.0]]], dtype=np.float32) * 0.45, 0.0, 1.0)

    dark_u8 = (dark * 255.0).astype(np.uint8)
    if enhancer_model is not None:
        from src.enhance import enhance_frame_batch
        rgb = cv2.cvtColor(dark_u8, cv2.COLOR_BGR2RGB)
        enh_rgb = enhance_frame_batch(enhancer_model, device, [rgb], preserve_detail=True)[0]
        return cv2.cvtColor(enh_rgb, cv2.COLOR_RGB2BGR)
    return dark_u8


def _resolve_train_image_dir(data_yaml: str) -> str:
    with open(data_yaml, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    train_entry = cfg.get('train', 'train/images')
    base_dir = os.path.dirname(os.path.abspath(data_yaml))
    if os.path.isabs(train_entry):
        return train_entry
    root_path = cfg.get('path')
    if root_path:
        cand = os.path.join(root_path if os.path.isabs(root_path) else os.path.join(base_dir, root_path), train_entry)
        if os.path.isdir(cand):
            return cand
    return os.path.normpath(os.path.join(base_dir, train_entry))


def augment_yolo_dataset_lowlight(
    data_yaml: str,
    fraction: float = 0.5,
    enhancer_weights: str | None = None,
    seed: int = 42,
) -> int:
    """
    Create paired night/enhanced copies (prefix 'nightaug_') inside a YOLO
    training split with matching label files. Idempotent: skips files
    already prefixed with 'nightaug_'. Returns count of created samples.
    """
    img_dir = _resolve_train_image_dir(data_yaml)
    if not os.path.isdir(img_dir):
        return 0

    if os.path.basename(img_dir) == 'images':
        lbl_dir = os.path.join(os.path.dirname(img_dir), 'labels')
    elif 'images' in img_dir.split(os.sep):
        parts = img_dir.split(os.sep)
        idx = len(parts) - 1 - parts[::-1].index('images')
        parts[idx] = 'labels'
        lbl_dir = os.sep.join(parts)
    else:
        lbl_dir = os.path.join(os.path.dirname(img_dir), 'labels')

    enhancer_model, device = None, None
    if enhancer_weights and os.path.isfile(enhancer_weights):
        import torch
        from src.model import build_model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        enhancer_model = build_model().to(device).eval()
        enhancer_model.load_state_dict(torch.load(enhancer_weights, map_location=device))

    exts = ('.jpg', '.jpeg', '.png')
    src_imgs = sorted(
        f for f in os.listdir(img_dir)
        if f.lower().endswith(exts) and not f.startswith('nightaug_')
    )
    if not src_imgs:
        return 0

    rng = np.random.default_rng(seed)
    keep_n = max(1, int(round(len(src_imgs) * float(fraction))))
    chosen = rng.choice(len(src_imgs), size=min(keep_n, len(src_imgs)), replace=False)

    created = 0
    for idx in chosen:
        fname = src_imgs[int(idx)]
        out_img = os.path.join(img_dir, f'nightaug_{fname}')
        if os.path.exists(out_img):
            continue
        bgr = cv2.imread(os.path.join(img_dir, fname))
        if bgr is None:
            continue
        night_bgr = synthesize_night_dashcam_frame(bgr, rng, enhancer_model=enhancer_model, device=device)
        cv2.imwrite(out_img, night_bgr)

        stem = os.path.splitext(fname)[0]
        src_lbl = os.path.join(lbl_dir, f'{stem}.txt')
        if os.path.isfile(src_lbl):
            shutil.copy2(src_lbl, os.path.join(lbl_dir, f'nightaug_{stem}.txt'))
        created += 1

    return created
