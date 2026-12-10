"""Offline unit tests for src/night_aug.py."""
import os
import cv2
import numpy as np
import yaml

from src.night_aug import augment_yolo_dataset_lowlight, synthesize_night_dashcam_frame


def test_synthesize_night_dashcam_frame_darkens_day_image():
    day = np.full((64, 64, 3), 200, dtype=np.uint8)
    rng = np.random.default_rng(7)
    night = synthesize_night_dashcam_frame(day, rng)
    assert night.shape == day.shape
    assert night.dtype == np.uint8
    assert float(night.mean()) < float(day.mean()) * 0.7


def test_augment_yolo_dataset_lowlight_creates_paired_samples_and_is_idempotent(tmp_path):
    img_dir = tmp_path / 'train' / 'images'
    lbl_dir = tmp_path / 'train' / 'labels'
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    for idx in range(4):
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        cv2.imwrite(str(img_dir / f'sample_{idx}.jpg'), img)
        (lbl_dir / f'sample_{idx}.txt').write_text('0 0.5 0.5 0.3 0.3\n', encoding='utf-8')

    yaml_path = tmp_path / 'data.yaml'
    yaml.safe_dump({'train': 'train/images', 'val': 'train/images', 'nc': 1, 'names': ['pothole']}, open(yaml_path, 'w'))

    added = augment_yolo_dataset_lowlight(str(yaml_path), fraction=0.5, seed=1)
    assert added == 2
    aug_imgs = [f for f in os.listdir(img_dir) if f.startswith('nightaug_')]
    assert len(aug_imgs) == 2
    for f in aug_imgs:
        stem = os.path.splitext(f)[0]
        assert (lbl_dir / f'{stem}.txt').read_text(encoding='utf-8') == '0 0.5 0.5 0.3 0.3\n'

    # Re-running chooses from non-nightaug sources without duplicating existing nightaug_ files
    added_again = augment_yolo_dataset_lowlight(str(yaml_path), fraction=0.5, seed=1)
    assert added_again == 0
