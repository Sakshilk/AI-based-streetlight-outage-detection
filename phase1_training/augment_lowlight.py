import os
import shutil
import cv2
from pathlib import Path

DATASET_DIR = Path("streetlight-detection-1")
TRAIN_IMG_DIR = DATASET_DIR / "train" / "images"
TRAIN_LBL_DIR = DATASET_DIR / "train" / "labels"

def apply_clahe_bgr(image, clip_limit=2.5, tile_grid_size=(8, 8)):
    """Enhance local contrast in low-light images using CLAHE on the L-channel."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l_channel)

    merged = cv2.merge((cl, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def augment_training_set():
    if not TRAIN_IMG_DIR.exists():
        raise FileNotFoundError(f"Training folder not found at {TRAIN_IMG_DIR}")

    image_files = [
        p for p in TRAIN_IMG_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.stem.startswith("clahe_")
    ]

    created = 0
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        enhanced = apply_clahe_bgr(img)
        new_img_name = f"clahe_{img_path.name}"
        cv2.imwrite(str(TRAIN_IMG_DIR / new_img_name), enhanced)

        # Copy corresponding YOLO annotation file
        lbl_path = TRAIN_LBL_DIR / f"{img_path.stem}.txt"
        if lbl_path.exists():
            new_lbl_name = f"clahe_{img_path.stem}.txt"
            shutil.copy(lbl_path, TRAIN_LBL_DIR / new_lbl_name)
            created += 1

    print(f"CLAHE augmentation complete: added {created} enhanced training images and labels.")

if __name__ == "__main__":
    augment_training_set()