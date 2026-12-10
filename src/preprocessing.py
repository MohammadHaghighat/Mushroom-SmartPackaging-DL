"""LAB-CLAHE preprocessing utilities for glare suppression on zip-lock packaged mushrooms."""

from pathlib import Path

import cv2
import numpy as np


def apply_lab_clahe(
    rgb_image: np.ndarray,
    size: tuple[int, int] = (224, 224),
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE strictly on the CIE L* luminance channel and return RGB output."""
    resized = cv2.resize(rgb_image, size)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)
    enhanced_lab = cv2.merge([l_enhanced, a_chan, b_chan])
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)


def preprocess_directory(
    input_dir: Path | str,
    output_dir: Path | str,
    size: tuple[int, int] = (224, 224),
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> int:
    """Batch-preprocess treatment/day image directories into a 224x224 LAB-CLAHE mirror."""
    src_root = Path(input_dir)
    dst_root = Path(output_dir)
    processed_count = 0

    for img_path in sorted(src_root.glob("*/*/*.*")):
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        enhanced_rgb = apply_lab_clahe(
            rgb, size=size, clip_limit=clip_limit, tile_grid_size=tile_grid_size
        )

        rel_path = img_path.relative_to(src_root)
        out_path = dst_root / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR))
        processed_count += 1

    return processed_count
