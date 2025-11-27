import argparse
import os
import os.path as osp

from typing import Tuple

import numpy as np
from PIL import Image
from diffprivlib.mechanisms import Laplace


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Anonymize face images with ε-differential privacy using Laplace noise on pixels."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Path to folder containing original JPG/PNG images.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to folder where anonymized images will be saved.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        required=True,
        help="Privacy budget ε for the Laplace mechanism (higher = less noise).",
    )
    return parser.parse_args()


def is_image_file(filename: str) -> bool:
    ext = osp.splitext(filename)[1].lower()
    return ext in SUPPORTED_EXTENSIONS


def load_image(path: str) -> np.ndarray:
    """Load image as float32 array in [0, 1], RGB."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def save_image(arr: np.ndarray, path: str) -> None:
    """Save float32 array in [0, 1] as uint8 RGB image."""
    arr_clipped = np.clip(arr, 0.0, 1.0)
    arr_uint8 = (arr_clipped * 255.0).round().astype(np.uint8)
    img = Image.fromarray(arr_uint8, mode="RGB")
    os.makedirs(osp.dirname(path), exist_ok=True)
    img.save(path)


def anonymize_image_pixels(
    img_arr: np.ndarray, epsilon: float, sensitivity: float = 1.0
) -> np.ndarray:
    """Apply Laplace ε-DP noise to each pixel value.

    Args:
        img_arr: HxWxC array of floats in [0, 1].
        epsilon: Privacy budget.
        sensitivity: Global L1 sensitivity (assumed 1.0 on normalized pixels).

    Returns:
        An anonymized image array in [0, 1].
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    # Vectorised Laplace noise: scale = sensitivity / epsilon
    scale = sensitivity / float(epsilon)
    noise = np.random.laplace(loc=0.0, scale=scale, size=img_arr.shape).astype(
        np.float32
    )
    noisy = img_arr + noise
    # Clip to valid range
    noisy = np.clip(noisy, 0.0, 1.0)
    return noisy


def process_directory(input_dir: str, output_dir: str, epsilon: float) -> None:
    if not osp.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    for root, _, files in os.walk(input_dir):
        rel_root = osp.relpath(root, input_dir)
        if rel_root == ".":
            rel_root = ""

        for fname in files:
            if not is_image_file(fname):
                continue

            in_path = osp.join(root, fname)
            out_root = osp.join(output_dir, rel_root) if rel_root else output_dir
            out_path = osp.join(out_root, fname)

            img_arr = load_image(in_path)
            anon_arr = anonymize_image_pixels(img_arr, epsilon=epsilon)
            save_image(anon_arr, out_path)


def main() -> None:
    args = parse_args()

    input_dir = osp.abspath(args.input_dir)

    # Put all relative output paths under a common "output" folder in the repo root.
    repo_root = osp.dirname(osp.abspath(__file__))
    if osp.isabs(args.output_dir):
        output_dir = args.output_dir
    else:
        output_dir = osp.join(repo_root, "output", args.output_dir)

    epsilon = float(args.epsilon)

    os.makedirs(output_dir, exist_ok=True)

    process_directory(input_dir, output_dir, epsilon)


if __name__ == "__main__":
    main()
