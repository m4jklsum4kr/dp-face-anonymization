import argparse
import csv
import os
import os.path as osp
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def is_image_file(filename: str) -> bool:
    ext = osp.splitext(filename)[1].lower()
    return ext in SUPPORTED_EXTENSIONS


def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def mse(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    diff = a - b
    return float(np.mean(diff * diff))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = mse(a, b)
    if m == 0:
        return float("inf")
    max_i = 1.0
    return 10.0 * np.log10((max_i * max_i) / m)


def parse_id_from_name(filename: str) -> str:
    base = osp.basename(filename)
    name, _ = osp.splitext(base)
    parts = name.split("_")
    return parts[0] if parts else name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute similarity metrics (MSE, PSNR) between original and anonymized images "
            "aggregated per identity (ID parsed from filename prefix before first underscore)."
        ),
    )
    parser.add_argument(
        "--original_dir",
        type=str,
        required=True,
        help="Directory with original images (e.g. sample_faces)",
    )
    parser.add_argument(
        "--anon_dirs",
        type=str,
        nargs="+",
        required=True,
        help=(
            "One or more directories with anonymized images sharing the same filenames "
            "(e.g. output/sample_faces_dp_eps_0.5 output/sample_faces_dp_eps_1.0)"
        ),
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="similarity_results_by_id.csv",
        help="Output CSV filename (stored under output/metrics/).",
    )
    return parser.parse_args()


def collect_filenames(directory: str) -> List[str]:
    return sorted(
        [f for f in os.listdir(directory) if is_image_file(f)],
    )


def main() -> None:
    args = parse_args()

    repo_root = osp.dirname(osp.abspath(__file__))

    original_dir = args.original_dir
    if not osp.isabs(original_dir):
        original_dir = osp.join(repo_root, original_dir)
    if not osp.isdir(original_dir):
        raise FileNotFoundError(f"Original directory not found: {original_dir}")

    anon_dirs: List[str] = []
    for d in args.anon_dirs:
        if not osp.isabs(d):
            d_path = osp.join(repo_root, d)
        else:
            d_path = d
        if not osp.isdir(d_path):
            raise FileNotFoundError(f"Anonymized directory not found: {d_path}")
        anon_dirs.append(d_path)

    orig_files = collect_filenames(original_dir)
    if not orig_files:
        raise ValueError(f"No images found in original_dir: {original_dir}")

    # Prepare metrics output directory
    metrics_dir = osp.join(repo_root, "output", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    output_csv_path = osp.join(metrics_dir, args.output_csv)

    # rows: dataset, id, n_images, mean_mse, mean_psnr
    rows: List[Tuple[str, str, int, float, float]] = []

    for anon_dir in anon_dirs:
        anon_name = osp.basename(anon_dir.rstrip(os.sep))

        # per-ID accumulators
        id_mses: Dict[str, List[float]] = {}
        id_psnrs: Dict[str, List[float]] = {}

        for fname in orig_files:
            orig_path = osp.join(original_dir, fname)
            anon_path = osp.join(anon_dir, fname)
            if not osp.isfile(anon_path):
                continue

            orig_img = load_image(orig_path)
            anon_img = load_image(anon_path)

            try:
                m = mse(orig_img, anon_img)
                p = psnr(orig_img, anon_img)
            except ValueError:
                continue

            ident = parse_id_from_name(fname)
            id_mses.setdefault(ident, []).append(m)
            id_psnrs.setdefault(ident, []).append(p)

        if not id_mses:
            print(f"Warning: no overlapping images between {original_dir} and {anon_dir}")
            continue

        for ident in sorted(id_mses.keys()):
            mses = id_mses[ident]
            psnrs = id_psnrs.get(ident, [])
            if not mses or not psnrs:
                continue
            mean_mse = float(np.mean(mses))
            mean_psnr = float(np.mean(psnrs))
            n_images = len(mses)
            print(
                f"{anon_name} | ID={ident}: n={n_images}, "
                f"mean MSE={mean_mse:.6f}, mean PSNR={mean_psnr:.2f} dB"
            )
            rows.append((anon_name, ident, n_images, mean_mse, mean_psnr))

    # Write CSV
    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "identity", "n_images", "mse", "psnr_db"])
        for dataset_name, ident, n, m, p in rows:
            writer.writerow([dataset_name, ident, n, m, p])

    print(f"Saved per-identity similarity results to {output_csv_path}")


if __name__ == "__main__":
    main()
