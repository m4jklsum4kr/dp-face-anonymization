import argparse
import csv
import os
import os.path as osp
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from PIL import Image


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def is_image_file(filename: str) -> bool:
    ext = osp.splitext(filename)[1].lower()
    return ext in SUPPORTED_EXTENSIONS


def parse_label_from_name(filename: str) -> str:
    """Derive identity label from filename prefix before first underscore.

    Examples:
        004_01_01_o_m_a_a.jpg -> label "004"
        KA_01_AN1_39.jpg      -> label "KA"
        subject01_01_...png   -> label "subject01"
    """
    base = osp.basename(filename)
    name, _ = osp.splitext(base)
    parts = name.split("_")
    return parts[0] if parts else name


class FacesDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_label_mapping(image_dir: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    labels_set = set()
    for fname in os.listdir(image_dir):
        if not is_image_file(fname):
            continue
        label_str = parse_label_from_name(fname)
        labels_set.add(label_str)

    label_str_to_idx: Dict[str, int] = {}
    idx_to_label_str: Dict[int, str] = {}
    for idx, label_str in enumerate(sorted(labels_set)):
        label_str_to_idx[label_str] = idx
        idx_to_label_str[idx] = label_str

    return label_str_to_idx, idx_to_label_str


def collect_samples(image_dir: str, label_str_to_idx: Dict[str, int]) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    for fname in os.listdir(image_dir):
        if not is_image_file(fname):
            continue
        label_str = parse_label_from_name(fname)
        if label_str not in label_str_to_idx:
            continue
        label_idx = label_str_to_idx[label_str]
        samples.append((osp.join(image_dir, fname), label_idx))
    return samples


def create_model(num_classes: int) -> nn.Module:
    # Use a small pretrained CNN as feature extractor (ResNet18) and replace final layer.
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total > 0 else 0.0


@torch.no_grad()
def evaluate_per_identity(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[int, Tuple[int, int]]:
    """Return per-identity statistics: {label_idx: (n_correct, n_total)}."""
    model.eval()
    stats: Dict[int, Tuple[int, int]] = {}
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        for y, y_pred in zip(labels.tolist(), preds.tolist()):
            correct, total = stats.get(y, (0, 0))
            total += 1
            if y == y_pred:
                correct += 1
            stats[y] = (correct, total)
    return stats


def train_classifier(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
) -> nn.Module:
    model = create_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_acc={val_acc:.4f}")

    return model


def build_dataloaders(
    image_dir: str,
    label_str_to_idx: Dict[str, int],
    batch_size: int = 32,
    val_split: float = 0.2,
) -> Tuple[DataLoader, DataLoader]:
    samples = collect_samples(image_dir, label_str_to_idx)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    dataset = FacesDataset(samples, transform=transform)

    if len(dataset) < 2:
        raise ValueError("Not enough images to split into train/val")

    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def build_test_loader(
    image_dir: str,
    label_str_to_idx: Dict[str, int],
    batch_size: int = 32,
) -> DataLoader:
    samples = collect_samples(image_dir, label_str_to_idx)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    dataset = FacesDataset(samples, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an identity classifier on original faces and evaluate on original and DP-anonymized images.",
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
        default="classifier_results.csv",
        help="Output CSV filename (stored under output/metrics/).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size.",
    )
    return parser.parse_args()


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

    # Label mapping from original directory
    label_str_to_idx, idx_to_label_str = build_label_mapping(original_dir)
    num_classes = len(label_str_to_idx)
    print(f"Found {num_classes} identities.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = build_dataloaders(
        original_dir,
        label_str_to_idx,
        batch_size=args.batch_size,
    )

    model = train_classifier(
        train_loader,
        val_loader,
        num_classes=num_classes,
        device=device,
        epochs=args.epochs,
    )

    # Prepare metrics output directory
    metrics_dir = osp.join(repo_root, "output", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    output_csv_path = osp.join(metrics_dir, args.output_csv)
    output_csv_by_id_path = osp.join(metrics_dir, "classifier_results_by_id.csv")

    # Evaluate on original and anonymized datasets (overall)
    results: List[Tuple[str, float]] = []

    test_loader_orig = build_test_loader(
        original_dir,
        label_str_to_idx,
        batch_size=args.batch_size,
    )
    acc_orig = evaluate(model, test_loader_orig, device)
    print(f"Test accuracy on original images: {acc_orig:.4f}")
    results.append(("original", acc_orig))

    test_loaders_anon: List[Tuple[str, DataLoader]] = []
    for d_path in anon_dirs:
        name = osp.basename(d_path.rstrip(os.sep))
        test_loader_anon = build_test_loader(
            d_path,
            label_str_to_idx,
            batch_size=args.batch_size,
        )
        acc_anon = evaluate(model, test_loader_anon, device)
        print(f"Test accuracy on anonymized images ({name}): {acc_anon:.4f}")
        results.append((name, acc_anon))
        test_loaders_anon.append((name, test_loader_anon))

    # Write overall accuracy CSV
    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "accuracy"])
        for name, acc in results:
            writer.writerow([name, acc])

    print(f"Saved overall results to {output_csv_path}")

    # Per-identity accuracies
    per_id_rows: List[Tuple[str, str, int, int, float]] = []

    # Original
    stats_orig = evaluate_per_identity(model, test_loader_orig, device)
    for label_idx, (correct, total) in stats_orig.items():
        ident = idx_to_label_str.get(label_idx, str(label_idx))
        acc = correct / total if total > 0 else 0.0
        per_id_rows.append(("original", ident, correct, total, acc))

    # Anonymized datasets
    for name, loader in test_loaders_anon:
        stats_anon = evaluate_per_identity(model, loader, device)
        for label_idx, (correct, total) in stats_anon.items():
            ident = idx_to_label_str.get(label_idx, str(label_idx))
            acc = correct / total if total > 0 else 0.0
            per_id_rows.append((name, ident, correct, total, acc))

    with open(output_csv_by_id_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "identity", "n_correct", "n_total", "accuracy"])
        for dataset_name, ident, correct, total, acc in per_id_rows:
            writer.writerow([dataset_name, ident, correct, total, acc])

    print(f"Saved per-identity results to {output_csv_by_id_path}")


if __name__ == "__main__":
    main()
