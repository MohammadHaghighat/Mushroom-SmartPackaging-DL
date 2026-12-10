"""Sample-ID grouped 5-fold cross-validation dataset and data augmentation pipelines."""

import json
import re
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

CLASS_NAMES = ["Very Healthy", "Healthy", "Spoiled", "Very Spoiled"]

SPOILAGE_THRESHOLDS = {
    "Control": 7.0,
    "1SKEO.2CEO": 20.0,
    "2SKEO.1CEO": 20.0,
}

TREATMENT_TO_INDEX = {
    "Control": 0,
    "1SKEO.2CEO": 1,
    "2SKEO.1CEO": 2,
}

LABEL_MAPPING = {
    ("Control", 1): 0, ("Control", 3): 0,
    ("Control", 5): 1,
    ("Control", 7): 2,
    ("Control", 9): 3, ("Control", 11): 3, ("Control", 13): 3, ("Control", 16): 3, ("Control", 20): 3,
    ("1SKEO.2CEO", 1): 0, ("1SKEO.2CEO", 3): 0, ("1SKEO.2CEO", 5): 0, ("1SKEO.2CEO", 7): 0, ("1SKEO.2CEO", 9): 0,
    ("1SKEO.2CEO", 11): 1, ("1SKEO.2CEO", 13): 1, ("1SKEO.2CEO", 16): 1,
    ("1SKEO.2CEO", 20): 2,
    ("2SKEO.1CEO", 1): 0, ("2SKEO.1CEO", 3): 0, ("2SKEO.1CEO", 5): 0, ("2SKEO.1CEO", 7): 0, ("2SKEO.1CEO", 9): 0,
    ("2SKEO.1CEO", 11): 1, ("2SKEO.1CEO", 13): 1, ("2SKEO.1CEO", 16): 1,
    ("2SKEO.1CEO", 20): 2,
}

CV_SPLITS = {
    "fold_0": {"train": [1, 2, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 20, 21], "val": [3, 11], "test": [6, 16, 19, 22]},
    "fold_1": {"train": [2, 3, 5, 6, 8, 9, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22], "val": [7, 14], "test": [1, 4, 10, 19]},
    "fold_2": {"train": [1, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 17, 19, 21, 22], "val": [9, 18], "test": [2, 5, 13, 20]},
    "fold_3": {"train": [1, 2, 3, 4, 5, 6, 7, 9, 10, 13, 14, 16, 18, 19, 20, 22], "val": [12, 21], "test": [8, 11, 15, 17]},
    "fold_4": {"train": [1, 2, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 19, 20, 22], "val": [5, 17], "test": [3, 7, 12, 14, 18]},
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def calculate_rsl(treatment: str, current_day: int | float) -> float:
    """Compute Remaining Shelf Life (RSL in days) clamped at zero."""
    thresh = SPOILAGE_THRESHOLDS.get(treatment, 7.0)
    return float(max(0.0, thresh - current_day))


def load_cv_splits(splits_path: Path | str | None = None) -> dict:
    """Load 5-fold package splits from JSON if provided, otherwise return default V3 plan."""
    if splits_path is None:
        return CV_SPLITS
    with open(splits_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("folds", data)


def get_transforms(mode: str = "classification", split: str = "train") -> transforms.Compose:
    """Return deterministic eval transforms or stochastic training augmentations."""
    if split != "train":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    if mode == "classification":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.15), value="random"),
        ])

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=25),
        transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.20), value="random"),
    ])


class MushroomCVDataset(torch.utils.data.Dataset):
    """Biological package-grouped dataset guaranteeing zero data leakage across folds."""

    _SAMPLE_PATTERN = re.compile(r"^(\d+)-([bBsS])\.")

    def __init__(
        self,
        root_dir: Path | str,
        fold_idx: int = 0,
        split: str = "train",
        transform=None,
        mode: str = "classification",
        splits: dict | None = None,
    ):
        self.root_dir = Path(root_dir)
        self.fold_idx = fold_idx
        self.split = split.lower()
        self.transform = transform
        self.mode = mode

        fold_map = splits or CV_SPLITS
        fold_data = fold_map[f"fold_{fold_idx}"]
        self.allowed_ids = (
            set(fold_data[self.split]) if self.split != "all" else set(range(1, 23))
        )
        self.samples = self._load_samples()

    def _load_samples(self) -> list:
        samples = []
        for p in sorted(self.root_dir.glob("*/*/*.*")):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            day_str = p.parent.name
            treat = p.parent.parent.name
            if not day_str.isdigit() or treat not in TREATMENT_TO_INDEX:
                continue

            match = self._SAMPLE_PATTERN.match(p.name)
            if not match:
                continue
            sample_id = int(match.group(1))
            if sample_id not in self.allowed_ids:
                continue

            day = int(day_str)
            target_cls = LABEL_MAPPING.get((treat, day))
            if target_cls is None:
                continue

            if self.mode == "classification":
                samples.append((p, target_cls))
            else:
                rsl = calculate_rsl(treat, day)
                t_idx = TREATMENT_TO_INDEX[treat]
                samples.append((p, t_idx, target_cls, rsl))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if self.mode == "classification":
            path, target = self.samples[idx]
            img = Image.open(path).convert("RGB")
            if self.transform:
                img = self.transform(img)
            return img, torch.tensor(target, dtype=torch.long)

        path, t_idx, target_cls, rsl = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        treat_onehot = torch.zeros(3, dtype=torch.float32)
        treat_onehot[t_idx] = 1.0
        return (
            img,
            treat_onehot,
            torch.tensor(target_cls, dtype=torch.long),
            torch.tensor([rsl], dtype=torch.float32),
        )
