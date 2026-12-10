"""Training and 5-fold cross-validation CLI runner for Cascaded V3 pipeline."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .dataset import MushroomCVDataset, get_transforms
from .models import (
    CascadedResNetRSL,
    build_resnet50_cls,
    build_swin_t_cls,
    predict_cascaded_rsl_tta,
    predict_cls_tta,
)

CASCADED_HEAD_PREFIXES = {"pool_proj", "cond_embed", "film", "rsl_head", "aux_cls_head"}


def _split_opt_groups(model: nn.Module, head_prefixes: set[str], bb_lr: float, head_lr: float) -> list[dict]:
    bb_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        target = head_params if any(prefix in name for prefix in head_prefixes) else bb_params
        target.append(param)
    return [
        {"params": bb_params, "lr": bb_lr, "weight_decay": 1e-4},
        {"params": head_params, "lr": head_lr, "weight_decay": 1e-4},
    ]


def train_phase1_fold(
    dataset_dir: Path,
    checkpoint_dir: Path,
    arch: str,
    fold_idx: int,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 16,
) -> dict:
    """Train and evaluate a Phase 1 classification backbone on one CV fold."""
    train_ds = MushroomCVDataset(dataset_dir, fold_idx, "train", get_transforms("classification", "train"), "classification")
    val_ds = MushroomCVDataset(dataset_dir, fold_idx, "val", get_transforms("classification", "val"), "classification")
    test_ds = MushroomCVDataset(dataset_dir, fold_idx, "test", get_transforms("classification", "test"), "classification")

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = (build_resnet50_cls() if arch == "resnet50" else build_swin_t_cls()).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(_split_opt_groups(model, {"fc", "head"}, bb_lr=1e-4, head_lr=1e-3))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    ckpt_path = checkpoint_dir / "phase1" / f"best_{arch}_fold{fold_idx}.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0

    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        v_preds, v_trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                v_preds.extend(model(x.to(device)).argmax(dim=1).cpu().numpy())
                v_trues.extend(y.numpy())
        val_f1 = float(f1_score(v_trues, v_preds, average="macro"))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({"state_dict": model.state_dict()}, ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["state_dict"])
    model.eval()
    t_trues, t_preds_tta, t_probs_tta = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            p_tta = predict_cls_tta(model, x.to(device))
            t_trues.extend(y.numpy())
            t_preds_tta.extend(p_tta.argmax(dim=1).cpu().numpy())
            t_probs_tta.extend(p_tta.cpu().numpy())

    return {
        "acc_tta": accuracy_score(t_trues, t_preds_tta) * 100.0,
        "f1_tta": f1_score(t_trues, t_preds_tta, average="macro") * 100.0,
        "y_true": np.array(t_trues),
        "probs_tta": np.array(t_probs_tta),
    }


def train_phase2_fold(
    dataset_dir: Path,
    checkpoint_dir: Path,
    fold_idx: int,
    device: torch.device,
    epochs: int = 25,
    warmup: int = 4,
    patience: int = 6,
    batch_size: int = 16,
) -> dict:
    """Train and evaluate Phase 2 Cascaded Stage-Gated ResNet-50 RSL regression."""
    train_ds = MushroomCVDataset(dataset_dir, fold_idx, "train", get_transforms("rsl", "train"), "rsl")
    val_ds = MushroomCVDataset(dataset_dir, fold_idx, "val", get_transforms("rsl", "val"), "rsl")
    test_ds = MushroomCVDataset(dataset_dir, fold_idx, "test", get_transforms("rsl", "test"), "rsl")

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    res_ckpt = checkpoint_dir / "phase1" / f"best_resnet50_fold{fold_idx}.pth"
    swin_ckpt = checkpoint_dir / "phase1" / f"best_swin_t_fold{fold_idx}.pth"

    res_cls = build_resnet50_cls(pretrained=False).to(device)
    res_cls.load_state_dict(torch.load(res_ckpt, map_location=device)["state_dict"])
    res_cls.eval()

    swin_cls = build_swin_t_cls(pretrained=False).to(device)
    swin_cls.load_state_dict(torch.load(swin_ckpt, map_location=device)["state_dict"])
    swin_cls.eval()

    def get_stage_probs(x_batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return 0.5 * (torch.softmax(res_cls(x_batch), dim=1) + torch.softmax(swin_cls(x_batch), dim=1))

    model = CascadedResNetRSL(pretrained_phase1_path=res_ckpt).to(device)
    criterion_rsl = nn.SmoothL1Loss(beta=0.5)
    criterion_aux = nn.CrossEntropyLoss()
    best_ckpt = checkpoint_dir / "phase2" / f"best_cascaded_resnet_fold{fold_idx}.pth"
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)

    if warmup > 0:
        for name, param in model.named_parameters():
            param.requires_grad = any(prefix in name for prefix in CASCADED_HEAD_PREFIXES)
        opt_warm = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        for _ in range(warmup):
            model.train()
            for x, treat, target_cls, target_rsl in train_loader:
                x, treat = x.to(device), treat.to(device)
                target_cls, target_rsl = target_cls.to(device), target_rsl.to(device)
                opt_warm.zero_grad()
                pred_rsl, aux_logits = model(x, treat, get_stage_probs(x))
                loss = criterion_rsl(pred_rsl.view(-1), target_rsl.view(-1)) + 0.15 * criterion_aux(aux_logits, target_cls)
                loss.backward()
                opt_warm.step()

    for param in model.parameters():
        param.requires_grad = True
    optimizer = AdamW(_split_opt_groups(model, CASCADED_HEAD_PREFIXES, bb_lr=1e-5, head_lr=5e-4))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup), eta_min=1e-7)

    best_val_mae = float("inf")
    pat_cnt = 0
    for _ in range(epochs - warmup):
        model.train()
        for x, treat, target_cls, target_rsl in train_loader:
            x, treat = x.to(device), treat.to(device)
            target_cls, target_rsl = target_cls.to(device), target_rsl.to(device)
            optimizer.zero_grad()
            pred_rsl, aux_logits = model(x, treat, get_stage_probs(x))
            loss = criterion_rsl(pred_rsl.view(-1), target_rsl.view(-1)) + 0.15 * criterion_aux(aux_logits, target_cls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        v_mae, n_tot = 0.0, 0
        with torch.no_grad():
            for x, treat, _, target_rsl in val_loader:
                x, treat, target_rsl = x.to(device), treat.to(device), target_rsl.to(device)
                pred_rsl, _ = model(x, treat, get_stage_probs(x))
                v_mae += float(torch.abs(pred_rsl.view(-1) - target_rsl.view(-1)).sum().item())
                n_tot += target_rsl.size(0)
        cur_mae = v_mae / max(1, n_tot)
        if cur_mae < best_val_mae:
            best_val_mae = cur_mae
            pat_cnt = 0
            torch.save({"state_dict": model.state_dict()}, best_ckpt)
        else:
            pat_cnt += 1
            if pat_cnt >= patience:
                break

    model.load_state_dict(torch.load(best_ckpt, map_location=device)["state_dict"])
    model.eval()
    y_true, y_pred, y_pred_tta = [], [], []
    with torch.no_grad():
        for x, treat, _, target_rsl in test_loader:
            x, treat = x.to(device), treat.to(device)
            probs = get_stage_probs(x)
            pred, _ = model(x, treat, probs)
            pred_tta = predict_cascaded_rsl_tta(model, x, treat, probs).view(-1)
            y_true.extend(target_rsl.view(-1).cpu().numpy())
            y_pred.extend(pred.view(-1).cpu().numpy())
            y_pred_tta.extend(pred_tta.cpu().numpy())

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mae_tta": float(mean_absolute_error(y_true, y_pred_tta)),
        "r2_tta": float(r2_score(y_true, y_pred_tta)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cascaded V3 Training Runner")
    parser.add_argument("--data-dir", type=Path, default=Path("preprocessed_224"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_cv5"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--phase", choices=["1", "2", "both"], default="both")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase in {"1", "both"}:
        for arch in ("resnet50", "swin_t"):
            res = train_phase1_fold(args.data_dir, args.ckpt_dir, arch, args.fold, device)
            print(f"[Phase 1 | {arch} | Fold {args.fold}] TTA Acc={res['acc_tta']:.2f}% Macro F1={res['f1_tta']:.2f}%")
    if args.phase in {"2", "both"}:
        res = train_phase2_fold(args.data_dir, args.ckpt_dir, args.fold, device)
        print(f"[Phase 2 | Cascaded ResNet | Fold {args.fold}] MAE={res['mae']:.3f}d R2={res['r2']:.4f}")


if __name__ == "__main__":
    main()
