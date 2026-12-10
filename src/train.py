"""Training and 5-fold cross-validation CLI runner for Cascaded V3 pipeline."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .dataset import MushroomCVDataset, get_transforms, load_cv_splits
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


def _compute_rsl_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    valid_mask = y_true > 0.1
    mape = (
        float(np.mean(np.abs((y_true[valid_mask] - y_pred[valid_mask]) / y_true[valid_mask])) * 100.0)
        if np.any(valid_mask)
        else 0.0
    )
    return {
        f"mae{prefix}": mae,
        f"mse{prefix}": mse,
        f"rmse{prefix}": rmse,
        f"r2{prefix}": r2,
        f"mape{prefix}": mape,
    }


def _make_loader(dataset, batch_size: int, shuffle: bool) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=torch.cuda.is_available()
    )


def train_phase1_fold(
    dataset_dir: Path,
    checkpoint_dir: Path,
    arch: str,
    fold_idx: int,
    device: torch.device,
    splits: dict | None = None,
    epochs: int = 25,
    batch_size: int = 16,
) -> dict:
    """Train and evaluate a Phase 1 classification backbone on one CV fold."""
    train_ds = MushroomCVDataset(dataset_dir, fold_idx, "train", get_transforms("classification", "train"), "classification", splits)
    val_ds = MushroomCVDataset(dataset_dir, fold_idx, "val", get_transforms("classification", "val"), "classification", splits)
    test_ds = MushroomCVDataset(dataset_dir, fold_idx, "test", get_transforms("classification", "test"), "classification", splits)

    train_loader = _make_loader(train_ds, batch_size, shuffle=True)
    val_loader = _make_loader(val_ds, batch_size, shuffle=False)
    test_loader = _make_loader(test_ds, batch_size, shuffle=False)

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
    t_trues, t_preds, t_preds_tta, t_probs_tta = [], [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x_dev = x.to(device)
            p_raw = torch.softmax(model(x_dev), dim=1)
            p_tta = predict_cls_tta(model, x_dev)
            t_trues.extend(y.numpy())
            t_preds.extend(p_raw.argmax(dim=1).cpu().numpy())
            t_preds_tta.extend(p_tta.argmax(dim=1).cpu().numpy())
            t_probs_tta.extend(p_tta.cpu().numpy())

    return {
        "acc": accuracy_score(t_trues, t_preds) * 100.0,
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
    splits: dict | None = None,
    epochs: int = 25,
    warmup: int = 4,
    patience: int = 6,
    batch_size: int = 16,
) -> dict:
    """Train and evaluate Phase 2 Cascaded Stage-Gated ResNet-50 RSL regression."""
    train_ds = MushroomCVDataset(dataset_dir, fold_idx, "train", get_transforms("rsl", "train"), "rsl", splits)
    val_ds = MushroomCVDataset(dataset_dir, fold_idx, "val", get_transforms("rsl", "val"), "rsl", splits)
    test_ds = MushroomCVDataset(dataset_dir, fold_idx, "test", get_transforms("rsl", "test"), "rsl", splits)

    train_loader = _make_loader(train_ds, batch_size, shuffle=True)
    val_loader = _make_loader(val_ds, batch_size, shuffle=False)
    test_loader = _make_loader(test_ds, batch_size, shuffle=False)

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

    y_true_arr = np.array(y_true)
    metrics = _compute_rsl_metrics(y_true_arr, np.array(y_pred))
    metrics.update(_compute_rsl_metrics(y_true_arr, np.array(y_pred_tta), prefix="_tta"))
    return metrics


def _parse_folds(fold_arg: str) -> list[int]:
    if fold_arg.lower() == "all":
        return [0, 1, 2, 3, 4]
    fold_id = int(fold_arg)
    if fold_id not in range(5):
        raise ValueError(f"Fold must be 0..4 or 'all', got {fold_arg}")
    return [fold_id]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cascaded V3 Training Runner")
    parser.add_argument("--data-dir", type=Path, default=Path("preprocessed_224"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_cv5"))
    parser.add_argument("--splits", type=Path, default=Path("splits_cv5.json"))
    parser.add_argument("--fold", type=str, default="all", help="Fold index 0..4 or 'all'")
    parser.add_argument("--phase", choices=["1", "2", "both"], default="both")
    args = parser.parse_args()

    folds = _parse_folds(args.fold)
    splits = load_cv_splits(args.splits if args.splits.exists() else None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.phase in {"1", "both"}:
        cls_fold_results = {"resnet50": {}, "swin_t": {}, "ensemble": []}
        for fold_idx in folds:
            for arch in ("resnet50", "swin_t"):
                res = train_phase1_fold(args.data_dir, args.ckpt_dir, arch, fold_idx, device, splits=splits)
                cls_fold_results[arch][fold_idx] = res
                print(f"[Phase 1 | {arch} | Fold {fold_idx}] TTA Acc={res['acc_tta']:.2f}% Macro F1={res['f1_tta']:.2f}%")

            p_ens = 0.5 * (
                cls_fold_results["resnet50"][fold_idx]["probs_tta"]
                + cls_fold_results["swin_t"][fold_idx]["probs_tta"]
            )
            y_t = cls_fold_results["resnet50"][fold_idx]["y_true"]
            y_p = p_ens.argmax(axis=1)
            ens_acc = accuracy_score(y_t, y_p) * 100.0
            ens_f1 = f1_score(y_t, y_p, average="macro") * 100.0
            cls_fold_results["ensemble"].append((ens_acc, ens_f1))
            print(f"[Phase 1 | Ensemble+TTA | Fold {fold_idx}] Acc={ens_acc:.2f}% Macro F1={ens_f1:.2f}%")

        if len(folds) > 1:
            accs = [x[0] for x in cls_fold_results["ensemble"]]
            f1s = [x[1] for x in cls_fold_results["ensemble"]]
            print(f"[Phase 1 | Ensemble+TTA Mean±Std] Acc={np.mean(accs):.2f}±{np.std(accs):.2f}% | Macro F1={np.mean(f1s):.2f}±{np.std(f1s):.2f}%")

    if args.phase in {"2", "both"}:
        rsl_fold_results = []
        for fold_idx in folds:
            res = train_phase2_fold(args.data_dir, args.ckpt_dir, fold_idx, device, splits=splits)
            rsl_fold_results.append(res)
            print(
                f"[Phase 2 | Cascaded ResNet | Fold {fold_idx}] "
                f"MAE={res['mae']:.3f}d (+TTA {res['mae_tta']:.3f}d) | R2={res['r2']:.4f} | MAPE={res['mape']:.2f}%"
            )

        if len(folds) > 1:
            maes = [r["mae"] for r in rsl_fold_results]
            r2s = [r["r2"] for r in rsl_fold_results]
            mapes = [r["mape"] for r in rsl_fold_results]
            print(
                f"[Phase 2 | Cascaded ResNet Mean±Std] "
                f"MAE={np.mean(maes):.3f}±{np.std(maes):.3f}d | "
                f"R2={np.mean(r2s):.3f}±{np.std(r2s):.3f} | "
                f"MAPE={np.mean(mapes):.2f}±{np.std(mapes):.2f}%"
            )


if __name__ == "__main__":
    main()
