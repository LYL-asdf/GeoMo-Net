"""Train Geomo-net on labeled, preprocessed mesh cases."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from geomo_net.architecture import MeshDualSupervisionModel
from geomo_net.data import collate_cases, load_cases, model_inputs, scar_burden
from geomo_net.paths import configured_path, output_name


def focal_dice_loss(logits, target, alpha):
    probability = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    correct_probability = probability * target + (1 - probability) * (1 - target)
    class_weight = alpha * target + (1 - alpha) * (1 - target)
    focal = (class_weight * (1 - correct_probability).square() * bce).sum()
    focal = focal / target.sum().clamp_min(1)

    intersection = (probability * target).sum(dim=1)
    total = probability.sum(dim=1) + target.sum(dim=1)
    soft_dice = (2 * intersection + 1e-6) / (total + 1e-6)
    return focal + 1.8 * (1 - soft_dice.mean())


def run_epoch(model, loader, args, alpha, optimizer=None):
    training = optimizer is not None
    model.train(training)
    epoch_loss = epoch_dice = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            features, anatomy, aha, edges = model_inputs(batch, args.device)
            scar = batch["y_scar"].to(device=args.device, dtype=torch.float32)
            logits, burden, _ = model(features, anatomy, aha, edges)
            loss = focal_dice_loss(logits, scar, alpha)
            loss = loss + args.aha_weight * F.mse_loss(burden, scar_burden(scar, aha))
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                mask = logits > 0
                overlap = (mask * scar).sum()
                dice = (2 * overlap + 1e-6) / (mask.sum() + scar.sum() + 1e-6)
                epoch_dice += dice.item()
            epoch_loss += loss.item()
    return epoch_loss / len(loader), epoch_dice / len(loader)


def train_model(train_cases, val_cases, output, args):
    train_loader = DataLoader(
        train_cases, batch_size=args.batch_size, shuffle=True, collate_fn=collate_cases
    )
    val_loader = DataLoader(
        val_cases, batch_size=args.batch_size, shuffle=False, collate_fn=collate_cases
    )
    model = MeshDualSupervisionModel().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    labels = torch.cat([case["y_scar"] for case in train_cases])
    alpha = 1.0 - (labels == 1).float().mean().item()

    output.mkdir(parents=True, exist_ok=True)
    best_loss, best_dice = float("inf"), -1.0
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        train_loss, _ = run_epoch(model, train_loader, args, alpha, optimizer)
        val_loss, val_dice = run_epoch(model, val_loader, args, alpha)
        if val_loss < best_loss or val_dice > best_dice:
            stale_epochs = 0
        else:
            stale_epochs += 1
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), output / output_name("best_loss"))
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), output / output_name("best_dice"))
        print(
            f"Epoch {epoch:03d} | train loss {train_loss:.6f} | "
            f"validation loss {val_loss:.6f} | validation Dice {val_dice:.6f}",
            flush=True,
        )
        if stale_epochs >= args.patience:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        default=configured_path("train_input"),
        type=Path,
        help="Training cases .pth",
    )
    parser.add_argument(
        "--val",
        default=configured_path("val_input"),
        type=Path,
        help="Validation cases .pth",
    )
    parser.add_argument(
        "--folds", type=int, default=12, help="Number of folds over the combined cases"
    )
    parser.add_argument(
        "--output-dir", default=configured_path("train_output"), type=Path
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--aha-weight", type=float, default=4.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error("Epochs, batch size and patience must be positive.")
    torch.manual_seed(args.seed)

    train_cases = load_cases(args.train, require_labels=True)
    val_cases = load_cases(args.val, require_labels=True)
    train_ids = {case["patient_id"] for case in train_cases}
    val_ids = {case["patient_id"] for case in val_cases}
    if train_ids & val_ids:
        parser.error("Training and validation case IDs overlap.")

    cases = train_cases + val_cases
    if not 2 <= args.folds <= len(cases):
        parser.error("--folds must be between 2 and the number of combined cases.")
    splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (train_indices, val_indices) in enumerate(splitter.split(cases), 1):
        print(f"Fold {fold}/{args.folds}", flush=True)
        train_model(
            [cases[index] for index in train_indices],
            [cases[index] for index in val_indices],
            args.output_dir / output_name("fold_directory", fold=fold),
            args,
        )


if __name__ == "__main__":
    main()
