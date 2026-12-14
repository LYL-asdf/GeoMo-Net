"""Scar segmentation and AHA scar-burden metrics."""

import torch


def segmentation_metrics(prediction, target):
    prediction, target = prediction.bool(), target.bool()
    tp = (prediction & target).sum().item()
    tn = (~prediction & ~target).sum().item()
    fp = (prediction & ~target).sum().item()
    fn = (~prediction & target).sum().item()
    foreground = 2 * tp + fp + fn
    background = 2 * tn + fp + fn
    smooth = 1e-8
    weight_scar = 1 / ((tp + fn) ** 2 + smooth)
    weight_healthy = 1 / ((tn + fp) ** 2 + smooth)
    generalized_dice = (
        2
        * (weight_scar * tp + weight_healthy * tn)
        / (weight_scar * foreground + weight_healthy * background + smooth)
    )
    return {
        "dice": 2 * tp / foreground if foreground else 1.0,
        "generalized_dice": generalized_dice,
        "iou": tp / (tp + fp + fn) if foreground else 1.0,
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "precision": tp / max(tp + fp, 1),
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
    }


def evaluation_metrics(prediction, target, burden, target_burden):
    scores = segmentation_metrics(prediction, target)
    error = burden - target_burden
    scores["aha_mae"] = error.abs().mean().item()
    scores["aha_mse"] = torch.square(error).mean().item()
    return scores
