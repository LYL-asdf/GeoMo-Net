"""Predict per-vertex scars and optionally evaluate labeled cases."""

import argparse
import json
from statistics import mean, stdev
from pathlib import Path

import torch

from geomo_net.architecture import MeshDualSupervisionModel
from geomo_net.data import load_cases, model_inputs, scar_burden
from geomo_net.metrics import evaluation_metrics
from geomo_net.paths import configured_path, output_name


def load_model(path, device):
    model = MeshDualSupervisionModel().to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Earlier checkpoints stored the training mesh as a persistent buffer.
    state.pop("edge_index", None)
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def predict(cases, models, device, threshold):
    predictions, per_case, labeled = [], [], []
    for case in cases:
        features, anatomy, aha, edges = model_inputs(case, device)
        outputs = [
            model(features.unsqueeze(0), anatomy.unsqueeze(0), aha.unsqueeze(0), edges)
            for model in models
        ]
        logits = torch.stack([output[0][0] for output in outputs]).mean(dim=0)
        burden = torch.stack([output[1][0] for output in outputs]).mean(dim=0).cpu()
        probability = logits.sigmoid().cpu()
        mask = probability > threshold

        predictions.append(
            {
                "patient_id": case["patient_id"],
                "scar_probability": probability,
                "scar_mask": mask,
                "aha_scar_burden": burden,
            }
        )
        if "y_scar" in case:
            target = case["y_scar"].float()
            target_burden = scar_burden(target, aha.cpu())
            labeled.append((mask, target, burden, target_burden))
            scores = evaluation_metrics(mask, target, burden, target_burden)
            per_case.append({"patient_id": case["patient_id"], **scores})

    metrics = None
    if labeled:
        metrics = {
            "global": evaluation_metrics(
                *(torch.cat(tensors) for tensors in zip(*labeled))
            ),
            "per_case": per_case,
        }
        metrics["global"]["mean_case_dice"] = sum(
            entry["dice"] for entry in per_case
        ) / len(per_case)
    return predictions, metrics


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def evaluate(cases, checkpoints, args, output_dir):
    models = [load_model(path, args.device) for path in checkpoints]
    predictions, metrics = predict(cases, models, args.device, args.threshold)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(predictions, output_dir / output_name("predictions"))
    if metrics is not None:
        write_json(output_dir / output_name("metrics"), metrics)
    print(f"Saved {len(predictions)} prediction(s) to {output_dir}", flush=True)
    return metrics


def summarize_folds(fold_metrics):
    global_scores = [metrics["global"] for metrics in fold_metrics.values()]
    patient_rows = [metrics["per_case"] for metrics in fold_metrics.values()]
    metric_names = [key for key in patient_rows[0][0] if key != "patient_id"]
    patients = [
        {
            "patient_id": rows[0]["patient_id"],
            **{name: mean(row[name] for row in rows) for name in metric_names},
        }
        for rows in zip(*patient_rows)
    ]

    def summarize(rows, keys):
        return {
            name: {
                "mean": mean(row[name] for row in rows),
                "sample_std": (
                    stdev(row[name] for row in rows) if len(rows) > 1 else 0.0
                ),
            }
            for name in keys
        }

    return {
        "num_folds": len(fold_metrics),
        "num_labeled_patients": len(patients),
        "global_per_fold": {
            fold: metrics["global"] for fold, metrics in fold_metrics.items()
        },
        "global_across_folds": summarize(global_scores, global_scores[0]),
        "patient_means_across_folds": patients,
        "patient_summary": summarize(patients, metric_names),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=configured_path("test_input"),
        type=Path,
        help="Independent test or inference cases .pth",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--model-dir",
        type=Path,
        default=configured_path("test_models"),
        help="Root containing the fold directories",
    )
    source.add_argument(
        "--checkpoint",
        nargs="+",
        type=Path,
        help="Explicit checkpoints for a single run",
    )
    parser.add_argument("--folds", type=int, default=12, help="Number of trained folds")
    parser.add_argument(
        "--output-dir", default=configured_path("test_output"), type=Path
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    if args.folds < 2:
        parser.error("--folds must be at least 2.")

    cases = load_cases(args.input)
    if args.checkpoint:
        evaluate(cases, args.checkpoint, args, args.output_dir)
        return

    fold_checkpoints = {}
    for fold in range(1, args.folds + 1):
        name = output_name("fold_directory", fold=fold)
        folder = args.model_dir / name
        best_dice = folder / output_name("best_dice")
        best_loss = folder / output_name("best_loss")
        if not best_dice.is_file():
            parser.error(f"Missing checkpoint: {best_dice}")
        fold_checkpoints[name] = [best_dice]
        if best_loss.is_file():
            fold_checkpoints[name].append(best_loss)

    fold_metrics = {}
    for name, checkpoints in fold_checkpoints.items():
        metrics = evaluate(cases, checkpoints, args, args.output_dir / name)
        if metrics is not None:
            fold_metrics[name] = metrics
    if fold_metrics:
        write_json(
            args.output_dir / output_name("fold_summary"), summarize_folds(fold_metrics)
        )


if __name__ == "__main__":
    main()
