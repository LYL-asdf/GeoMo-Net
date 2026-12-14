"""Shared loading and target generation for processed mesh cases."""

import torch
import torch.nn.functional as F


def load_cases(path, require_labels=False):
    cases = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path}: expected a nonempty list of cases.")
    ids = [case["patient_id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case IDs.")
    if require_labels and any("y_scar" not in case for case in cases):
        raise ValueError(
            f"{path}: supervised training requires scar labels on every case."
        )
    return cases


def model_inputs(case, device):
    return (
        case["features_dyn"].to(device=device, dtype=torch.float32),
        case["features_stat"].to(device=device, dtype=torch.float32),
        case["y_aha_node"].to(device=device, dtype=torch.long),
        case["edge_index"].to(device=device, dtype=torch.long),
    )


def scar_burden(scar, aha):
    membership = F.one_hot(aha, num_classes=17).to(scar.dtype)
    counts = membership.sum(dim=-2).clamp_min(1)
    return (membership * scar.unsqueeze(-1)).sum(dim=-2) / counts


def collate_cases(cases):
    edges = cases[0]["edge_index"]
    if any(not torch.equal(case["edge_index"], edges) for case in cases[1:]):
        raise ValueError("Mesh topology differs within the batch. Use --batch-size 1.")
    batch = {
        name: torch.stack([case[name] for case in cases])
        for name in ("features_dyn", "features_stat", "y_aha_node", "y_scar")
    }
    batch["edge_index"] = edges
    return batch
