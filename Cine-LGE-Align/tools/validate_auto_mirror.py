#!/usr/bin/env python3
"""Run the standalone production auto-mirror over every LGE mask."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from src.auto_mirror import infer_auto_mirror


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=None)
    return parser.parse_args()


def category(row):
    if row.get("error"):
        return "exception"
    if row.get("accepted"):
        return "accepted"
    return str(row.get("status") or "insufficient_evidence")


def flatten(case, decision):
    row = {
        "case": case,
        "status": decision.get("status"),
        "accepted": bool(decision.get("accepted", False)),
        "mirror": decision.get("mirror"),
        "reason": decision.get("reason"),
        "valid_rv_slices": decision.get("valid_rv_slices"),
        "confidence": decision.get("confidence"),
        "score_normal": decision.get("score_normal"),
        "score_mirrored": decision.get("score_mirrored"),
        "error": decision.get("error"),
    }
    row["category"] = category(row)
    return row


def main():
    args = parse_args()
    mask_root = args.data_root.resolve() / "mask_lge"
    asset_root = args.asset_root or PACKAGE_ROOT / "assets" / "standalone_template"
    cases = sorted(path.name for path in mask_root.iterdir() if path.is_dir())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, full = [], []
    for index, case in enumerate(cases, start=1):
        mask_path = mask_root / case / "00.nii.gz"
        try:
            decision = infer_auto_mirror(mask_path, asset_root)
        except Exception as exc:
            decision = {
                "accepted": False,
                "mirror": False,
                "reason": "exception",
                "error": f"{type(exc).__name__}: {exc}",
            }
        decision["case"] = case
        decision["selected_mirror"] = (
            decision.get("mirror") == "mirrored" if decision.get("accepted") else None
        )
        decision["fallback"] = None
        full.append(decision)
        row = flatten(case, decision)
        rows.append(row)
        print(f"[{index:03d}/{len(cases):03d}] {case}: {row['category']} mirror={row['mirror']} confidence={row['confidence']}")

    jsonl_path = args.output_dir / "auto_mirror_validation.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for decision in full:
            handle.write(json.dumps(decision, ensure_ascii=False, sort_keys=True) + "\n")
    csv_path = args.output_dir / "auto_mirror_validation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(row["category"] for row in rows)
    summary = {
        "total": len(rows),
        "accepted": counts["accepted"],
        "fallback": len(rows) - counts["accepted"],
        "proposed_mirrored": sum(row["mirror"] == "mirrored" for row in rows),
        "proposed_normal": sum(row["mirror"] == "normal" for row in rows),
        "no_candidate": sum(row["mirror"] is None for row in rows),
        "categories": dict(sorted(counts.items())),
    }
    (args.output_dir / "auto_mirror_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    anomalies = [row for row in rows if row["category"] != "accepted"]
    with (args.output_dir / "auto_mirror_anomalies.txt").open("w", encoding="utf-8") as handle:
        for row in anomalies:
            handle.write(f"{row['case']}\t{row['category']}\t{row['reason']}\t{row['error'] or ''}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if counts["exception"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
