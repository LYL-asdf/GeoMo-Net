#!/usr/bin/env python3
"""Run the standalone NUH mesh_raw -> cine -> LGE -> scar pipeline."""

import argparse
import json
import sys
import time
from pathlib import Path

from path_config import configured_paths
from src.align_cine_to_lge import align_cine_to_lge
from src.build_cine_mesh import build_cine_mesh
from src.scar_mapping import clean_and_map_scar


def parse_args():
    paths = configured_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=paths["data_root"])
    parser.add_argument("--output-root", type=Path, default=paths["output_root"])
    parser.add_argument("--case", default=None, help="exact case name, e.g. IMMC001_20150716")
    parser.add_argument("--stage", choices=("build", "align", "scar", "all"), default="all")
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu")
    parser.add_argument(
        "--mirror-mode",
        choices=("mirrored", "normal", "auto", "true", "false"),
        default="mirrored",
        help="LGE orientation; NUH defaults to mirrored (true/false are compatibility aliases)",
    )
    parser.add_argument(
        "--mirror-fallback", choices=("error", "false", "true"), default="error",
        help="action when standalone auto-mirror confidence is insufficient",
    )
    parser.add_argument("--mirror-asset-root", type=Path, default=None)
    parser.add_argument("--template-index-dir", type=Path, default=None)
    parser.add_argument("--outer-iters", type=int, default=200)
    parser.add_argument("--inner-iters", type=int, default=100)
    parser.add_argument("--scar-residual-floor-mm", type=float, default=2.0)
    parser.add_argument("--scar-residual-wall-fraction", type=float, default=0.5)
    parser.add_argument("--scar-depth-margin", type=float, default=0.25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def find_cases(data_root: Path, exact_case):
    if exact_case:
        case_dir = data_root / "mesh_raw" / exact_case
        if not case_dir.is_dir():
            raise FileNotFoundError(case_dir)
        return [exact_case]
    return sorted(path.name for path in (data_root / "mesh_raw").iterdir() if path.is_dir())


def resolve_intermediate(output_root: Path, data_root: Path, relative: Path):
    output_path = output_root / relative
    return output_path if output_path.is_file() else data_root / relative


def run_case(args, case):
    started = time.time()
    result = {"case": case, "stages": {}, "status": "success"}
    template_dir = args.template_index_dir or args.data_root / "get_tem"
    mirror_asset_root = args.mirror_asset_root or Path(__file__).resolve().parent / "assets" / "standalone_template"
    cine_relative = Path("mesh_cine") / case / "00.vtk"
    aligned_relative = Path("mesh_aligned") / case / "00.vtk"
    transform_relative = Path("mesh_aligned") / case / "00_T.txt"

    if args.stage in ("build", "all"):
        raw_mesh = args.data_root / "mesh_raw" / case / f"{case}_merge_000.vtk"
        cine_path = args.output_root / cine_relative
        build_cine_mesh(raw_mesh, template_dir, cine_path, overwrite=args.overwrite)
        result["stages"]["build"] = {"status": "success", "output": str(cine_path)}

    if args.stage in ("align", "all"):
        cine_path = resolve_intermediate(args.output_root, args.data_root, cine_relative)
        aligned_path = args.output_root / aligned_relative
        transform_path = args.output_root / transform_relative
        align_cine_to_lge(
            cine_path,
            args.data_root / "mask_lge" / case / "00.nii.gz",
            args.data_root / "points_lge" / case / "frame-00.vtk",
            aligned_path,
            transform_path,
            args.output_root / "logs" / "auto_mirror.jsonl",
            case,
            mirror_mode=args.mirror_mode,
            mirror_asset_root=mirror_asset_root,
            mirror_fallback=args.mirror_fallback,
            device=args.device,
            outer_iters=args.outer_iters,
            inner_iters=args.inner_iters,
            overwrite=args.overwrite,
        )
        result["stages"]["align"] = {"status": "success", "output": str(aligned_path)}

    if args.stage in ("scar", "all"):
        scar_path = args.data_root / "points_scar" / f"{case}.vtk"
        if not scar_path.is_file():
            result["stages"]["scar"] = {"status": "skipped", "reason": f"missing {scar_path}"}
        else:
            cine_path = resolve_intermediate(args.output_root, args.data_root, cine_relative)
            aligned_path = resolve_intermediate(args.output_root, args.data_root, aligned_relative)
            qc = clean_and_map_scar(
                cine_path,
                aligned_path,
                scar_path,
                args.output_root / "points_scar_clean_lge" / case / "00.vtk",
                args.output_root / "points_scar_rejected_lge" / case / "00.vtk",
                args.output_root / "points_scar_oncine" / case / "00.vtk",
                args.output_root / "qc" / f"{case}.json",
                residual_floor_mm=args.scar_residual_floor_mm,
                residual_wall_fraction=args.scar_residual_wall_fraction,
                depth_margin=args.scar_depth_margin,
                overwrite=args.overwrite,
            )
            result["stages"]["scar"] = qc
    result["elapsed_seconds"] = round(time.time() - started, 3)
    return result


def main():
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    cases = find_cases(args.data_root, args.case)
    args.output_root.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for case in cases:
        print(f"\n=== {case} ===", flush=True)
        try:
            results.append(run_case(args, case))
        except Exception as exc:
            failure = {
                "case": case,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            failures.append(failure)
            results.append(failure)
            print(f"FAILED {case}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    summary = {
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "stage": args.stage,
        "selected": len(cases),
        "succeeded": len(cases) - len(failures),
        "failed": len(failures),
        "results": results,
    }
    log_path = args.output_root / "logs" / "run_summary.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("selected", "succeeded", "failed")}, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
