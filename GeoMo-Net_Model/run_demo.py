"""Run the full Geomo-net workflow on independently generated mesh cases."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import torch

from examples.generate_synthetic_case import generate_case
from geomo_net.paths import configured_path, output_name
from preprocess import process_case


def prepare_cases(run_dir, split, count, first_seed):
    root = run_dir / output_name("demo_raw") / split
    cases = []
    for number in range(count):
        case_id = f"synthetic_{split}_{number + 1:02d}"
        generate_case(root, case_id, first_seed + number, labeled=True)
        cases.append(process_case(root / case_id))
    dataset = run_dir / output_name("demo_dataset", split=split)
    torch.save(cases, dataset)
    return dataset


def run_script(name, *arguments):
    script = Path(__file__).resolve().with_name(name)
    subprocess.run([sys.executable, str(script), *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=configured_path("demo_output")
    )
    parser.add_argument(
        "--epochs", type=int, help="Override the training default of 200 epochs"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=output_name("demo_run_prefix"), dir=args.output_dir))
    print(f"Demo outputs: {run_dir}", flush=True)

    # Twelve pool cases leave eleven training cases in every fold.
    train = prepare_cases(run_dir, "train", count=6, first_seed=1)
    val = prepare_cases(run_dir, "val", count=6, first_seed=11)
    test = prepare_cases(run_dir, "test", count=2, first_seed=21)
    models = run_dir / output_name("demo_models")

    training_options = []
    if args.epochs is not None:
        training_options = ["--epochs", args.epochs]
    run_script(
        "train.py",
        "--train",
        train,
        "--val",
        val,
        "--output-dir",
        models,
        "--device",
        args.device,
        *training_options,
    )
    run_script(
        "test.py",
        "--input",
        test,
        "--model-dir",
        models,
        "--output-dir",
        run_dir / output_name("demo_test_results"),
        "--device",
        args.device,
    )


if __name__ == "__main__":
    main()
