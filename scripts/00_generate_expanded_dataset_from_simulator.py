from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIZES = [20, 40]
DEFAULT_SEEDS = list(range(1001, 1026))
DEFAULT_MARGINS = [0.0, 0.05, 0.10, 0.20]
DEFAULT_VACANCIES = [0.15, 0.22]


def parse_csv_numbers(text: str, cast):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def default_runner() -> Path:
    candidates = [
        Path("simulator_source") / "build" / "Release" / "sgnn_runner.exe",
        Path("simulator_source") / "build" / "sgnn_runner.exe",
        Path("simulator_source") / "build" / "sgnn_runner",
    ]
    for candidate in candidates:
        if (REPO_ROOT / candidate).exists():
            return candidate
    return candidates[0]


def build_commands(runner: Path, workers: int, sizes, seeds, margins, vacancies):
    seed_text = ",".join(str(seed) for seed in seeds)
    rows = []
    for size_l in sizes:
        for margin in margins:
            for vacancy in vacancies:
                command = [
                    str(runner),
                    "run_structural_core_revised_strict",
                    "--workers",
                    str(workers),
                    "--min-size",
                    str(size_l),
                    "--max-size",
                    str(size_l),
                    "--step-size",
                    "20",
                    "--seeds",
                    seed_text,
                    "--affordability-margin",
                    str(margin),
                    "--vacancy-fraction",
                    str(vacancy),
                    "--no-frames",
                ]
                rows.append(
                    {
                        "size_L": size_l,
                        "affordability_margin": margin,
                        "vacancy_fraction": vacancy,
                        "seed_count": len(seeds),
                        "expected_unique_invocations": len(seeds),
                        "expected_condition_rows": len(seeds) * 4,
                        "command": " ".join(command),
                        "argv": command,
                    }
                )
    return rows


def write_manifest(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "size_L",
        "affordability_margin",
        "vacancy_fraction",
        "seed_count",
        "expected_unique_invocations",
        "expected_condition_rows",
        "command",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create or execute the expanded simulator design used by the structural-support paper."
    )
    parser.add_argument("--runner", type=Path, default=default_runner(), help="Path to built sgnn_runner executable.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sizes", default="20,40")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--margins", default="0.0,0.05,0.10,0.20")
    parser.add_argument("--vacancies", default="0.15,0.22")
    parser.add_argument("--execute", action="store_true", help="Actually run simulator commands. Default writes manifest only.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "results" / "tables" / "expanded_simulator_command_manifest.csv",
    )
    args = parser.parse_args()

    sizes = parse_csv_numbers(args.sizes, int)
    seeds = parse_csv_numbers(args.seeds, int)
    margins = parse_csv_numbers(args.margins, float)
    vacancies = parse_csv_numbers(args.vacancies, float)
    rows = build_commands(args.runner, args.workers, sizes, seeds, margins, vacancies)
    write_manifest(rows, args.manifest)

    expected_invocations = sum(int(row["expected_unique_invocations"]) for row in rows)
    expected_condition_rows = sum(int(row["expected_condition_rows"]) for row in rows)
    print(f"Wrote simulator command manifest: {args.manifest}")
    print(f"Expected unique invocations: {expected_invocations}")
    print(f"Expected condition-specific rows: {expected_condition_rows}")

    if not args.execute:
        print("Dry run only. Add --execute to run simulator commands.")
        return 0

    runner_path = args.runner if args.runner.is_absolute() else REPO_ROOT / args.runner
    if not runner_path.exists():
        print(f"Runner not found: {args.runner}", file=sys.stderr)
        return 2

    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['command']}")
        argv = [str(runner_path)] + row["argv"][1:]
        subprocess.run(argv, cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
