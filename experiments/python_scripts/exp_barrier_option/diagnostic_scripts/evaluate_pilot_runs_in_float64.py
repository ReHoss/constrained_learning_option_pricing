r"""Evaluate finished runs of the one-dimensional pilot (``pilot_down_and_out_put.py``) again in float64, without
modifying the pilot and without training.

For every run directory, the saved restored state ``models/model_eps<EPSILON>.pt`` is loaded with the pilot's own
``load_trained_model`` (trial solution rebuilt from ``metadata.yaml``), its weights are converted to the evaluation
dtype, and the pilot's own metrics are computed in that dtype:

- ``evaluate_against_closed_form``: relative :math:`L^2` errors against the Reiner-Rubinstein closed form on the
  pilot's grid (300 points uniform in :math:`s\in[B+10^{-4}, s_\infty]` times 100 points uniform in
  :math:`t\in[0, T-10^{-4}]`), :math:`\|e\|_2/\|V\|_2` with discrete Euclidean norms over the grid points, on the
  whole grid (``rel_l2_global``), on the :math:`\ell^1` corner window :math:`|s-B|+(T-t)\le w` (``rel_l2_corner``)
  and on its complement (``rel_l2_outside_corner``);
- the same ratio on the slice :math:`t = 0` (:math:`\tau = T = 1`) of that grid (``rel_l2_at_tau_1``);
- ``boundary_constraint_violations`` (``learning_option_pricing.pricing.boundary_penalty``):
  :math:`\max|\Phi(s,T)-(K-s)^+|` and :math:`\max|\Phi(B,t)|` on the union of a geometric grid of the distance to
  the corner on :math:`[10^{-6}, \ell]` and a uniform grid of :math:`(0,\ell]`, 2001 points each, the corner
  excluded; also outside the corner window.

The reference is evaluated in float64 in both dtypes. The evaluation is done in float32 too, as a check against the
values the pilot recorded at the end of training (``summary_eps<EPSILON>.yaml``); the float32 values depend on the
machine and the thread count (the runs were evaluated on the CMAP hosts).

No random number generator is used (deterministic grids; the weights of the trial solution are overwritten).

Outputs (``data/evaluate_pilot_runs_in_float64/<timestamp>/``): ``evaluation.log``, ``summary.yaml`` (every number,
per run and dtype), ``table.md`` (float64, one row per run, sorted by the penalty weights). ``--replot <out_dir>``
rebuilds ``table.md`` from ``summary.yaml`` alone.

Usage:
    python3 experiments/python_scripts/exp_barrier_option/diagnostic_scripts/evaluate_pilot_runs_in_float64.py \
        --run-dirs data/pilot_down_and_out_put/<run_dir> ... --num-threads 4
"""
from __future__ import annotations

import argparse
import logging
import platform
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pilot_down_and_out_put as pilot  # noqa: E402

from learning_option_pricing.pricing.boundary_penalty import (
    boundary_constraint_violations,  # noqa: E402
)
from learning_option_pricing.utils.run_context import (  # noqa: E402
    find_repo_root,
    get_git_metadata,
    script_data_dir,
)


logger = logging.getLogger("evaluate_pilot_runs_in_float64")

DTYPES = {"float32": torch.float32, "float64": torch.float64}
TABLE_COLUMNS = (
    ("rel_l2_global", "Relative L2, global (selection criterion)"),
    ("rel_l2_corner", "Relative L2, corner window"),
    ("rel_l2_outside_corner", "Relative L2, outside the window"),
    ("rel_l2_at_tau_1", "Relative L2 at tau = 1"),
    ("terminal_condition_max_abs_violation", "Max lid violation"),
    ("terminal_condition_max_abs_violation_outside_corner", "Max lid violation, s - B > w"),
    ("barrier_condition_max_abs_violation", "Max face violation"),
    ("barrier_condition_max_abs_violation_outside_corner", "Max face violation, tau > w"),
)


def evaluate_run(run_dir: Path, epsilon: float, dtype_name: str) -> dict:
    """The pilot's metrics of one run, its weights converted to ``dtype_name``."""
    meta = pilot.read_run_metadata(run_dir)
    K, B, r, sigma, T = (meta["contract"][key] for key in ("K", "B", "r", "sigma", "T"))
    s_inf = meta["domain"]["s_inf"]
    corner_window = meta["hyperparameters"]["corner_window"]
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(DTYPES[dtype_name])
    try:
        model = pilot.load_trained_model(run_dir, epsilon, meta).to(DTYPES[dtype_name])
        result = pilot.evaluate_against_closed_form(model, K, B, r, sigma, T, s_inf, corner_window)
        boundary = boundary_constraint_violations(model, K, B, T, s_inf, corner_window=corner_window)
    finally:
        torch.set_default_dtype(previous_dtype)
    t_grid = result["t_grid"]
    if float(t_grid[0]) != 0.0:
        raise ValueError(f"the first time of the pilot grid is {float(t_grid[0])}, not 0.")
    error_at_tau_1 = (result["learned"] - result["reference"])[:, 0]
    metrics = {key: float(result[key]) for key in pilot.EVALUATION_METRIC_KEYS}
    metrics["rel_l2_at_tau_1"] = float(torch.linalg.vector_norm(error_at_tau_1)
                                       / torch.linalg.vector_norm(result["reference"][:, 0]))
    metrics.update({key: value for key, value in boundary.items() if key != "boundary_violation_grid"})
    metrics["boundary_violation_grid"] = boundary["boundary_violation_grid"]
    metrics["parameter_dtypes"] = sorted({str(parameter.dtype) for parameter in model.parameters()})
    return metrics


def run_description(run_dir: Path, epsilon: float) -> dict:
    meta = pilot.read_run_metadata(run_dir)
    hyperparameters = meta["hyperparameters"]
    with open(run_dir / f"summary_eps{epsilon:g}.yaml") as handle:
        recorded = yaml.safe_load(handle)
    return {"run_dir": str(run_dir), "seed": meta.get("seed", hyperparameters.get("seed")),
            "corner_treatment": hyperparameters.get("corner_treatment"),
            "penalty_terminal_weight": hyperparameters.get("penalty_terminal_weight"),
            "penalty_barrier_weight": hyperparameters.get("penalty_barrier_weight"),
            "training_dtype": hyperparameters.get("dtype"), "best_state_selection": recorded.get("best_state_selection"),
            "best_iteration": recorded.get("best_iter"),
            "recorded_at_end_of_training": {key: recorded.get(key) for key, _ in TABLE_COLUMNS if key in recorded}}


def write_table(summary: dict, path: Path) -> None:
    lines = ["Pilot runs evaluated in float64 (weights converted; reference in float64). Pilot grid: 300 x 100 "
             "points, s uniform in [B + 1e-4, s_inf], t uniform in [0, T - 1e-4]; relative L2 = discrete Euclidean "
             "norm ratio ||e|| / ||V|| over the grid points; corner window |s - B| + (T - t) <= w, w = "
             f"{summary['corner_window']:g}; 'at tau = 1': the slice t = 0. Violations: lid max |Phi(s,T) - (K-s)^+|, "
             "face max |Phi(B,t)|, geometric grid of the distance to the corner on [1e-6, .] united with a uniform "
             "grid, 2001 points each, corner excluded.", "",
             "| Seed | lambda_T | lambda_B | Best iteration | " + " | ".join(label for _, label in TABLE_COLUMNS) + " |",
             "|---|---|---|---|" + "---|" * len(TABLE_COLUMNS)]
    for run in summary["runs"]:
        values = run["float64"]
        lines.append(f"| {run['seed']} | {run['penalty_terminal_weight']:g} | {run['penalty_barrier_weight']:g} | "
                     f"{run['best_iteration']} | " + " | ".join(f"{values[key]:.4e}" for key, _ in TABLE_COLUMNS) + " |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", help="Run directories of pilot_down_and_out_put.py.")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Epsilon of the saved model (0 for mode P).")
    parser.add_argument("--num-threads", type=int, default=4, help="torch.set_num_threads.")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: data/<script stem>/<timestamp>).")
    parser.add_argument("--replot", default=None, help="Rebuild table.md of this output directory from summary.yaml.")
    args = parser.parse_args()

    if args.replot is not None:
        with open(Path(args.replot) / "summary.yaml") as handle:
            write_table(yaml.safe_load(handle), Path(args.replot) / "table.md")
        print(f"table rebuilt in {Path(args.replot) / 'table.md'}")
        return
    if not args.run_dirs:
        sys.exit("ERROR: --run-dirs is required (unless --replot).")

    out_dir = Path(args.out_dir) if args.out_dir else (
        script_data_dir(__file__) / datetime.now().astimezone().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(out_dir / "evaluation.log"), logging.StreamHandler()])
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    start = time.time()
    torch.set_num_threads(args.num_threads)
    logger.info(f"command: {' '.join(sys.argv)}")
    logger.info(f"host {socket.gethostname()}, python {platform.python_version()}, torch {torch.__version__}, "
                f"numpy {np.__version__}, CUDA available {torch.cuda.is_available()}, device {pilot.DEVICE}, "
                f"threads {torch.get_num_threads()}")
    logger.info(f"git: {get_git_metadata(find_repo_root())}")
    logger.info("no random number generator is used (deterministic grids, weights overwritten)")

    runs, corner_windows = [], set()
    for run_dir in (Path(p) for p in args.run_dirs):
        run = run_description(run_dir, args.epsilon)
        corner_windows.add(pilot.read_run_metadata(run_dir)["hyperparameters"]["corner_window"])
        for dtype_name in ("float32", "float64"):
            run[dtype_name] = evaluate_run(run_dir, args.epsilon, dtype_name)
        recorded = run["recorded_at_end_of_training"].get("rel_l2_global")
        logger.info(f"{run_dir.name}: lambda_T={run['penalty_terminal_weight']}, lambda_B={run['penalty_barrier_weight']}, "
                    f"weights {run['float64']['parameter_dtypes']}; rel_l2_global float64 "
                    f"{run['float64']['rel_l2_global']:.6e}, float32 here {run['float32']['rel_l2_global']:.6e}, "
                    f"recorded at the end of training {recorded}")
        logger.info(f"  float64: {({key: run['float64'][key] for key, _ in TABLE_COLUMNS})}")
        runs.append(run)
    if len(corner_windows) != 1:
        raise ValueError(f"the runs have different corner windows: {corner_windows}.")
    runs.sort(key=lambda run: (run["penalty_terminal_weight"] or 0.0, run["penalty_barrier_weight"] or 0.0, run["seed"]))
    summary = {"epsilon": args.epsilon, "corner_window": corner_windows.pop(), "runs": runs}
    with open(out_dir / "summary.yaml", "w") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    write_table(summary, out_dir / "table.md")
    logger.info(f"written: {out_dir / 'summary.yaml'}, {out_dir / 'table.md'}")
    logger.info(f"wall-clock time {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
