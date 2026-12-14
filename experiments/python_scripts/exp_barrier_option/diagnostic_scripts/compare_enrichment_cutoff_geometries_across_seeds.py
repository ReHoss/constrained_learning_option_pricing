r"""Compare finished one-dimensional pilot runs of two arms (e.g. the analytic enrichment with the price cutoff
:math:`\chi(s)` and with the space-time cutoff), seed by seed, without training.

For every run directory of ``pilot_down_and_out_put.py`` (restored state ``models/model_eps0.pt``):

- the metrics the pilot recorded at the end of training (``summary_eps0.yaml``, float32 evaluation, reference in
  float64), on its grid of 300 points uniform in :math:`s\in[B+10^{-4}, s_\infty]` times 100 points uniform in
  :math:`t\in[0, T-10^{-4}]`, discrete Euclidean norms: ``rel_l2_global``, ``rel_l2_corner`` and
  ``rel_l2_outside_corner`` (:math:`\|e\|_2/\|V\|_2` on the whole grid, on the :math:`\ell^1` corner window
  :math:`|s-B|+(T-t)\le w` and on its complement) and ``max_abs_error_corner`` (:math:`\max|e|` in the window);
- relative :math:`L^2` errors of the price, of :math:`\partial_s` (Delta) and of :math:`\partial_{ss}` (Gamma) at
  :math:`t = 0`, against the Reiner-Rubinstein closed form, on 2400 points uniform in :math:`(B, s_\infty]`, discrete
  Euclidean norms, the model in its training dtype (float32) and differentiated by automatic differentiation of the
  whole trial solution; the exact Delta by automatic differentiation of the closed form in float64, the exact Gamma
  by its closed form (the definition of ``one_dimensional_greeks_of_restored_runs.py`` of the appendix-d branch).

For each arm and metric the table gives :math:`[\min, \max]` over the seeds and whether the intervals of the two arms
overlap. With ``--penalty-runs`` it also gives, per arm, the ratio of the smallest ``rel_l2_global`` of the penalty
runs to the largest ``rel_l2_global`` of the arm (best P seed / worst E seed).

Outputs (``data/<script stem>/<timestamp>/``): ``comparison.log``, ``summary.yaml`` (every per-run value),
``table.md``. ``--replot <out_dir>`` rebuilds ``table.md`` from ``summary.yaml`` alone. No random number generator.

Usage:
    python experiments/python_scripts/exp_barrier_option/diagnostic_scripts/compare_enrichment_cutoff_geometries_across_seeds.py \
        --arm "chi(s)" <run_dir> ... --arm "l1 ball, hybrid h" <run_dir> ... --penalty-runs <run_dir> ... --num-threads 4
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

from learning_option_pricing.pricing.barrier import (  # noqa: E402
    reiner_rubinstein_down_and_out_put,
    reiner_rubinstein_down_and_out_put_gamma,
)
from learning_option_pricing.utils.run_context import (  # noqa: E402
    find_repo_root,
    get_git_metadata,
    script_data_dir,
)

logger = logging.getLogger("compare_enrichment_cutoff_geometries_across_seeds")

GRID_POINTS_AT_PRESENT_TIME = 2400
RECORDED_METRICS = (
    ("rel_l2_global", "Relative L2, pilot grid 300 x 100"),
    ("rel_l2_corner", "Relative L2, corner window"),
    ("rel_l2_outside_corner", "Relative L2, outside the window"),
    ("max_abs_error_corner", "Max absolute error, corner window"),
)
PRESENT_TIME_METRICS = (
    ("relative_l2_price_error_at_t0", "Price, relative L2 at t = 0"),
    ("relative_l2_delta_error_at_t0", "Delta, relative L2 at t = 0"),
    ("relative_l2_gamma_error_at_t0", "Gamma, relative L2 at t = 0"),
)


def errors_at_present_time(run_dir: Path, grid_points: int) -> dict:
    """Relative L2 errors of the price, Delta and Gamma of the restored state at t = 0."""
    meta = pilot.read_run_metadata(run_dir)
    K, B, r, sigma, T = (meta["contract"][key] for key in ("K", "B", "r", "sigma", "T"))
    model = pilot.load_trained_model(run_dir, 0.0, meta)
    dtype = next(model.parameters()).dtype
    s = torch.linspace(B, meta["domain"]["s_inf"], grid_points + 1, dtype=dtype)[1:]
    leaf = s.clone().requires_grad_(True)
    t = torch.zeros_like(leaf)
    value = model(torch.stack([leaf, t], dim=1)).squeeze(-1)
    (delta,) = torch.autograd.grad(value.sum(), leaf, create_graph=True)
    (gamma,) = torch.autograd.grad(delta.sum(), leaf)
    time_to_maturity = torch.tensor(T, dtype=torch.float64)
    s64 = s.double().clone().requires_grad_(True)
    exact_value = reiner_rubinstein_down_and_out_put(s64, K, B, r, sigma, time_to_maturity)
    (exact_delta,) = torch.autograd.grad(exact_value.sum(), s64)
    exact_gamma = reiner_rubinstein_down_and_out_put_gamma(s.double(), K, B, r, sigma, time_to_maturity)
    result = {"grid_points": grid_points, "model_dtype": str(dtype)}
    for name, trained, exact in (("price", value, exact_value), ("delta", delta, exact_delta), ("gamma", gamma, exact_gamma)):
        error = trained.detach().double() - exact.detach()
        result[f"relative_l2_{name}_error_at_t0"] = float(torch.linalg.vector_norm(error)
                                                          / torch.linalg.vector_norm(exact.detach()))
        result[f"max_abs_{name}_error_at_t0"] = float(error.abs().max())
    return result


def describe_run(run_dir: Path, grid_points: int) -> dict:
    meta = pilot.read_run_metadata(run_dir)
    hyperparameters = meta["hyperparameters"]
    recorded = yaml.safe_load((run_dir / "summary_eps0.yaml").read_text())
    run = {"run_dir": str(run_dir), "seed": hyperparameters.get("seed"),
           "corner_treatment": hyperparameters.get("corner_treatment"),
           "enrichment_cutoff": hyperparameters.get("enrichment_cutoff") or (
               "price" if hyperparameters.get("corner_treatment") == "enrichment" else None),
           "host": meta["environment"].get("host"), "commit": meta["environment"]["git"].get("commit"),
           "training_dtype": hyperparameters.get("dtype"), "best_iteration": recorded.get("best_iter"),
           "best_validation_loss": recorded.get("best_validation_loss")}
    run.update({key: recorded.get(key) for key, _ in RECORDED_METRICS})
    return run


def interval(values: list[float]) -> tuple[float, float]:
    return float(min(values)), float(max(values))


def write_table(summary: dict, path: Path) -> None:
    arms = summary["arms"]
    labels = [arm["label"] for arm in arms]
    seeds = {arm["label"]: sorted(run["seed"] for run in arm["runs"]) for arm in arms}
    lines = [
        "Recorded metrics: pilot evaluation at the end of training (float32, reference float64), 300 x 100 grid, "
        "s uniform in [B + 1e-4, s_inf], t uniform in [0, T - 1e-4], relative L2 = ||e||_2 / ||V||_2 over the grid "
        f"points; corner window |s - B| + (T - t) <= w, w = {summary['corner_window']:g}. "
        f"At t = 0: {summary['grid_points_at_present_time']} points uniform in (B, s_inf], model in float32 differentiated "
        "by automatic differentiation, exact Delta by automatic differentiation of the closed form (float64), exact "
        "Gamma in closed form.", "",
        "| Metric | " + " | ".join(f"{label}, [min ; max] over seeds {seeds[label]}" for label in labels)
        + " | Intervals overlap |",
        "|---|" + "---|" * len(labels) + "---|",
    ]
    for key, name in RECORDED_METRICS + PRESENT_TIME_METRICS:
        intervals = [interval([run[key] for run in arm["runs"]]) for arm in arms]
        overlap = max(low for low, _ in intervals) <= min(high for _, high in intervals)
        lines.append(f"| {name} | " + " | ".join(f"[{low:.3e} ; {high:.3e}]" for low, high in intervals)
                     + f" | {'yes' if overlap else 'no'} |")
    if summary.get("penalty_runs"):
        best_penalty = min(run["rel_l2_global"] for run in summary["penalty_runs"])
        penalty_seeds = sorted(run["seed"] for run in summary["penalty_runs"])
        ratios = [best_penalty / max(run["rel_l2_global"] for run in arm["runs"]) for arm in arms]
        lines.append(f"| P / E: smallest rel_l2_global of P (seeds {penalty_seeds}, {best_penalty:.3e}) / largest of the arm | "
                     + " | ".join(f"{ratio:.1f}" for ratio in ratios) + " | — |")
    lines += ["", "Per run:", "",
              "| Arm | Seed | Best iteration | " + " | ".join(name for _, name in RECORDED_METRICS + PRESENT_TIME_METRICS) + " |",
              "|---|---|---|" + "---|" * len(RECORDED_METRICS + PRESENT_TIME_METRICS)]
    for arm in arms:
        for run in sorted(arm["runs"], key=lambda run: run["seed"]):
            lines.append(f"| {arm['label']} | {run['seed']} | {run['best_iteration']} | "
                         + " | ".join(f"{run[key]:.3e}" for key, _ in RECORDED_METRICS + PRESENT_TIME_METRICS) + " |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", nargs="+", action="append", metavar=("LABEL", "RUN_DIR"),
                        help="An arm: its label, then its run directories. Give the option once per arm.")
    parser.add_argument("--penalty-runs", nargs="+", default=[], help="Run directories of the penalty baseline P.")
    parser.add_argument("--grid-points", type=int, default=GRID_POINTS_AT_PRESENT_TIME)
    parser.add_argument("--num-threads", type=int, default=4, help="torch.set_num_threads.")
    parser.add_argument("--replot", default=None, help="Rebuild table.md of this output directory from summary.yaml.")
    args = parser.parse_args()

    if args.replot is not None:
        out_dir = Path(args.replot)
        write_table(yaml.safe_load((out_dir / "summary.yaml").read_text()), out_dir / "table.md")
        print(f"table rebuilt in {out_dir / 'table.md'}")
        return
    if not args.arm or any(len(arm) < 2 for arm in args.arm):
        sys.exit("ERROR: give at least one --arm LABEL RUN_DIR [RUN_DIR ...].")

    out_dir = script_data_dir(__file__) / datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(out_dir / "comparison.log"), logging.StreamHandler()])
    start = time.time()
    torch.set_num_threads(args.num_threads)
    logger.info(f"command: {' '.join(sys.argv)}")
    logger.info(f"host {socket.gethostname()}, python {platform.python_version()}, torch {torch.__version__}, "
                f"numpy {np.__version__}, CUDA available {torch.cuda.is_available()}, threads {torch.get_num_threads()}")
    logger.info(f"git: {get_git_metadata(find_repo_root())}")
    logger.info("no random number generator is used (deterministic grids, weights overwritten)")

    arms, corner_windows = [], set()
    for label, *run_dirs in args.arm:
        runs = []
        for run_dir in (Path(path) for path in run_dirs):
            corner_windows.add(pilot.read_run_metadata(run_dir)["hyperparameters"]["corner_window"])
            run = describe_run(run_dir, args.grid_points)
            run.update(errors_at_present_time(run_dir, args.grid_points))
            logger.info(f"[{label}] seed {run['seed']}: " + ", ".join(
                f"{key} {run[key]:.4e}" for key, _ in RECORDED_METRICS + PRESENT_TIME_METRICS))
            runs.append(run)
        arms.append({"label": label, "runs": runs})
    penalty_runs = [describe_run(Path(path), args.grid_points) for path in args.penalty_runs]
    for run in penalty_runs:
        corner_windows.add(pilot.read_run_metadata(Path(run["run_dir"]))["hyperparameters"]["corner_window"])
        logger.info(f"[P] seed {run['seed']}: rel_l2_global {run['rel_l2_global']:.4e}")
    if len(corner_windows) != 1:
        raise ValueError(f"the runs have different corner windows: {corner_windows}.")
    summary = {"corner_window": corner_windows.pop(), "grid_points_at_present_time": args.grid_points,
               "arms": arms, "penalty_runs": penalty_runs}
    (out_dir / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    write_table(summary, out_dir / "table.md")
    logger.info(f"written: {out_dir / 'summary.yaml'}, {out_dir / 'table.md'}")
    logger.info(f"wall-clock time {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
