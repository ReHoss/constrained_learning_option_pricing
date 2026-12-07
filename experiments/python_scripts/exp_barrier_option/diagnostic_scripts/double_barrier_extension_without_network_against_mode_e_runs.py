r"""Test case 2 (double knock-out put): errors of the mode-E trial solution WITHOUT its network term,
compared with the trained mode-E runs; and the location of the maximal price error outside both corner
windows in each trained run.

1. The trial solution of mode E with :math:`\Psi_\theta \equiv 0`,

   .. math:: \Phi_0 = E_d + E_u + h,

   is evaluated against the reference ``dko_put`` with the evaluation functions of
   ``double_knock_out_put.py`` (same price grids, same Greek strips, same corner windows), in float32
   (the training dtype of the runs) and in float64. It is built as the ``ETCNN`` of mode E with
   :math:`g_1 = 0` instead of the composite distance :math:`d`, so that :math:`\Phi_0 = g_2`. For each
   requested level :math:`\tau` the script reports, for :math:`\Phi_0` and for every trained run (from its
   ``summary.yaml``):

   - :math:`\max|e|` of the price in the lower and in the upper :math:`\ell^1` corner window,
     :math:`(s-B_d)+\tau\le w` and :math:`(B_u-s)+\tau\le w`;
   - :math:`\max|\Delta_\Phi-\Delta_V|` and :math:`\max|\Gamma_\Phi-\Gamma_V|` on the strips
     :math:`[B_d, B_d+0.05]` and :math:`[B_u-0.05, B_u]`;

   and, from the saved arrays of every run (``evaluation.npz``, ``greeks.npz``, same grids), the maximum
   over the same region of :math:`|\Phi_\theta-\Phi_0|`, :math:`|\partial_s\Phi_\theta-\partial_s\Phi_0|` and
   :math:`|\partial_{ss}\Phi_\theta-\partial_{ss}\Phi_0|`, i.e. of the network term :math:`d\Psi_\theta` and of
   its first two price derivatives. With ``--evaluation-dtype float32`` (default) the run artefacts are those
   written at the end of training (float32) and :math:`\Phi_0` is the float32 one; with ``float64`` they are the
   re-evaluations ``<run_dir>/evaluation_float64/`` of ``double_knock_out_put.py --reevaluate`` (weights converted
   to float64) and :math:`\Phi_0` is the float64 one. Both dtypes of :math:`\Phi_0` are reported in every case.

2. For every trained run, the grid point :math:`(s,\tau)` where :math:`|e|` reaches its maximum over all
   levels outside both corner windows (from ``evaluation.npz``).

No random number generator is used: the grids are deterministic and :math:`\Phi_0` has no trainable term
(the unused ResNet backbone of the ETCNN is still drawn, from ``torch.manual_seed(0)``, and multiplied
by :math:`g_1 = 0`).

Outputs (``data/double_barrier_extension_without_network_against_mode_e_runs/<timestamp>/``):
``diagnostic.log``, ``extension_without_network.npz`` (price and Greek arrays of :math:`\Phi_0` per dtype),
``summary.yaml`` (every number of the tables), ``table.md``. ``--replot <out_dir>`` rebuilds
``table.md`` from ``summary.yaml`` alone.

Usage:
    python3 experiments/python_scripts/exp_barrier_option/diagnostic_scripts/double_barrier_extension_without_network_against_mode_e_runs.py \
        --run-dirs data/double_knock_out_put/20261207_000420_modeE_* --num-threads 4 [--evaluation-dtype float64]
"""
from __future__ import annotations

import argparse
import logging
import math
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

import double_knock_out_put as experiment  # noqa: E402

from learning_option_pricing.models.etcnn import ETCNN, InputNormalization  # noqa: E402
from learning_option_pricing.models.resnet import ResNet  # noqa: E402
from learning_option_pricing.pricing.double_barrier import (  # noqa: E402
    DoubleBarrierContract,
    DoubleBarrierCornerEnrichedExtension,
)
from learning_option_pricing.utils.run_context import (  # noqa: E402
    find_repo_root,
    get_git_metadata,
    script_data_dir,
)


logger = logging.getLogger("double_barrier_extension_without_network_against_mode_e_runs")

DEFAULT_LEVELS = (1e-6, 1e-5, 1e-4)
#: (quantity key in the summaries, region key, label of the table).
COMPARED_QUANTITIES = (
    ("price", "lower_corner_window", "Price, lower corner window"),
    ("price", "upper_corner_window", "Price, upper corner window"),
    ("greeks", "lower_strip_delta", "Delta, lower strip"),
    ("greeks", "upper_strip_delta", "Delta, upper strip"),
    ("greeks", "lower_strip_gamma", "Gamma, lower strip"),
    ("greeks", "upper_strip_gamma", "Gamma, upper strip"),
)


def extension_without_network(contract: DoubleBarrierContract, delta0: float, delta1: float) -> ETCNN:
    r"""The ETCNN of mode E with :math:`g_1 = 0`, so that :math:`\Phi_0 = g_2 = E_d + E_u + h` exactly."""
    torch.manual_seed(0)
    extension = DoubleBarrierCornerEnrichedExtension(contract, delta0, delta1)

    def zero(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(s)
    return ETCNN(resnet=ResNet(), g1=zero, g2=extension, normalizer=InputNormalization(contract.strike))


def common_run_configuration(run_dirs: list[Path]) -> dict:
    """Contract, radii, corner window and dtype shared by every run; raises if they differ."""
    configurations = []
    for run_dir in run_dirs:
        with open(run_dir / "metadata.yaml") as handle:
            metadata = yaml.safe_load(handle)
        hyperparameters = metadata["hyperparameters"]
        if metadata["mode"] != "E":
            raise ValueError(f"{run_dir} is not a mode-E run (mode {metadata['mode']}).")
        configurations.append({
            "contract": {field: float(metadata["contract"][key]) for field, key in
                         (("strike", "K"), ("lower_barrier", "lower_barrier"), ("upper_barrier", "upper_barrier"),
                          ("rate", "r"), ("volatility", "sigma"), ("maturity", "T"))},
            "delta0": float(hyperparameters["delta0"]), "delta1": float(hyperparameters["delta1_resolved"]),
            "corner_window": float(hyperparameters["corner_window"]), "dtype": hyperparameters["dtype"],
            "num_threads": hyperparameters["num_threads"]})
    for run_dir, configuration in zip(run_dirs[1:], configurations[1:]):
        if configuration != configurations[0]:
            raise ValueError(f"{run_dir} differs from {run_dirs[0]}: {configuration} != {configurations[0]}.")
    return configurations[0]


def level_index(level: float) -> int:
    levels = experiment.EVALUATION_TIME_TO_MATURITY_LEVELS
    matches = [index for index, tau in enumerate(levels) if math.isclose(tau, level, rel_tol=1e-9)]
    if not matches:
        raise ValueError(f"level {level:g} is not one of the evaluation levels {levels}.")
    return matches[0]


def corner_window_masks(arrays: dict, contract: DoubleBarrierContract, corner_window: float) -> dict:
    s = arrays["s_grid"]
    tau = arrays["time_to_maturity_effective"][:, None]
    lower = (s - contract.lower_barrier) + tau <= corner_window
    upper = (contract.upper_barrier - s) + tau <= corner_window
    return {"lower_corner_window": lower, "upper_corner_window": upper, "outside_corner_windows": ~(lower | upper)}


def network_term_maximum(quantity: str, region: str, level: int, run_evaluation: dict, run_greeks: dict,
                         base_evaluation: dict, base_greeks: dict, masks: dict) -> float:
    r"""max over the region of :math:`|\Phi_\theta-\Phi_0|` (price) or of the difference of the Greek, at one level."""
    if quantity == "price":
        if not np.array_equal(run_evaluation["s_grid"][level], base_evaluation["s_grid"][level]):
            raise ValueError("the price grid of the run differs from the grid of Phi_0.")
        row = masks[region][level]
        return float(np.abs(run_evaluation["learned"][level, row] - base_evaluation["learned"][level, row]).max())
    strip, greek = region.rsplit("_strip_", 1)
    if not np.array_equal(run_greeks[f"{strip}_strip_s"][level], base_greeks[f"{strip}_strip_s"][level]):
        raise ValueError("the strip grid of the run differs from the grid of Phi_0.")
    key = f"{strip}_strip_model_{greek}"
    return float(np.abs(run_greeks[key][level] - base_greeks[key][level]).max())


def interval(values: list[float]) -> list[float]:
    return [float(min(values)), float(max(values))]


def write_table(summary: dict, path: Path) -> None:
    lines = ["Maximal absolute errors against dko_put. Phi_0 = E_d + E_u + h (Psi = 0); mode E: trained runs, "
             f"[min, max] over seeds {summary['seeds']}; last column: max of |Phi_theta - Phi_0| (price) or of the "
             "difference of the Greek, i.e. the network term d Psi_theta and its price derivatives. Evaluation dtype "
             f"of the runs and of Phi_0 in the last two columns: {summary.get('evaluation_dtype', 'float32')}.", "",
             "| tau | Quantity | Phi_0, float32 | Phi_0, float64 | Mode E, [min, max] | Network term, [min, max] |",
             "|---|---|---|---|---|---|"]
    for row in summary["comparison"]:
        lines.append(f"| {row['time_to_maturity']:.0e} | {row['label']} | {row['extension_float32']:.3e} | "
                     f"{row['extension_float64']:.3e} | [{row['mode_e'][0]:.3e}, {row['mode_e'][1]:.3e}] | "
                     f"[{row['network_term'][0]:.3e}, {row['network_term'][1]:.3e}] |")
    lines += ["", "Grid point of the maximal absolute price error outside both corner windows, over the 13 levels.", "",
              "| Seed | s | tau | Phi_theta - V | V |", "|---|---|---|---|---|"]
    for row in summary["outside_windows_maximum"]:
        lines.append(f"| {row['seed']} | {row['s']:.6f} | {row['time_to_maturity']:.3g} | {row['error']:.3e} | "
                     f"{row['reference']:.6f} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", help="Run directories of double_knock_out_put.py, mode E.")
    parser.add_argument("--levels", nargs="+", type=float, default=list(DEFAULT_LEVELS),
                        help="Time-to-maturity levels of the comparison (evaluation levels of the runs).")
    parser.add_argument("--num-threads", type=int, default=4, help="torch.set_num_threads.")
    parser.add_argument("--evaluation-dtype", choices=("float32", "float64"), default="float32",
                        help="float32: the run artefacts of the end of training; float64: <run_dir>/evaluation_float64/.")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: data/<script stem>/<timestamp>).")
    parser.add_argument("--replot", default=None, help="Rebuild table.md of this output directory from summary.yaml.")
    args = parser.parse_args()

    if args.replot is not None:
        out_dir = Path(args.replot)
        with open(out_dir / "summary.yaml") as handle:
            write_table(yaml.safe_load(handle), out_dir / "table.md")
        print(f"table rebuilt from {out_dir / 'summary.yaml'}")
        return
    if not args.run_dirs:
        sys.exit("ERROR: --run-dirs is required (unless --replot).")

    run_dirs = sorted(Path(p) for p in args.run_dirs)
    out_dir = Path(args.out_dir) if args.out_dir else (
        script_data_dir(__file__) / datetime.now().astimezone().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(out_dir / "diagnostic.log"), logging.StreamHandler()])
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    start = time.time()
    torch.set_num_threads(args.num_threads)
    logger.info(f"command: {' '.join(sys.argv)}")
    logger.info(f"host {socket.gethostname()}, python {platform.python_version()}, torch {torch.__version__}, "
                f"numpy {np.__version__}, CUDA available {torch.cuda.is_available()} (not used, CPU only), "
                f"threads {torch.get_num_threads()}")
    logger.info(f"git: {get_git_metadata(find_repo_root())}")
    logger.info("no random number generator is used (deterministic grids; the unused ResNet of Phi_0 is drawn "
                "from torch.manual_seed(0) and multiplied by g1 = 0)")

    configuration = common_run_configuration(run_dirs)
    logger.info(f"configuration shared by the {len(run_dirs)} runs: {configuration}")
    if configuration["dtype"] != "float32" or configuration["num_threads"] != args.num_threads:
        logger.warning(f"the runs used dtype {configuration['dtype']} and {configuration['num_threads']} threads; "
                       f"Phi_0 is evaluated with {args.num_threads} threads")
    contract = DoubleBarrierContract(**configuration["contract"])

    base = {}
    saved_arrays = {}
    for dtype_name, dtype in (("float32", torch.float32), ("float64", torch.float64)):
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            model = extension_without_network(contract, configuration["delta0"], configuration["delta1"])
            evaluation = experiment.evaluate_against_reference(model, contract, configuration["corner_window"])
            greeks = experiment.evaluate_greeks_near_barriers(model, contract)
        finally:
            torch.set_default_dtype(previous_dtype)
        base[dtype_name] = {"evaluation": evaluation, "greeks": greeks}
        saved_arrays.update({f"{dtype_name}_price_{key}": value for key, value in evaluation["arrays"].items()})
        saved_arrays.update({f"{dtype_name}_greeks_{key}": value for key, value in greeks["arrays"].items()})
        logger.info(f"Phi_0 evaluated in {dtype_name}")
    np.savez(out_dir / "extension_without_network.npz", **saved_arrays)

    runs = []
    for run_dir in run_dirs:
        artefact_dir = run_dir if args.evaluation_dtype == "float32" else run_dir / f"evaluation_{args.evaluation_dtype}"
        with open(artefact_dir / "summary.yaml") as handle:
            summary = yaml.safe_load(handle)
        if summary.get("evaluation_dtype", configuration["dtype"]) != args.evaluation_dtype:
            raise ValueError(f"{artefact_dir} was evaluated in {summary.get('evaluation_dtype')}, "
                             f"not {args.evaluation_dtype}.")
        runs.append({"run_dir": str(artefact_dir), "seed": summary["seed"], "summary": summary,
                     "evaluation": dict(np.load(artefact_dir / "evaluation.npz")),
                     "greeks": dict(np.load(artefact_dir / "greeks.npz"))})
        logger.info(f"loaded {artefact_dir} (seed {summary['seed']})")

    base_in_evaluation_dtype = base[args.evaluation_dtype]  # Phi_0 in the evaluation dtype of the run artefacts
    masks = corner_window_masks(base_in_evaluation_dtype["evaluation"]["arrays"], contract, configuration["corner_window"])
    comparison = []
    for level in args.levels:
        index = level_index(level)
        for quantity, region, label in COMPARED_QUANTITIES:
            source = "evaluation" if quantity == "price" else "greeks"
            values = [float(base[d][source]["metrics"]["per_level"][index][region]["max_abs_error"])
                      for d in ("float32", "float64")]
            mode_e = [float(run["summary"][quantity]["per_level"][index][region]["max_abs_error"]) for run in runs]
            network = [network_term_maximum(quantity, region, index, run["evaluation"], run["greeks"],
                                            base_in_evaluation_dtype["evaluation"]["arrays"], base_in_evaluation_dtype["greeks"]["arrays"], masks)
                       for run in runs]
            row = {"time_to_maturity": float(experiment.EVALUATION_TIME_TO_MATURITY_LEVELS[index]), "label": label,
                   "quantity": quantity, "region": region, "extension_float32": values[0],
                   "extension_float64": values[1], "mode_e": interval(mode_e), "mode_e_per_seed": mode_e,
                   "network_term": interval(network), "network_term_per_seed": network}
            comparison.append(row)
            logger.info(f"tau={row['time_to_maturity']:.0e}  {label:28s}  Phi_0 float32 {values[0]:.3e}  "
                        f"float64 {values[1]:.3e}  mode E {row['mode_e']}  network term {row['network_term']}")

    outside = []
    for run in runs:
        arrays = run["evaluation"]
        run_masks = corner_window_masks(arrays, contract, configuration["corner_window"])
        error = np.where(run_masks["outside_corner_windows"], np.abs(arrays["learned"] - arrays["reference"]), -1.0)
        level, point = np.unravel_index(int(np.argmax(error)), error.shape)
        row = {"seed": run["seed"], "s": float(arrays["s_grid"][level, point]),
               "time_to_maturity": float(arrays["time_to_maturity_levels"][level]),
               "time_to_maturity_effective": float(arrays["time_to_maturity_effective"][level]),
               "error": float(arrays["learned"][level, point] - arrays["reference"][level, point]),
               "reference": float(arrays["reference"][level, point])}
        if not math.isclose(abs(row["error"]), run["summary"]["price"]["pooled"]["outside_corner_windows"]["max_abs_error"],
                            rel_tol=1e-12):
            raise ValueError(f"seed {run['seed']}: the located maximum differs from the summary value.")
        outside.append(row)
        logger.info(f"seed {row['seed']}: max |e| outside both windows at s={row['s']:.6f}, "
                    f"tau={row['time_to_maturity']:.3g} (e={row['error']:.3e}, V={row['reference']:.6f})")

    summary = {"run_dirs": [run["run_dir"] for run in runs], "seeds": [run["seed"] for run in runs],
               "evaluation_dtype": args.evaluation_dtype,
               "configuration": configuration, "levels": [float(x) for x in args.levels],
               "comparison": comparison, "outside_windows_maximum": outside}
    with open(out_dir / "summary.yaml", "w") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    write_table(summary, out_dir / "table.md")
    logger.info(f"written: {out_dir / 'summary.yaml'}, {out_dir / 'table.md'}, "
                f"{out_dir / 'extension_without_network.npz'}")
    logger.info(f"wall-clock time {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
