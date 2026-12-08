r"""Validation of the autocall reference (Gaussian convolution in time, Gauss--Legendre quadrature in space) by an
independent Crank--Nicolson solver with Rannacher start-up, for the price, Delta and Gamma.

For each grid M in --grids (Delta x = |ln P|/M, K = --steps-per-cell * M time steps per interval), the Crank--Nicolson
solution of :mod:`learning_option_pricing.solvers.autocall_crank_nicolson` is compared to the reference
:meth:`~learning_option_pricing.pricing.autocall_reference.AutocallReferencePricer.price_and_greeks_on_interval` at the
grid nodes of [0.3, 1.7], on each interval, at tau in {L/64, L/16, L/4, L} (L = t_i - t_(i-1)). Recorded per interval,
level, quantity and price slice (:func:`~learning_option_pricing.pricing.autocall.price_slices`): the maximal
absolute difference, the ratio between consecutive grids (2 for first order, 4 for second order), and the maximal
difference between the Richardson extrapolation (4 V_(2M) - V_M)/3 of the two finest grids and the reference.

Deterministic (no random number): no seed.

Usage:
    python3 experiments/python_scripts/exp_autocall/validate_reference_crank_nicolson.py
    python3 experiments/python_scripts/exp_autocall/validate_reference_crank_nicolson.py --replot data/validate_reference_crank_nicolson/<run_dir>
"""
from __future__ import annotations

import argparse
import logging
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from learning_option_pricing.pricing.autocall import (  # noqa: E402
    EVALUATION_PRICE_RANGE,
    AutocallContract,
    price_slice_masks,
    price_slices,
)
from learning_option_pricing.pricing.autocall_reference import AutocallReferencePricer  # noqa: E402
from learning_option_pricing.solvers.autocall_crank_nicolson import solve_autocall_crank_nicolson  # noqa: E402
from learning_option_pricing.utils.figure_layout import finalize_figure  # noqa: E402
from learning_option_pricing.utils.run_context import find_repo_root, get_git_metadata, script_data_dir  # noqa: E402


logger = logging.getLogger("validate_reference_crank_nicolson")
QUANTITIES = ("price", "delta", "gamma")
LEVEL_FRACTIONS = (1.0 / 64.0, 1.0 / 16.0, 1.0 / 4.0, 1.0)
FORMULA_TEXT = (
    r"$e_M=|q_M^{CN}-q^{\mathrm{ref}}|$, $q\in\{V,\partial_sV,\partial_{ss}V\}$; Crank-Nicolson in $x=\ln s$, "
    r"$\Delta x=|\ln P|/M$, $K=2M$ steps per interval, 4 implicit Euler half-steps after each date (Rannacher)" "\n"
    r"Reference: closed form on $Q_N$; $V=(1+c_i)D(s;A,\tau)+e^{-r\tau}\int_{-12}^{\min(z_A,12)}F_{i+1}(e^{m+\sigma\sqrt{\tau}z})"
    r"\varphi(z)dz$ on $Q_i$; Greeks: $\partial_s V=V_x/s$, $\partial_{ss}V=(V_{xx}-V_x)/s^2$"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--observation-dates", type=float, nargs="+", default=[1.0 / 3.0, 2.0 / 3.0, 1.0])
    parser.add_argument("--coupons", type=float, nargs="+", default=[0.05, 0.10, 0.15])
    parser.add_argument("--recall-level", type=float, default=1.0)
    parser.add_argument("--protection-level", type=float, default=0.6)
    parser.add_argument("--r", type=float, default=0.03)
    parser.add_argument("--sigma", type=float, default=0.3)
    parser.add_argument("--grids", type=int, nargs="+", default=[64, 128, 256, 512, 1024],
                        help="Cells M between ln P and ln A, increasing, each twice the previous one.")
    parser.add_argument("--steps-per-cell", type=int, default=2, help="K = steps_per_cell * M time steps per interval.")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--replot", type=str, default=None, metavar="RUN_DIR")
    return parser.parse_args()


def compare(contract: AutocallContract, grids: list[int], steps_per_cell: int, out_dir: Path) -> dict:
    pricer = AutocallReferencePricer(contract)
    results = {"grids": grids, "intervals": {}}
    arrays = {}
    finest_two = {}
    for grid in grids:
        steps = steps_per_cell * grid
        if steps % 64 != 0:
            raise SystemExit(f"ERROR: K = {steps} must be a multiple of 64 (levels L/64, L/16, L/4, L).")
        output_steps = tuple(int(round(f * steps)) for f in LEVEL_FRACTIONS)
        start = time.time()
        solution = solve_autocall_crank_nicolson(contract, grid, steps, output_steps)
        logger.info(f"M={grid}: dx={solution.x[1] - solution.x[0]:.3e}, {solution.x.size} nodes, K={steps} steps per "
                    f"interval, x in [{solution.x[0]:.4f}, {solution.x[-1]:.4f}], {time.time() - start:.2f} s")
        for interval in range(contract.number_of_intervals, 0, -1):
            s, value, delta, gamma = solution.greeks(interval)
            inside = (s >= EVALUATION_PRICE_RANGE[0]) & (s <= EVALUATION_PRICE_RANGE[1])
            s = s[inside]
            masks = price_slice_masks(s, contract)
            taus = solution.time_to_date(interval)
            entry = results["intervals"].setdefault(interval, {"levels": [float(t) for t in taus], "by_grid": {}})
            per_grid = {q: {name: [] for name in ["all", *masks]} for q in QUANTITIES}
            for level, tau in enumerate(taus):
                exact = pricer.price_and_greeks_on_interval(interval, s, float(tau))
                numerical = (value[level, inside], delta[level, inside], gamma[level, inside])
                for quantity, approximation, reference in zip(QUANTITIES, numerical, exact):
                    difference = np.abs(approximation - reference)
                    per_grid[quantity]["all"].append(float(difference.max()))
                    for name, mask in masks.items():
                        per_grid[quantity][name].append(float(difference[mask].max()))
                    arrays[f"interval{interval}_M{grid}_level{level}_{quantity}_difference"] = approximation - reference
                    arrays[f"interval{interval}_M{grid}_level{level}_s"] = s
                    if grid in grids[-2:]:
                        finest_two.setdefault((interval, level, quantity), {})[grid] = (s, approximation, reference)
            entry["by_grid"][grid] = per_grid
    # Convergence ratios and Richardson extrapolation of the two finest grids (nodes of the coarser one).
    for interval, entry in results["intervals"].items():
        entry["ratio_between_consecutive_grids"] = {
            quantity: {name: [[float(a / b) if b > 0 else None for a, b in zip(entry["by_grid"][g0][quantity][name],
                                                                             entry["by_grid"][g1][quantity][name])]
                              for g0, g1 in zip(grids[:-1], grids[1:])]
                       for name in entry["by_grid"][grids[0]][quantity]}
            for quantity in QUANTITIES}
        extrapolated = {quantity: [] for quantity in QUANTITIES}
        for level in range(len(LEVEL_FRACTIONS)):
            for quantity in QUANTITIES:
                coarse_s, coarse, reference = finest_two[(interval, level, quantity)][grids[-2]]
                fine_s, fine, _ = finest_two[(interval, level, quantity)][grids[-1]]
                fine_on_coarse = np.interp(coarse_s, fine_s, fine)
                matched = np.isclose(np.interp(coarse_s, fine_s, fine_s), coarse_s, rtol=0.0, atol=1e-12)
                richardson = (4.0 * fine_on_coarse[matched] - coarse[matched]) / 3.0
                extrapolated[quantity].append(float(np.abs(richardson - reference[matched]).max()))
        entry["richardson_extrapolation_max_abs_difference"] = extrapolated
    np.savez(out_dir / "differences.npz", **arrays)
    return results


def plot(results: dict, contract: AutocallContract, out_path: Path) -> None:
    intervals = sorted(results["intervals"], reverse=True)
    grids = results["grids"]
    fig, axes = plt.subplots(len(QUANTITIES), len(intervals), figsize=(4.4 * len(intervals) + 2.5, 3.4 * len(QUANTITIES)),
                             squeeze=False)
    fig.subplots_adjust(bottom=0.18, hspace=0.45, wspace=0.35, right=0.82)
    spacing = [abs(np.log(contract.protection_level) - np.log(contract.recall_level)) / m for m in grids]
    colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(LEVEL_FRACTIONS)))
    for column, interval in enumerate(intervals):
        entry = results["intervals"][interval]
        for row, quantity in enumerate(QUANTITIES):
            ax = axes[row, column]
            for level, colour in enumerate(colours):
                values = [entry["by_grid"][g][quantity]["all"][level] for g in grids]
                ax.loglog(spacing, values, color=colour, marker="o", ms=3, lw=1.3,
                          label=rf"$\tau={entry['levels'][level]:.3g}$")
            slope = np.array(spacing) ** 2
            ax.loglog(spacing, slope / slope[-1] * entry["by_grid"][grids[-1]][quantity]["all"][-1], color="grey",
                      ls=":", lw=1.0, label=r"Slope 2 ($\propto\Delta x^2$)")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel(r"Grid spacing $\Delta x$")
            ax.set_ylabel(rf"$\max_{{[0.3,1.7]}}e_M$, {quantity.capitalize()}")
            ax.set_title(f"Interval {interval}, {quantity.capitalize()}")
    legend = axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.suptitle("Crank-Nicolson with Rannacher start-up against the quadrature reference")
    finalize_figure(fig, out_path, legends=[legend], formula=FORMULA_TEXT, axes=list(axes.ravel()))


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if args.replot is not None:
        run_dir = Path(args.replot)
        with open(run_dir / "results.yaml") as handle:
            stored = yaml.safe_load(handle)
        plot(stored["results"], AutocallContract(**{k: tuple(v) if isinstance(v, list) else v
                                                    for k, v in stored["contract"].items()}),
             run_dir / "convergence.png")
        return
    if any(b != 2 * a for a, b in zip(args.grids[:-1], args.grids[1:])):
        sys.exit("ERROR: each grid of --grids must be twice the previous one.")
    contract = AutocallContract(tuple(args.observation_dates), tuple(args.coupons), args.recall_level,
                                args.protection_level, args.r, args.sigma)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else script_data_dir(__file__) / f"{timestamp}_grids{'-'.join(map(str, args.grids))}"
    out_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out_dir / "validation.log")
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S"))
    logging.getLogger().addHandler(handler)
    logger.info(f"Log file: tail -f {(out_dir / 'validation.log').resolve()}")
    logger.info(f"Command: {' '.join([sys.executable] + sys.argv)}")
    logger.info(f"Host {socket.gethostname()}, Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy "
                f"{scipy.__version__}; git {get_git_metadata(find_repo_root(Path(__file__)))}")
    logger.info(f"Contract {contract}; arguments {vars(args)}; slices {price_slices(contract)}")
    start = time.time()
    results = compare(contract, args.grids, args.steps_per_cell, out_dir)
    for interval, entry in sorted(results["intervals"].items(), reverse=True):
        for quantity in QUANTITIES:
            finest = entry["by_grid"][args.grids[-1]][quantity]
            logger.info(f"interval {interval}, {quantity}: max difference on the finest grid by level "
                        f"{['%.2e' % v for v in finest['all']]}; by slice (all levels) "
                        f"{ {k: '%.2e' % max(v) for k, v in finest.items() if k != 'all'} }")
            logger.info(f"interval {interval}, {quantity}: ratios between consecutive grids (whole range, by level) "
                        f"{[['%.2f' % x for x in row] for row in entry['ratio_between_consecutive_grids'][quantity]['all']]}")
            logger.info(f"interval {interval}, {quantity}: Richardson extrapolation of the two finest grids against the "
                        f"reference, by level {['%.2e' % v for v in entry['richardson_extrapolation_max_abs_difference'][quantity]]}")
    with open(out_dir / "results.yaml", "w") as handle:
        yaml.safe_dump({"contract": {"observation_dates": list(contract.observation_dates),
                                     "coupons": list(contract.coupons), "recall_level": contract.recall_level,
                                     "protection_level": contract.protection_level, "rate": contract.rate,
                                     "volatility": contract.volatility},
                        "arguments": vars(args), "slices": [list(x) for x in price_slices(contract)],
                        "results": results}, handle, sort_keys=False)
    plot(results, contract, out_dir / "convergence.png")
    logger.info(f"wall-clock {time.time() - start:.1f} s; results -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
