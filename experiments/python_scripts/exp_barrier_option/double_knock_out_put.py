r"""Test case 2 of the master note: double knock-out put, mode E (two enriched corners) against the
penalty baseline P.

Contract (default): K = 1, B_d = 0.6, B_u = 0.9, sigma = 0.3, r = 0.03, T = 1, so that both corners
(B_d, T) and (B_u, T) are conflicting (0 < B_d < B_u < K), with jumps Delta_d = K - B_d = 0.4 and
Delta_u = K - B_u = 0.1.

Mode E (hard constraints, both corners enriched; formulas in
:mod:`learning_option_pricing.pricing.double_barrier`):

    Phi = E_d + E_u + h + d Psi_theta,
    d   = (T-t)(s-B_d)(B_u-s)/(B_u-B_d),
    E_i = chi_i(s,t) Delta_i erf(xi_i),  xi_d = ln(s/B_d)/(sigma sqrt(2(T-t))),  xi_u = ln(B_u/s)/(...),
    chi_i = 1 - zeta((r_i - delta0)/(delta1 - delta0)),  r_i = |s - B_i| + (T-t)  (l1 space-time cutoff),
    h   = pi - chi_d(s,T) pi(B_d,t) - chi_u(s,T) pi(B_u,t),  pi the closed-form split profile.

Default radii delta0 = 0.05, delta1 = (B_u - B_d)/2 = 0.15. The traces of Phi on the lid and on both
faces are exact for every Psi_theta (test/pricing/test_double_barrier.py).

Mode P (penalty baseline): Phi = Psi_theta, with the lid and both face conditions as weighted
penalty terms lambda_T mean w (Phi(s,T) - (K-s)^+)^2 + lambda_d mean w Phi(B_d,t)^2
+ lambda_u mean w Phi(B_u,t)^2, on boundary points from a uniform / log-uniform mixture in the
distance to the nearest corner.

Both modes: interior residual by autograd on the whole Phi; collocation points from the mixture of
:class:`~learning_option_pricing.pricing.double_barrier.TwoCornerTriangleSampling` (uniform on
(B_d, B_u) x {tau_min <= tau <= T}, plus one group uniform on the l1 triangle of each corner), the
squared residual weighted by u/m; Adam (learning rate 0.01, decay 0.85 every 2000 iterations up to
10000, then every 5000), as the one-barrier pilot; restored state chosen on a fixed validation set
(weighted interior loss, plus the penalties in mode P); then a test against the reference dko_put
(image series, n_max = 8, :mod:`learning_option_pricing.pricing.double_barrier_reference`) on the
levels tau_k = 10^(-6 + k/2), k = 0, ..., 12, of a 401-point uniform price grid of [B_d, B_u].

Usage:
    python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --mode E --seed 0 --num-threads 4
    python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --mode P --seed 0 --num-threads 4

    Smoke test:
    python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --mode E --debug --iters 200

    Figures of one run from its saved artefacts (no training, no recomputation):
    python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --replot data/double_knock_out_put/<run_dir>

    Comparison of several runs (E and P, several seeds) from their saved summaries:
    python3 experiments/python_scripts/exp_barrier_option/double_knock_out_put.py --aggregate <run_dir> <run_dir> ...
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
import random
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from learning_option_pricing.models.etcnn import ETCNN, InputNormalization  # noqa: E402
from learning_option_pricing.models.resnet import ResNet  # noqa: E402
from learning_option_pricing.pricing.double_barrier import (  # noqa: E402
    DoubleBarrierBoundaryPenaltySampling,
    DoubleBarrierContract,
    DoubleBarrierCornerEnrichedExtension,
    TwoCornerTriangleSampling,
    double_barrier_composite_distance,
)
from learning_option_pricing.pricing.double_barrier_reference import (
    dko_put,  # noqa: E402
)
from learning_option_pricing.pricing.terminal import bsm_operator  # noqa: E402
from learning_option_pricing.utils.figure_layout import finalize_figure  # noqa: E402
from learning_option_pricing.utils.run_context import (  # noqa: E402
    find_repo_root,
    get_git_metadata,
    script_data_dir,
)


logger = logging.getLogger("double_knock_out_put")

#: Below this many iterations a run must carry --debug (smoke-test guard).
SMOKE_TEST_ITERS_THRESHOLD = 1000

DEFAULT_K = 1.0
DEFAULT_LOWER_BARRIER = 0.6
DEFAULT_UPPER_BARRIER = 0.9
DEFAULT_R = 0.03
DEFAULT_SIGMA = 0.3
DEFAULT_T = 1.0
DEFAULT_DELTA0 = 0.05
DEFAULT_SMALLEST_TIME_TO_MATURITY = 1e-6
DEFAULT_CORNER_TRIANGLE_SIZE = 0.1
DEFAULT_CORNER_FRACTION_PER_CORNER = 0.25
DEFAULT_CORNER_WINDOW = 0.1
DEFAULT_PENALTY_BOUNDARY_POINTS = 1024
DEFAULT_VALIDATION_SET_SIZE = 65_536
DEFAULT_BOUNDARY_VALIDATION_POINTS_PER_FACE = 8192
VALIDATION_CHUNK_SIZE = 8192
REFERENCE_NUMBER_OF_IMAGES = 8
EVALUATION_PRICE_POINTS = 401
EVALUATION_TIME_TO_MATURITY_LEVELS = tuple(10.0 ** (-6.0 + k / 2.0) for k in range(13))
MODES = ("E", "P")

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------------------------------
# Seeds, random-number-generator state, schedule
# ---------------------------------------------------------------------------------------------------

def derive_seed(master_seed: int, role: str) -> int:
    """Per-role seed from the master seed: stable blake2b hash of ``"<master_seed>:<role>"`` (as the
    one-barrier pilot). The role tag is the only decorrelation key, so modes E and P share the model
    initialisation, the collocation batches and the validation set at the same master seed."""
    digest = hashlib.blake2b(f"{master_seed}:{role}".encode(), digest_size=8).hexdigest()
    return int(digest, 16) % (2**31 - 1)


SEED_ROLES = ("model_initialisation", "collocation_sampler", "boundary_sampler", "validation_set",
              "boundary_validation_set")


def _capture_rng_state() -> dict:
    return {"torch_cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "python_random": random.getstate()}


def _restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8))
    np.random.set_state(state["numpy"])
    random.setstate(state["python_random"])


def learning_rate_factor(step: int) -> float:
    """Decay 0.85 every 2000 iterations up to 10000, then every 5000 (schedule of the one-barrier pilot)."""
    decays = step // 2000 if step <= 10_000 else 10_000 // 2000 + (step - 10_000) // 5000
    return 0.85**decays


def adaptive_log_every(total_iterations: int, number_of_lines: int = 50) -> int:
    raw = max(1, total_iterations / number_of_lines)
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 5, 10):
        if factor * magnitude >= raw:
            return int(factor * magnitude)
    return int(10 * magnitude)


# ---------------------------------------------------------------------------------------------------
# Model and losses
# ---------------------------------------------------------------------------------------------------

def build_model(mode: str, contract: DoubleBarrierContract, delta0: float, delta1: float, model_seed: int) -> ETCNN:
    """The trial solution of ``mode``. The ResNet backbone is drawn first from ``model_seed`` in both
    modes, so that Psi_theta is initialised identically in E and P at the same master seed."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    torch.manual_seed(model_seed)
    resnet = ResNet()
    normalizer = InputNormalization(contract.strike)
    if mode == "P":
        def one(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return torch.ones_like(s)

        def zero(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(s)
        return ETCNN(resnet=resnet, g1=one, g2=zero, normalizer=normalizer)
    extension = DoubleBarrierCornerEnrichedExtension(contract, delta0, delta1)

    def distance(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return double_barrier_composite_distance(s, t, contract)
    return ETCNN(resnet=resnet, g1=distance, g2=extension, normalizer=normalizer)


def evaluate_trial_solution(model: ETCNN, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Phi(s, t) for one-dimensional ``s`` and ``t`` of equal length."""
    return model(torch.stack([s, t], dim=1)).squeeze(1)


def interior_loss(model: ETCNN, s: torch.Tensor, t: torch.Tensor, weights: torch.Tensor,
                  contract: DoubleBarrierContract) -> torch.Tensor:
    """mean(w (L^BS Phi)^2), the operator applied by autograd to the whole trial solution Phi."""
    s = s.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    residual = bsm_operator(evaluate_trial_solution(model, s, t), s, t, contract.rate, 0.0, contract.volatility)
    return torch.mean(weights.to(residual.dtype) * residual**2)


def boundary_penalties(model: ETCNN, batch: dict, contract: DoubleBarrierContract
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted mean squared violations on the lid, the lower face and the upper face (mode P)."""
    dtype = torch.get_default_dtype()
    lid_s = batch["lid_s"]
    lid_value = evaluate_trial_solution(model, lid_s, torch.full_like(lid_s, contract.maturity))
    lid_datum = torch.clamp(contract.strike - lid_s, min=0.0)
    terminal = torch.mean(batch["lid_weights"].to(dtype) * (lid_value - lid_datum) ** 2)
    lower_t = batch["lower_face_t"]
    lower = torch.mean(batch["lower_face_weights"].to(dtype)
                       * evaluate_trial_solution(model, torch.full_like(lower_t, contract.lower_barrier), lower_t) ** 2)
    upper_t = batch["upper_face_t"]
    upper = torch.mean(batch["upper_face_weights"].to(dtype)
                       * evaluate_trial_solution(model, torch.full_like(upper_t, contract.upper_barrier), upper_t) ** 2)
    return terminal, lower, upper


def validation_losses(model: ETCNN, validation_set: dict, boundary_validation_set: dict | None,
                      contract: DoubleBarrierContract, penalty_weights: dict) -> dict:
    """Weighted interior loss on the fixed validation set (mean of equal chunks), and in mode P the
    three penalties on the fixed boundary validation set; ``total`` is the selection criterion."""
    size = validation_set["s"].numel()
    interior = 0.0
    for start in range(0, size, VALIDATION_CHUNK_SIZE):
        chunk = slice(start, start + VALIDATION_CHUNK_SIZE)
        interior += float(interior_loss(model, validation_set["s"][chunk], validation_set["t"][chunk],
                                        validation_set["weights"][chunk], contract).detach())
    interior /= size // VALIDATION_CHUNK_SIZE
    result = {"interior": interior, "total": interior}
    if boundary_validation_set is not None:
        with torch.no_grad():
            terminal, lower, upper = (float(x) for x in boundary_penalties(model, boundary_validation_set, contract))
        result.update(terminal=terminal, lower_face=lower, upper_face=upper,
                      total=interior + penalty_weights["terminal"] * terminal + penalty_weights["lower_face"] * lower
                      + penalty_weights["upper_face"] * upper)
    return result


# ---------------------------------------------------------------------------------------------------
# Evaluation against the reference
# ---------------------------------------------------------------------------------------------------

def evaluate_against_reference(model: ETCNN, contract: DoubleBarrierContract, corner_window: float) -> dict:
    """Price errors on the levels tau_k of a uniform price grid of [B_d, B_u] (faces included).

    The model is evaluated in the training dtype; the reference is evaluated in float64 at the time to
    maturity the model actually sees, T - t with t rounded to the training dtype (``tau_effective``).
    Windows: the l1 corner windows (s - B_d) + tau <= w and (B_u - s) + tau <= w, and their complement.
    """
    dtype = torch.get_default_dtype()
    s_grid = torch.linspace(contract.lower_barrier, contract.upper_barrier, EVALUATION_PRICE_POINTS, dtype=torch.float64)
    s_model = s_grid.to(dtype)
    s_seen = s_model.to(torch.float64).numpy()
    levels = np.asarray(EVALUATION_TIME_TO_MATURITY_LEVELS)
    learned = np.empty((levels.size, s_grid.numel()))
    reference = np.empty_like(learned)
    tau_effective = np.empty(levels.size)
    model.eval()
    with torch.no_grad():
        for index, tau in enumerate(levels):
            t_model = torch.full_like(s_model, contract.maturity - tau)
            tau_effective[index] = contract.maturity - float(t_model[0].to(torch.float64))
            learned[index] = evaluate_trial_solution(model, s_model, t_model).to(torch.float64).numpy()
            reference[index] = dko_put(s_seen, tau_effective[index], K=contract.strike, B=contract.lower_barrier,
                                       U=contract.upper_barrier, r=contract.rate, sigma=contract.volatility,
                                       n_max=REFERENCE_NUMBER_OF_IMAGES)
    model.train()
    error = learned - reference
    lower_window = (s_seen[None, :] - contract.lower_barrier) + tau_effective[:, None] <= corner_window
    upper_window = (contract.upper_barrier - s_seen[None, :]) + tau_effective[:, None] <= corner_window
    outside = ~(lower_window | upper_window)

    def masked_max(values: np.ndarray, mask: np.ndarray) -> float:
        return float(np.abs(values[mask]).max()) if mask.any() else float("nan")

    per_level = []
    for index in range(levels.size):
        norm = float(np.linalg.norm(reference[index]))
        per_level.append({
            "time_to_maturity": float(levels[index]),
            "time_to_maturity_effective": float(tau_effective[index]),
            "relative_l2_price_error": float(np.linalg.norm(error[index]) / norm) if norm > 0 else float("nan"),
            "max_abs_price_error": float(np.abs(error[index]).max()),
            "max_abs_price_error_lower_corner_window": masked_max(error[index], lower_window[index]),
            "max_abs_price_error_upper_corner_window": masked_max(error[index], upper_window[index]),
            "max_abs_price_error_outside_corner_windows": masked_max(error[index], outside[index]),
            "max_abs_value_on_lower_face": float(abs(learned[index, 0])),
            "max_abs_value_on_upper_face": float(abs(learned[index, -1])),
        })
    return {
        "per_level": per_level,
        "max_abs_price_error_all_levels": float(np.abs(error).max()),
        "max_abs_price_error_outside_corner_windows_all_levels": masked_max(error, outside),
        "relative_l2_price_error_at_time_zero": per_level[-1]["relative_l2_price_error"],
        "max_abs_price_error_at_time_zero": per_level[-1]["max_abs_price_error"],
        "arrays": {"s_grid": s_seen, "time_to_maturity_levels": levels, "time_to_maturity_effective": tau_effective,
                   "learned": learned, "reference": reference},
    }


# ---------------------------------------------------------------------------------------------------
# Figures (built only from saved artefacts: history.yaml, evaluation.npz, summary.yaml)
# ---------------------------------------------------------------------------------------------------

FORMULA_TEXT_MODE_E = (
    r"Mode E: $\Phi=E_d+E_u+h+d\,\Psi_\theta$, $d=\tau(s-B_d)(B_u-s)/(B_u-B_d)$, "
    r"$E_i=\chi_i(s,t)\,\Delta_i\,\mathrm{erf}(\xi_i)$, $\xi_d=\ln(s/B_d)/(\sigma\sqrt{2\tau})$, "
    r"$\xi_u=\ln(B_u/s)/(\sigma\sqrt{2\tau})$," "\n"
    r"$\chi_i=1-\zeta((r_i-\delta_0)/(\delta_1-\delta_0))$, $r_i=|s-B_i|+\tau$, "
    r"$h=\pi-\chi_d(s,T)\pi(B_d,t)-\chi_u(s,T)\pi(B_u,t)$, $\pi=e^{\tau\sigma^2\partial_{xx}/2}(K-e^x)^+$, $x=\ln s$"
)
FORMULA_TEXT_MODE_P = (
    r"Mode P: $\Phi=\Psi_\theta$, loss $=\overline{w(\mathcal{L}^{BS}\Phi)^2}+\lambda_T\overline{w(\Phi(s,T)-(K-s)^+)^2}"
    r"+\lambda_d\overline{w\,\Phi(B_d,t)^2}+\lambda_u\overline{w\,\Phi(B_u,t)^2}$"
)
FORMULA_TEXT_REFERENCE = (
    r"Reference $V$: image series of the double knock-out put (dko_put, $|n|\leq 8$); "
    r"error $e=\Phi-V$; levels $\tau_k=10^{-6+k/2}$; corner windows $|s-B_i|+\tau\leq w$"
)


def formula_text_for_mode(mode: str) -> str:
    return (FORMULA_TEXT_MODE_E if mode == "E" else FORMULA_TEXT_MODE_P) + "\n" + FORMULA_TEXT_REFERENCE


def plot_training_history(history: dict, mode: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.subplots_adjust(bottom=0.3)
    ax.semilogy(history["iter"], history["loss"], color="tab:blue", lw=1.2, label="Training batch loss")
    ax.semilogy(history["validation_iter"], history["validation_total"], color="tab:red", lw=1.6,
                label="Validation loss (selection criterion)")
    if mode == "P":
        for key, colour, label in (("validation_interior", "tab:green", "Validation interior term"),
                                   ("validation_terminal", "tab:purple", "Validation lid penalty"),
                                   ("validation_lower_face", "tab:orange", "Validation lower-face penalty"),
                                   ("validation_upper_face", "tab:brown", "Validation upper-face penalty")):
            ax.semilogy(history["validation_iter"], history[key], color=colour, lw=1.0, label=label)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training history, mode {mode}")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend], formula=formula_text_for_mode(mode), axes=[ax])
    plt.close(fig)


def plot_price_and_error_slices(arrays: dict, mode: str, out_path: Path) -> None:
    s = arrays["s_grid"]
    levels = arrays["time_to_maturity_levels"]
    shown = [index for index, tau in enumerate(levels) if any(math.isclose(tau, x, rel_tol=1e-9)
                                                              for x in (1e-6, 1e-4, 1e-2, 1.0))]
    colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(shown)))
    fig, (ax_price, ax_error) = plt.subplots(1, 2, figsize=(11, 5.4))
    fig.subplots_adjust(bottom=0.3, wspace=0.3)
    for colour, index in zip(colours, shown):
        label = rf"$\tau=10^{{{round(math.log10(levels[index]))}}}$"
        ax_price.plot(s, arrays["learned"][index], color=colour, lw=1.5, label=f"Trained, {label}")
        ax_price.plot(s, arrays["reference"][index], color=colour, lw=1.0, ls="--", label=f"Reference, {label}")
        ax_error.semilogy(s, np.abs(arrays["learned"][index] - arrays["reference"][index]) + 1e-300, color=colour,
                          lw=1.3, label=label)
    ax_price.set_xlabel("Price $s$")
    ax_price.set_ylabel(r"$\Phi(s,T-\tau)$ and $V(s,T-\tau)$")
    ax_price.set_title(f"Price, mode {mode}")
    ax_error.set_xlabel("Price $s$")
    ax_error.set_ylabel(r"$|e(s,T-\tau)|$")
    ax_error.set_title("Absolute price error")
    legend = ax_error.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    legend_price = ax_error.legend(*ax_price.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.02, 0.62),
                                   fontsize=7, title="Price panel (left)")
    ax_error.add_artist(legend)
    finalize_figure(fig, out_path, legends=[legend, legend_price], formula=formula_text_for_mode(mode),
                    axes=[ax_price, ax_error])
    plt.close(fig)


def plot_errors_by_level(summary: dict, mode: str, out_path: Path) -> None:
    levels = [row["time_to_maturity"] for row in summary["evaluation"]["per_level"]]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.subplots_adjust(bottom=0.3)
    for key, colour, label in (("max_abs_price_error_lower_corner_window", "tab:blue", "Lower corner window"),
                               ("max_abs_price_error_upper_corner_window", "tab:orange", "Upper corner window"),
                               ("max_abs_price_error_outside_corner_windows", "tab:green", "Outside both windows")):
        ax.loglog(levels, [row[key] for row in summary["evaluation"]["per_level"]], color=colour, marker="o",
                  lw=1.4, label=label)
    ax.set_xlabel(r"Time to maturity $\tau$")
    ax.set_ylabel(r"$\max|e(\cdot,T-\tau)|$")
    ax.set_title(f"Maximal absolute price error by level, mode {mode}")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend], formula=formula_text_for_mode(mode), axes=[ax])
    plt.close(fig)


def replot_run(run_dir: Path) -> None:
    """Rebuild the figures of one run from history.yaml, evaluation.npz and summary.yaml."""
    with open(run_dir / "summary.yaml") as handle:
        summary = yaml.safe_load(handle)
    with open(run_dir / "history.yaml") as handle:
        history = yaml.safe_load(handle)
    arrays = dict(np.load(run_dir / "evaluation.npz"))
    mode = summary["mode"]
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    plot_training_history(history, mode, figures / "training_history.png")
    plot_price_and_error_slices(arrays, mode, figures / "price_and_error_slices.png")
    plot_errors_by_level(summary, mode, figures / "errors_by_level.png")
    logger.info(f"figures rebuilt from the saved artefacts in {figures}")


def aggregate_runs(run_dirs: list[Path], out_dir: Path | None) -> None:
    """Comparison of several runs (modes, seeds) from their summary.yaml files only."""
    summaries = []
    for run_dir in run_dirs:
        with open(run_dir / "summary.yaml") as handle:
            summary = yaml.safe_load(handle)
        summary["run_dir"] = str(run_dir)
        summaries.append(summary)
    out_dir = out_dir or (script_data_dir(__file__) / f"comparison_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    table = {}
    for summary in summaries:
        table.setdefault(summary["mode"], []).append({
            "seed": summary["seed"], "run_dir": summary["run_dir"], "best_iteration": summary["best_iteration"],
            "relative_l2_price_error_at_time_zero": summary["evaluation"]["relative_l2_price_error_at_time_zero"],
            "max_abs_price_error_at_time_zero": summary["evaluation"]["max_abs_price_error_at_time_zero"],
            "max_abs_price_error_all_levels": summary["evaluation"]["max_abs_price_error_all_levels"],
            "max_abs_price_error_outside_corner_windows_all_levels":
                summary["evaluation"]["max_abs_price_error_outside_corner_windows_all_levels"],
        })
    with open(out_dir / "comparison_summary.yaml", "w") as handle:
        yaml.safe_dump({"runs": table}, handle, sort_keys=False)
    keys = (("max_abs_price_error_lower_corner_window", "Lower corner window"),
            ("max_abs_price_error_upper_corner_window", "Upper corner window"),
            ("max_abs_price_error_outside_corner_windows", "Outside both windows"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.0), sharey=True)
    fig.subplots_adjust(bottom=0.36)
    colours = {"E": "tab:blue", "P": "tab:red"}
    for ax, (key, title) in zip(axes, keys):
        for mode in sorted(table):
            mode_summaries = [s for s in summaries if s["mode"] == mode]
            levels = [row["time_to_maturity"] for row in mode_summaries[0]["evaluation"]["per_level"]]
            values = np.array([[row[key] for row in s["evaluation"]["per_level"]] for s in mode_summaries])
            ax.loglog(levels, np.median(values, axis=0), color=colours.get(mode, "k"), marker="o", lw=1.5,
                      label=f"Mode {mode}, median over {len(mode_summaries)} seed(s)")
            ax.fill_between(levels, values.min(axis=0), values.max(axis=0), color=colours.get(mode, "k"), alpha=0.2,
                            label=f"Mode {mode}, minimum to maximum")
        ax.set_title(title)
        ax.set_xlabel(r"Time to maturity $\tau$")
    axes[0].set_ylabel(r"$\max|e(\cdot,T-\tau)|$")
    legend = axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    note = ("Modes E and P minimise different objectives (P adds three boundary penalties): their loss values are "
            "not comparable; the price errors are.")
    finalize_figure(fig, out_dir / "figures" / "price_error_by_level_modes.png", legends=[legend],
                    formula=FORMULA_TEXT_MODE_E + "\n" + FORMULA_TEXT_MODE_P + "\n" + FORMULA_TEXT_REFERENCE + "\n" + note,
                    axes=list(axes))
    plt.close(fig)
    logger.info(f"comparison of {len(summaries)} run(s) written to {out_dir}")


# ---------------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------------

def save_checkpoint(path: Path, iteration: int, model: ETCNN, optimizer, scheduler, history: dict, best: dict,
                    collocation_generator: torch.Generator, boundary_generator: torch.Generator | None) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "iteration": iteration, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(), "history": history, "best": best,
        "rng_state": _capture_rng_state(), "collocation_generator_state": collocation_generator.get_state(),
        "boundary_generator_state": None if boundary_generator is None else boundary_generator.get_state(),
    }, temporary)
    temporary.replace(path)
    logger.info(f"checkpoint saved at iteration {iteration} -> {path.resolve()}")


# ---------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default="E", help="E: two enriched corners (hard); P: penalty baseline.")
    parser.add_argument("--K", type=float, default=DEFAULT_K, help="Strike.")
    parser.add_argument("--lower-barrier", type=float, default=DEFAULT_LOWER_BARRIER, help="B_d.")
    parser.add_argument("--upper-barrier", type=float, default=DEFAULT_UPPER_BARRIER, help="B_u, with B_d < B_u < K.")
    parser.add_argument("--r", type=float, default=DEFAULT_R, help="Risk-free rate.")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA, help="Volatility.")
    parser.add_argument("--T", type=float, default=DEFAULT_T, help="Maturity.")
    parser.add_argument("--delta0", type=float, default=DEFAULT_DELTA0, help="Inner radius of the l1 space-time cutoffs.")
    parser.add_argument("--delta1", type=float, default=None,
                        help="Outer radius of the l1 space-time cutoffs (default (B_u - B_d)/2).")
    parser.add_argument("--smallest-time-to-maturity", type=float, default=DEFAULT_SMALLEST_TIME_TO_MATURITY,
                        help="tau_min > 0: every collocation point has T - t >= tau_min.")
    parser.add_argument("--corner-triangle-size", type=float, default=DEFAULT_CORNER_TRIANGLE_SIZE,
                        help="delta_T of the two l1 corner triangles |s - B_i| + tau <= delta_T of the collocation mixture.")
    parser.add_argument("--corner-fraction-per-corner", type=float, default=DEFAULT_CORNER_FRACTION_PER_CORNER,
                        help="Fraction of each batch drawn on each corner triangle (0 for uniform collocation).")
    parser.add_argument("--corner-window", type=float, default=DEFAULT_CORNER_WINDOW,
                        help="Size w of the l1 corner windows of the evaluation (not used in training).")
    parser.add_argument("--penalty-terminal-weight", type=float, default=1.0, help="lambda_T (mode P).")
    parser.add_argument("--penalty-lower-face-weight", type=float, default=1.0, help="lambda_d (mode P).")
    parser.add_argument("--penalty-upper-face-weight", type=float, default=1.0, help="lambda_u (mode P).")
    parser.add_argument("--penalty-boundary-points", type=int, default=DEFAULT_PENALTY_BOUNDARY_POINTS,
                        help="Boundary points per face and per batch (mode P; even, the lid is split in two halves).")
    parser.add_argument("--penalty-log-uniform-fraction", type=float, default=0.5)
    parser.add_argument("--penalty-smallest-distance-to-corner", type=float, default=1e-6,
                        help="Lower end of the log-uniform law on the lid (mode P).")
    parser.add_argument("--penalty-smallest-time-to-maturity", type=float, default=1e-6,
                        help="Lower end of the log-uniform law on the faces (mode P).")
    parser.add_argument("--iters", type=int, default=50_000, help="Training iterations.")
    parser.add_argument("--n-f", type=int, default=4096, help="Interior collocation points per batch.")
    parser.add_argument("--validation-every", type=int, default=1000)
    parser.add_argument("--validation-set-size", type=int, default=DEFAULT_VALIDATION_SET_SIZE,
                        help=f"Interior validation points (a multiple of {VALIDATION_CHUNK_SIZE}).")
    parser.add_argument("--log-every", type=int, default=None, help="Log interval (default: adaptive).")
    parser.add_argument("--checkpoint-every", type=int, default=2000, help="Checkpoint period (0 disables).")
    parser.add_argument("--resume", action="store_true", help="Resume from <out-dir>/checkpoint.pt if present.")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Run directory (default data/double_knock_out_put/<timestamp>_<config tag>).")
    parser.add_argument("--seed", type=int, default=0, help="Master seed; every per-role seed derives from it.")
    parser.add_argument("--num-threads", type=int, default=None,
                        help="torch.set_num_threads; float32 runs are comparable only at equal thread counts.")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--debug", action="store_true", help=f"Required below {SMOKE_TEST_ITERS_THRESHOLD} iterations.")
    parser.add_argument("--replot", type=str, default=None, metavar="RUN_DIR",
                        help="Rebuild the figures of a run from its saved artefacts, without training.")
    parser.add_argument("--aggregate", type=str, nargs="+", default=None, metavar="RUN_DIR",
                        help="Compare several runs from their summary.yaml files, without training.")
    parser.add_argument("--aggregate-out-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.replot is not None or args.aggregate is not None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
        logging.getLogger("matplotlib.mathtext").setLevel(logging.WARNING)
        if args.replot is not None:
            replot_run(Path(args.replot))
        else:
            aggregate_runs([Path(p) for p in args.aggregate],
                           Path(args.aggregate_out_dir) if args.aggregate_out_dir else None)
        return

    if args.num_threads is not None:
        if args.num_threads < 1:
            sys.exit(f"ERROR: --num-threads must be >= 1; got {args.num_threads}.")
        torch.set_num_threads(args.num_threads)
    if args.dtype == "float64":
        torch.set_default_dtype(torch.float64)
    if not args.debug and args.iters < SMOKE_TEST_ITERS_THRESHOLD:
        sys.exit(f"ERROR: --iters {args.iters} is below the smoke-test threshold ({SMOKE_TEST_ITERS_THRESHOLD}); "
                 f"pass --debug for a short run.")
    if args.validation_set_size < VALIDATION_CHUNK_SIZE or args.validation_set_size % VALIDATION_CHUNK_SIZE != 0:
        sys.exit(f"ERROR: --validation-set-size must be a positive multiple of {VALIDATION_CHUNK_SIZE}.")

    try:
        contract = DoubleBarrierContract(args.K, args.lower_barrier, args.upper_barrier, args.r, args.sigma, args.T)
        delta1 = args.delta1 if args.delta1 is not None else 0.5 * contract.corridor_width
        if args.mode == "E":
            DoubleBarrierCornerEnrichedExtension(contract, args.delta0, delta1)  # validates the radii
        collocation_sampling = TwoCornerTriangleSampling(
            contract.lower_barrier, contract.upper_barrier, contract.maturity, args.smallest_time_to_maturity,
            args.corner_triangle_size, args.corner_fraction_per_corner)
        boundary_sampling = (DoubleBarrierBoundaryPenaltySampling(
            contract.lower_barrier, contract.upper_barrier, contract.maturity,
            args.penalty_smallest_distance_to_corner, args.penalty_smallest_time_to_maturity,
            args.penalty_log_uniform_fraction) if args.mode == "P" else None)
    except ValueError as error:
        sys.exit(f"ERROR: {error}")
    penalty_weights = {"terminal": args.penalty_terminal_weight, "lower_face": args.penalty_lower_face_weight,
                       "upper_face": args.penalty_upper_face_weight}

    # ---- run directory and log file
    debug_prefix = "_debug_" if args.debug else ""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    mode_tag = (f"_d0{args.delta0:g}_d1{delta1:g}" if args.mode == "E" else
                f"_lambdaT{args.penalty_terminal_weight:g}_lambdad{args.penalty_lower_face_weight:g}"
                f"_lambdau{args.penalty_upper_face_weight:g}_nb{args.penalty_boundary_points}")
    tag = (f"{debug_prefix}{timestamp}_mode{args.mode}_iters{args.iters}_seed{args.seed}{mode_tag}"
           f"_triangle{args.corner_triangle_size:g}_cornerfraction{args.corner_fraction_per_corner:g}"
           f"_taumin{args.smallest_time_to_maturity:g}_{args.dtype}")
    out_dir = Path(args.out_dir) if args.out_dir is not None else script_data_dir(__file__) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    log_path = (out_dir / "training.log").resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)], force=True)
    logging.getLogger("matplotlib.mathtext").setLevel(logging.WARNING)

    seeds = {role: derive_seed(args.seed, role) for role in SEED_ROLES}
    repository_root = find_repo_root(Path(__file__))
    git = get_git_metadata(repository_root)
    logger.info(f"Test case 2, double knock-out put, mode {args.mode}")
    logger.info(f"  Run directory: {out_dir.resolve()}")
    logger.info(f"  Log file (follow in real time): tail -f {log_path}")
    logger.info(f"  Command: {' '.join([sys.executable] + sys.argv)}")
    logger.info(f"  Host: {socket.gethostname()}")
    logger.info(f"  Python: {sys.version.split()[0]}  PyTorch: {torch.__version__}  NumPy: {np.__version__}")
    logger.info(f"  CUDA available: {torch.cuda.is_available()}  CUDA version: {torch.version.cuda}  "
                f"(this script runs on the CPU)")
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        logger.info(f"  GPU (unused): {properties.name}, {properties.total_memory / 2**30:.1f} GiB")
    logger.info(f"  Torch threads: {torch.get_num_threads()} (--num-threads={args.num_threads}, "
                f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')})")
    if args.num_threads is None:
        logger.warning("  --num-threads not given: runs of one comparison must share the thread count "
                       "(float32 reductions depend on it).")
    logger.info(f"  Default dtype: {torch.get_default_dtype()}")
    logger.info(f"  Git: {git}")
    logger.info(f"  Contract: K={contract.strike}, B_d={contract.lower_barrier}, B_u={contract.upper_barrier}, "
                f"r={contract.rate}, sigma={contract.volatility}, T={contract.maturity}; Delta_d={contract.lower_jump:g}, "
                f"Delta_u={contract.upper_jump:g}")
    if args.mode == "E":
        logger.info(f"  Estimator: Phi = E_d + E_u + h + d Psi, l1 space-time cutoffs r_i = |s - B_i| + tau, "
                    f"delta0={args.delta0:g}, delta1={delta1:g}; h with chi_i(s, T); split profile with "
                    f"comparison volatility sigma={contract.volatility}; residual by autograd on the whole Phi")
    else:
        logger.info(f"  Estimator: Phi = Psi (no distance factor, no extension); penalty weights {penalty_weights}, "
                    f"{args.penalty_boundary_points} points per face and per batch, log-uniform fraction "
                    f"{args.penalty_log_uniform_fraction:g}, smallest distance on the lid "
                    f"{args.penalty_smallest_distance_to_corner:g}, smallest tau on the faces "
                    f"{args.penalty_smallest_time_to_maturity:g}")
    number_per_corner = collocation_sampling.number_of_points_per_corner(args.n_f)
    fraction = collocation_sampling.effective_fraction_per_corner(args.n_f)
    logger.info(f"  Collocation: {args.n_f} points per batch, {args.n_f - 2 * number_per_corner} uniform on "
                f"(B_d, B_u) x {{{args.smallest_time_to_maturity:g} <= tau <= {contract.maturity:g}}} and "
                f"{number_per_corner} on each l1 corner triangle |s - B_i| + tau <= {args.corner_triangle_size:g} "
                f"(tau >= tau_min); weights u/m = {1.0 / (1.0 - 2.0 * fraction):.6g} outside the triangles, "
                f"{collocation_sampling.weight_inside_a_triangle(fraction):.6e} inside")
    logger.info(f"  Optimiser: Adam, learning rate 0.01, decay 0.85 every 2000 iterations up to 10000 then every 5000; "
                f"{args.iters} iterations; validation every {args.validation_every} on {args.validation_set_size} "
                f"fixed points (restored state: minimum validation loss)")
    logger.info(f"  Evaluation: dko_put (n_max={REFERENCE_NUMBER_OF_IMAGES}) on {EVALUATION_PRICE_POINTS} uniform "
                f"prices of [B_d, B_u] at tau in {[f'{x:.3g}' for x in EVALUATION_TIME_TO_MATURITY_LEVELS]}, corner "
                f"window {args.corner_window:g}")
    logger.info(f"  Master seed: {args.seed}; derived seeds: {seeds}")
    logger.info(f"  All arguments: {vars(args)}")

    model = build_model(args.mode, contract, args.delta0, delta1, seeds["model_initialisation"]).to(DEVICE)
    number_of_parameters = sum(p.numel() for p in model.parameters())
    logger.info(f"  Model: ETCNN with ResNet backbone, {number_of_parameters} trained parameters")

    metadata = {
        "mode": args.mode, "seed": args.seed, "derived_seeds": seeds, "command": " ".join(sys.argv),
        "host": socket.gethostname(), "python": sys.version.split()[0], "torch": str(torch.__version__), "git": git,
        "contract": {"K": contract.strike, "lower_barrier": contract.lower_barrier,
                     "upper_barrier": contract.upper_barrier, "r": contract.rate, "sigma": contract.volatility,
                     "T": contract.maturity},
        "hyperparameters": {**{k: v for k, v in vars(args).items() if k not in ("replot", "aggregate")},
                            "delta1_resolved": delta1, "number_of_parameters": number_of_parameters},
    }
    with open(out_dir / "metadata.yaml", "w") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False)

    validation_generator = torch.Generator().manual_seed(seeds["validation_set"])
    validation_s, validation_t, validation_weights, _ = collocation_sampling.sample_mixture(
        args.validation_set_size, validation_generator, torch.get_default_dtype())
    validation_set = {"s": validation_s, "t": validation_t, "weights": validation_weights}
    boundary_validation_set = None
    if boundary_sampling is not None:
        boundary_validation_set = boundary_sampling.sample(
            DEFAULT_BOUNDARY_VALIDATION_POINTS_PER_FACE,
            torch.Generator().manual_seed(seeds["boundary_validation_set"]), torch.get_default_dtype())

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    collocation_generator = torch.Generator().manual_seed(seeds["collocation_sampler"])
    boundary_generator = (torch.Generator().manual_seed(seeds["boundary_sampler"])
                          if boundary_sampling is not None else None)
    history = {"iter": [], "loss": [], "grad_norm": [], "lr": [], "interior": [], "terminal": [], "lower_face": [],
               "upper_face": [], "validation_iter": [], "validation_total": [], "validation_interior": [],
               "validation_terminal": [], "validation_lower_face": [], "validation_upper_face": [],
               "validation_elapsed_seconds": []}
    best = {"validation_loss": float("inf"), "iteration": 0, "model_state": None}
    start_iteration = 1
    checkpoint_path = out_dir / "checkpoint.pt"
    if args.resume and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        _restore_rng_state(payload["rng_state"])
        collocation_generator.set_state(payload["collocation_generator_state"])
        if boundary_generator is not None:
            boundary_generator.set_state(payload["boundary_generator_state"])
        history, best = payload["history"], payload["best"]
        start_iteration = payload["iteration"] + 1
        logger.info(f"  Resumed from {checkpoint_path.resolve()} at iteration {payload['iteration']}")

    log_every = args.log_every or adaptive_log_every(args.iters)
    elapsed_before = history["validation_elapsed_seconds"][-1] if history["validation_elapsed_seconds"] else 0.0
    dtype = torch.get_default_dtype()
    start = time.time()
    model.train()
    for iteration in range(start_iteration, args.iters + 1):
        optimizer.zero_grad()
        s, t, weights, batch_statistics = collocation_sampling.sample_mixture(args.n_f, collocation_generator, dtype)
        loss_interior = interior_loss(model, s, t, weights, contract)
        loss = loss_interior
        if boundary_sampling is not None:
            batch = boundary_sampling.sample(args.penalty_boundary_points, boundary_generator, dtype)
            terminal, lower, upper = boundary_penalties(model, batch, contract)
            loss = (loss + penalty_weights["terminal"] * terminal + penalty_weights["lower_face"] * lower
                    + penalty_weights["upper_face"] * upper)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {float(loss)} at iteration {iteration}")
        loss.backward()
        gradient_norm = math.sqrt(sum(float(p.grad.detach().norm() ** 2) for p in model.parameters()
                                      if p.grad is not None))
        optimizer.step()
        scheduler.step()

        if iteration % log_every == 0 or iteration == 1:
            history["iter"].append(iteration)
            history["loss"].append(float(loss.detach()))
            history["grad_norm"].append(gradient_norm)
            history["lr"].append(optimizer.param_groups[0]["lr"])
            history["interior"].append(float(loss_interior.detach()))
            if boundary_sampling is not None:
                history["terminal"].append(float(terminal.detach()))
                history["lower_face"].append(float(lower.detach()))
                history["upper_face"].append(float(upper.detach()))
            penalty_message = (f"  (interior {float(loss_interior):.4e}, lid {float(terminal):.4e}, lower face "
                               f"{float(lower):.4e}, upper face {float(upper):.4e})" if boundary_sampling is not None
                               else "")
            logger.info(f"iteration {iteration:>6d}/{args.iters}  loss={float(loss):.6e}{penalty_message}  "
                        f"|grad|={gradient_norm:.3e}  lr={optimizer.param_groups[0]['lr']:.6f}  "
                        f"redraws={batch_statistics['number_of_maturity_rounding_redraws']}  "
                        f"({time.time() - start:.1f} s)")

        if iteration % args.validation_every == 0 or iteration == args.iters:
            losses = validation_losses(model, validation_set, boundary_validation_set, contract, penalty_weights)
            history["validation_iter"].append(iteration)
            history["validation_total"].append(losses["total"])
            history["validation_interior"].append(losses["interior"])
            for key in ("terminal", "lower_face", "upper_face"):
                if key in losses:
                    history[f"validation_{key}"].append(losses[key])
            history["validation_elapsed_seconds"].append(elapsed_before + time.time() - start)
            improved = losses["total"] < best["validation_loss"]
            if improved:
                best = {"validation_loss": losses["total"], "iteration": iteration,
                        "model_state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            logger.info(f"iteration {iteration:>6d}  validation loss={losses['total']:.6e}  {losses}"
                        f"{'  (new best state)' if improved else ''}  best={best['validation_loss']:.6e}"
                        f"@{best['iteration']}")

        if args.checkpoint_every > 0 and (iteration % args.checkpoint_every == 0 or iteration == args.iters):
            save_checkpoint(checkpoint_path, iteration, model, optimizer, scheduler, history, best,
                            collocation_generator, boundary_generator)

    wall_clock = time.time() - start
    iterations_done = args.iters - start_iteration + 1
    torch.save(model.state_dict(), out_dir / "models" / "model_last.pt")
    logger.info(f"last state saved -> {(out_dir / 'models' / 'model_last.pt').resolve()}")
    model.load_state_dict(best["model_state"])
    torch.save(model.state_dict(), out_dir / "models" / "model_best.pt")
    logger.info(f"restored the best state (validation loss {best['validation_loss']:.6e} at iteration "
                f"{best['iteration']}) -> {(out_dir / 'models' / 'model_best.pt').resolve()}")
    logger.info(f"wall-clock training time {wall_clock:.1f} s over {iterations_done} iterations, "
                f"{wall_clock / max(iterations_done, 1):.4f} s per iteration")

    evaluation = evaluate_against_reference(model, contract, args.corner_window)
    np.savez(out_dir / "evaluation.npz", **evaluation.pop("arrays"))
    for row in evaluation["per_level"]:
        logger.info(f"  tau={row['time_to_maturity']:.3g}: relative L2 {row['relative_l2_price_error']:.4e}, max "
                    f"{row['max_abs_price_error']:.4e} (lower window {row['max_abs_price_error_lower_corner_window']:.4e}, "
                    f"upper window {row['max_abs_price_error_upper_corner_window']:.4e}, outside "
                    f"{row['max_abs_price_error_outside_corner_windows']:.4e}); |Phi| on the faces "
                    f"{row['max_abs_value_on_lower_face']:.3e}, {row['max_abs_value_on_upper_face']:.3e}")
    summary = {"mode": args.mode, "seed": args.seed, "iterations": args.iters,
               "best_validation_loss": best["validation_loss"], "best_iteration": best["iteration"],
               "wall_clock_seconds": wall_clock, "seconds_per_iteration": wall_clock / max(iterations_done, 1),
               "number_of_parameters": number_of_parameters, "evaluation": evaluation}
    with open(out_dir / "summary.yaml", "w") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    with open(out_dir / "history.yaml", "w") as handle:
        yaml.safe_dump(history, handle, sort_keys=False)
    logger.info(f"summary -> {(out_dir / 'summary.yaml').resolve()}")
    replot_run(out_dir)


if __name__ == "__main__":
    main()
