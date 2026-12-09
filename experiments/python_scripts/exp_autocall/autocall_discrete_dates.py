r"""Test case 3: autocall observed at discrete dates, sequential training (one network per observation
interval, trained backwards in time).

Contract (default): S_0 = A = 1, dates t_i = 1/3, 2/3, 1, coupons c_i = 0.05, 0.10, 0.15, protection P = 0.6
observed at maturity only, r = 0.03, sigma = 0.3. Price range truncated to [s_min, s_max] = [0.1, 2.5] with the
far-field data psi(s_min, t) = s_min and psi(s_max, t) = (1 + c_i) exp(-r (t_i - t)).

Sequential construction: interval N is trained first, with the datum g_N. For i < N the datum at t_i is
g_i = 1 + c_i on s >= A and F_i = Phi_(i+1)(., t_i) on s < A, where F_i is a cubic-spline table (4001 nodes on
[s_min, s_max]) of the trained, frozen network of the next interval
(:class:`~learning_option_pricing.pricing.autocall.FrozenContinuationSpline`).

Modes (:class:`~learning_option_pricing.pricing.autocall.AutocallIntervalTrialSolution`):
- enrichment:      Phi_i = U_i + E_i + h_i + l_i + d_i Psi_i, E_i = sum_J chi_J Delta_J (1 + erf xi_J)/2;
- learned_profile: same, with (1 + erf)/2 replaced by Lambda_theta' = (1 + tanh)/2 + sech g_theta' (trained jointly);
- penalty:         Phi_i = Psi_i, terminal and lateral conditions as weighted penalties.

Collocation: uniform on [s_min, s_max] x {tau_min <= t_i - t <= t_i - t_(i-1)} plus one two-sided l1 triangle
|s - J| + tau <= delta_T per jump J, importance weights u/m; Adam (learning rate 0.01, decay 0.85 every 2000
iterations up to 10000, then every 5000), as test case 2; restored state chosen on a fixed validation set. After
each interval: test against the reference (closed form on Q_N; exact Gaussian convolution in time and
Gauss-Legendre quadrature on earlier intervals, :mod:`learning_option_pricing.pricing.autocall_reference`) on the
levels tau_k = 10^(-6 + k/2) < t_i - t_(i-1) and tau = t_i - t_(i-1).

Usage:
    python3 experiments/python_scripts/exp_autocall/autocall_discrete_dates.py --mode enrichment --seed 0 --num-threads 4

    Smoke test:
    python3 experiments/python_scripts/exp_autocall/autocall_discrete_dates.py --mode learned_profile --debug --iters 100

    Resume an interrupted run (finished intervals are loaded, the current one restarts from its checkpoint):
    python3 experiments/python_scripts/exp_autocall/autocall_discrete_dates.py --mode enrichment --out-dir <run_dir> --resume

    Figures of one run from its saved artefacts (no training, no recomputation):
    python3 experiments/python_scripts/exp_autocall/autocall_discrete_dates.py --replot data/autocall_discrete_dates/<run_dir>

    Comparison of several runs from their saved summaries:
    python3 experiments/python_scripts/exp_autocall/autocall_discrete_dates.py --aggregate <run_dir> <run_dir> ...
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

from learning_option_pricing.models.resnet import ResNet  # noqa: E402
from learning_option_pricing.pricing.autocall import (  # noqa: E402
    EVALUATION_PRICE_RANGE,
    AutocallContract,
    AutocallIntervalTrialSolution,
    AutocallPenaltySampling,
    FrozenContinuationSpline,
    JumpTriangleMixtureSampling,
    TruncatedPriceRange,
    WholeLineSimilarityProfile,
    black_scholes_residual,
    far_field_data,
    penalty_terms,
    price_slice_masks,
    price_slices,
    profile_distance_to_error_function,
    whole_line_error_function_profile,
)
from learning_option_pricing.pricing.autocall_reference import (  # noqa: E402
    AutocallReferencePricer,
    monte_carlo_autocall_price,
)
from learning_option_pricing.utils.figure_layout import finalize_figure  # noqa: E402
from learning_option_pricing.utils.run_context import (  # noqa: E402
    find_repo_root,
    get_git_metadata,
    script_data_dir,
)


logger = logging.getLogger("autocall_discrete_dates")

#: Below this many iterations per interval a run must carry --debug (smoke-test guard).
SMOKE_TEST_ITERS_THRESHOLD = 1000

MODES = AutocallIntervalTrialSolution.MODES
DEFAULT_OBSERVATION_DATES = (1.0 / 3.0, 2.0 / 3.0, 1.0)
DEFAULT_COUPONS = (0.05, 0.10, 0.15)
DEFAULT_RECALL_LEVEL = 1.0
DEFAULT_PROTECTION_LEVEL = 0.6
DEFAULT_R = 0.03
DEFAULT_SIGMA = 0.3
DEFAULT_S_MIN = 0.1
DEFAULT_S_MAX = 2.5
DEFAULT_DELTA0 = 0.05
DEFAULT_DELTA1 = 0.15
DEFAULT_SMALLEST_TIME_TO_DATE = 1e-6
DEFAULT_TRIANGLE_SIZE = 0.1
DEFAULT_FRACTION_PER_JUMP = 0.25
DEFAULT_VALIDATION_SET_SIZE = 65_536
DEFAULT_BOUNDARY_VALIDATION_POINTS = 8192
VALIDATION_CHUNK_SIZE = 8192
CONTINUATION_TABLE_NODES = 4001
MONTE_CARLO_PATHS = 2_000_000
#: Evaluation grid: uniform prices of [EVALUATION_S_MIN, EVALUATION_S_MAX] and points clustered at each jump.
EVALUATION_S_MIN, EVALUATION_S_MAX = EVALUATION_PRICE_RANGE
EVALUATION_PRICE_POINTS = 401
SIMILARITY_POINTS_PER_SIDE = 50
SIMILARITY_VARIABLE_MAX = 5.0
EVALUATION_JUMP_WINDOW = 0.1
LEVELS_SHOWN_IN_FIGURES = (1e-6, 1e-4, 1e-2)

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------------------------------
# Seeds, random-number-generator state, schedule
# ---------------------------------------------------------------------------------------------------

SEED_ROLES = ("model_initialisation", "similarity_profile_initialisation", "collocation_sampler", "boundary_sampler",
              "validation_set", "boundary_validation_set")


def derive_seed(master_seed: int, role: str) -> int:
    """Per-role seed: stable blake2b hash of ``"<master_seed>:<role>"``. The role tag (with the interval index) is
    the only decorrelation key, so the three modes share initialisation, batches and validation sets at one seed."""
    digest = hashlib.blake2b(f"{master_seed}:{role}".encode(), digest_size=8).hexdigest()
    return int(digest, 16) % (2**31 - 1)


def derived_seeds(master_seed: int, number_of_intervals: int) -> dict:
    return {f"interval_{i}": {role: derive_seed(master_seed, f"{role}:interval{i}") for role in SEED_ROLES}
            for i in range(1, number_of_intervals + 1)}


def _capture_rng_state() -> dict:
    return {"torch_cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "python_random": random.getstate()}


def _restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8))
    np.random.set_state(state["numpy"])
    random.setstate(state["python_random"])


def learning_rate_factor(step: int) -> float:
    """Decay 0.85 every 2000 iterations up to 10000, then every 5000 (schedule of test cases 1 and 2)."""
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
# Configuration helpers
# ---------------------------------------------------------------------------------------------------

def contract_from_values(values: dict) -> AutocallContract:
    return AutocallContract(tuple(values["observation_dates"]), tuple(values["coupons"]), values["recall_level"],
                            values["protection_level"], values["r"], values["sigma"], values.get("initial_spot", 1.0))


def contract_values(contract: AutocallContract) -> dict:
    return {"observation_dates": list(contract.observation_dates), "coupons": list(contract.coupons),
            "recall_level": contract.recall_level, "protection_level": contract.protection_level,
            "r": contract.rate, "sigma": contract.volatility, "initial_spot": contract.initial_spot}


def build_interval_model(contract: AutocallContract, interval: int, mode: str, price_range: TruncatedPriceRange,
                         hyperparameters: dict, seeds: dict, continuation: FrozenContinuationSpline | None
                         ) -> AutocallIntervalTrialSolution:
    """The trial solution of ``interval``. The backbone is drawn first from the model seed in every mode, so that
    Psi_i is initialised identically in the three modes at one master seed."""
    torch.manual_seed(seeds["model_initialisation"])
    backbone = ResNet()
    profile = (WholeLineSimilarityProfile(hyperparameters["profile_hidden_width"],
                                          hyperparameters["profile_hidden_depth"],
                                          seeds["similarity_profile_initialisation"])
               if mode == "learned_profile" else None)
    return AutocallIntervalTrialSolution(contract, interval, mode, price_range, backbone, hyperparameters["delta0"],
                                         hyperparameters["delta1"], continuation=continuation,
                                         similarity_profile=profile)


def continuation_table(model: AutocallIntervalTrialSolution, price_range: TruncatedPriceRange
                       ) -> tuple[np.ndarray, np.ndarray]:
    r"""Nodes and values of :math:`F = \Phi_{i}(\cdot, t_{i-1})`, the start slice of a trained interval."""
    dtype = torch.get_default_dtype()
    nodes = np.linspace(price_range.lower, price_range.upper, CONTINUATION_TABLE_NODES)
    s = torch.from_numpy(nodes).to(dtype)
    start = model.contract.interval_start(model.interval)
    model.eval()
    with torch.no_grad():
        values = model(s, torch.full_like(s, start)).to(torch.float64).numpy()
    return nodes, values


# ---------------------------------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------------------------------

def interior_loss(model: AutocallIntervalTrialSolution, s: torch.Tensor, t: torch.Tensor,
                  weights: torch.Tensor) -> torch.Tensor:
    residual = black_scholes_residual(model, s, t)
    return torch.mean(weights.to(residual.dtype) * residual**2)


def total_penalty(terms: dict, weights: dict) -> torch.Tensor:
    return (weights["terminal"] * terms["terminal"] + weights["lateral"] * (terms["lower_face"] + terms["upper_face"]))


def validation_losses(model: AutocallIntervalTrialSolution, validation_set: dict, boundary_validation_set: dict | None,
                      penalty_weights: dict) -> dict:
    size = validation_set["s"].numel()
    interior = 0.0
    for start in range(0, size, VALIDATION_CHUNK_SIZE):
        chunk = slice(start, start + VALIDATION_CHUNK_SIZE)
        interior += float(interior_loss(model, validation_set["s"][chunk], validation_set["t"][chunk],
                                        validation_set["weights"][chunk]).detach())
    interior /= size // VALIDATION_CHUNK_SIZE
    result = {"interior": interior, "total": interior}
    if boundary_validation_set is not None:
        with torch.no_grad():
            terms = {k: float(v) for k, v in penalty_terms(model, boundary_validation_set).items()}
        result.update(terms)
        result["total"] = interior + penalty_weights["terminal"] * terms["terminal"] + penalty_weights["lateral"] * (
            terms["lower_face"] + terms["upper_face"])
    return result


# ---------------------------------------------------------------------------------------------------
# Evaluation against the reference
# ---------------------------------------------------------------------------------------------------

def evaluation_levels(contract: AutocallContract, interval: int) -> np.ndarray:
    length = contract.interval_length(interval)
    levels = [10.0 ** (-6.0 + k / 2.0) for k in range(20) if 10.0 ** (-6.0 + k / 2.0) < length * (1.0 - 1e-9)]
    return np.asarray(levels + [length])


def level_price_grid(contract: AutocallContract, interval: int, time_to_date: float) -> np.ndarray:
    r"""Sorted float64 grid: :data:`EVALUATION_PRICE_POINTS` uniform prices of the evaluation range and, on each side of
    each jump :math:`J`, :data:`SIMILARITY_POINTS_PER_SIDE` points uniform in :math:`\xi\in(0,\xi_{\max}]`,
    :math:`s = J e^{\pm\xi\sigma\sqrt{2\tau}}`, :math:`\xi_{\max} = \min(5, \xi` at the end of the range on that side).
    The clustered points resolve the layer of width :math:`\sigma J\sqrt{2\tau}` at small :math:`\tau`."""
    scale = contract.volatility * math.sqrt(2.0 * time_to_date)
    points = [np.linspace(EVALUATION_S_MIN, EVALUATION_S_MAX, EVALUATION_PRICE_POINTS)]
    fraction = np.arange(1, SIMILARITY_POINTS_PER_SIDE + 1) / SIMILARITY_POINTS_PER_SIDE
    for location in contract.jump_locations(interval):
        above = min(SIMILARITY_VARIABLE_MAX, math.log(EVALUATION_S_MAX / location) / scale)
        below = min(SIMILARITY_VARIABLE_MAX, math.log(location / EVALUATION_S_MIN) / scale)
        points.append(location * np.exp(fraction * above * scale))
        points.append(location * np.exp(-fraction * below * scale))
    return np.sort(np.concatenate(points))


def region_error_metrics(s: np.ndarray, learned: np.ndarray, reference: np.ndarray, masks: dict) -> dict:
    r"""Per level :math:`k` and region :math:`R`: :math:`\|e\|_{L^2(R_k)}` (trapezoidal), its relative value
    :math:`\|e\|/\|V\|`, :math:`\max|e|`; pooled: :math:`(|K_R|^{-1}\sum_k\int_{R_k}e^2)^{1/2}`, the relative
    :math:`(\sum_k\int e^2/\sum_k\int V^2)^{1/2}` and :math:`\max_R|e|`, with :math:`e = \Phi - V`."""
    error = learned - reference
    pooled, per_level = {}, [dict() for _ in range(s.shape[0])]
    for name, mask in masks.items():
        error_integrals, reference_integrals, maxima = [], [], []
        for level in range(s.shape[0]):
            row = mask[level]
            if not row.any():
                per_level[level][name] = None
                continue
            squared_error = float(np.trapezoid(error[level, row] ** 2, s[level, row])) if row.sum() > 1 else 0.0
            squared_reference = float(np.trapezoid(reference[level, row] ** 2, s[level, row])) if row.sum() > 1 else 0.0
            maximum = float(np.abs(error[level, row]).max())
            error_integrals.append(squared_error)
            reference_integrals.append(squared_reference)
            maxima.append(maximum)
            per_level[level][name] = {
                "number_of_points": int(row.sum()), "l2_error": math.sqrt(squared_error),
                "relative_l2_error": math.sqrt(squared_error / squared_reference) if squared_reference > 0 else None,
                "max_abs_error": maximum}
        pooled[name] = {
            "number_of_levels": len(maxima),
            "l2_error": math.sqrt(sum(error_integrals) / len(error_integrals)) if error_integrals else None,
            "relative_l2_error": (math.sqrt(sum(error_integrals) / sum(reference_integrals))
                                  if sum(reference_integrals) > 0 else None),
            "max_abs_error": max(maxima) if maxima else None}
    return {"pooled": pooled, "per_level": per_level}


#: Evaluated quantities and the keys of their arrays in evaluation.npz (learned, reference).
QUANTITY_ARRAY_KEYS = {"price": ("learned", "reference"), "delta": ("learned_delta", "reference_delta"),
                       "gamma": ("learned_gamma", "reference_gamma")}


def evaluation_region_masks(arrays: dict, contract: AutocallContract, interval: int) -> dict:
    """Regions of the evaluation: whole range, jump windows |s - J| + tau <= 0.1 and their complement, and the price
    slices of :func:`~learning_option_pricing.pricing.autocall.price_slices` (one boolean row per level)."""
    s = arrays["s_grid"]
    tau = arrays["time_to_date_effective"][:, None]
    window = np.zeros_like(s, dtype=bool)
    for location in contract.jump_locations(interval):
        window |= np.abs(s - location) + tau <= EVALUATION_JUMP_WINDOW
    masks = {"whole_range": np.ones_like(window), "jump_windows": window, "outside_jump_windows": ~window}
    masks.update(price_slice_masks(s, contract))
    return masks


def quantity_error_metrics(arrays: dict, contract: AutocallContract, interval: int, quantity: str) -> dict:
    """Metrics of one quantity (price, delta or gamma) of one interval, from its saved evaluation arrays only (used
    again by --replot / --aggregate): per level and pooled over the levels, on every region of
    :func:`evaluation_region_masks`, and on the start slice tau = t_i - t_(i-1)."""
    learned_key, reference_key = QUANTITY_ARRAY_KEYS[quantity]
    s, learned, reference = arrays["s_grid"], arrays[learned_key], arrays[reference_key]
    masks = evaluation_region_masks(arrays, contract, interval)
    metrics = region_error_metrics(s, learned, reference, masks)
    for level, row in enumerate(metrics["per_level"]):
        row["time_to_date"] = float(arrays["time_to_date_levels"][level])
        row["time_to_date_effective"] = float(arrays["time_to_date_effective"][level])
    start = -1  # the last level is tau = t_i - t_(i-1), the start slice of the interval
    metrics["start_slice"] = {
        "time_to_date": float(arrays["time_to_date_levels"][start]),
        "max_abs_error": float(np.abs(learned[start] - reference[start]).max()),
        "relative_l2_error": metrics["per_level"][start]["whole_range"]["relative_l2_error"],
        "max_abs_error_by_slice": {name: metrics["per_level"][start][name]["max_abs_error"]
                                   for name, _, _ in price_slices(contract)}}
    if quantity == "price":  # V > 0 on the range; the Greeks may vanish, so no pointwise relative error for them
        relative = np.abs(learned[start] - reference[start]) / np.abs(reference[start])
        metrics["start_slice"]["max_relative_error"] = float(relative.max())
        metrics["start_slice"]["price_at_max_relative_error"] = float(s[start][int(np.argmax(relative))])
    return metrics


def trial_solution_greeks(model: AutocallIntervalTrialSolution, s: torch.Tensor, t: torch.Tensor
                          ) -> tuple[np.ndarray, np.ndarray]:
    """(d_s Phi, d_ss Phi) by automatic differentiation of the whole trial solution, in the training dtype."""
    s = s.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        value = model(s, t.detach())
        (delta,) = torch.autograd.grad(value.sum(), s, create_graph=True)
        (gamma,) = torch.autograd.grad(delta.sum(), s)
    return delta.detach().to(torch.float64).numpy(), gamma.detach().to(torch.float64).numpy()


def evaluate_interval(model: AutocallIntervalTrialSolution, pricer: AutocallReferencePricer,
                      continuation: FrozenContinuationSpline | None) -> dict:
    """Price errors of one trained interval against the reference, the jump and slope of its datum against the
    exact ones (i < N), the violations of its constraints and, in mode learned_profile, the learned profile."""
    contract, interval = model.contract, model.interval
    dtype = torch.get_default_dtype()
    date = contract.interval_end(interval)
    length = contract.interval_length(interval)
    levels = evaluation_levels(contract, interval)
    grids = [level_price_grid(contract, interval, tau) for tau in levels]
    s_seen = np.empty((levels.size, grids[0].size))
    learned, reference = np.empty_like(s_seen), np.empty_like(s_seen)
    learned_delta, learned_gamma = np.empty_like(s_seen), np.empty_like(s_seen)
    reference_delta, reference_gamma = np.empty_like(s_seen), np.empty_like(s_seen)
    tau_effective = np.empty(levels.size)
    model.eval()
    for index, tau in enumerate(levels):
        s_model = torch.from_numpy(grids[index]).to(dtype)
        t_model = torch.full_like(s_model, date - tau)
        # The time the model sees, rounded to the training dtype; capped at the interval length (the start
        # date rounds to a value at most one unit in the last place away, measured below).
        tau_effective[index] = min(date - float(t_model[0].to(torch.float64)), length)
        s_seen[index] = s_model.to(torch.float64).numpy()
        with torch.no_grad():
            learned[index] = model(s_model, t_model).to(torch.float64).numpy()
        learned_delta[index], learned_gamma[index] = trial_solution_greeks(model, s_model, t_model)
        reference[index], reference_delta[index], reference_gamma[index] = pricer.price_and_greeks_on_interval(
            interval, s_seen[index], tau_effective[index])
    rounding = float(np.max(np.abs(tau_effective - levels)))
    arrays = {"s_grid": s_seen, "time_to_date_levels": levels, "time_to_date_effective": tau_effective,
              "learned": learned, "reference": reference, "learned_delta": learned_delta,
              "reference_delta": reference_delta, "learned_gamma": learned_gamma, "reference_gamma": reference_gamma}
    metrics = {quantity: quantity_error_metrics(arrays, contract, interval, quantity) for quantity in QUANTITY_ARRAY_KEYS}
    metrics["largest_time_rounding"] = rounding

    # Constraint violations on deterministic grids.
    s_terminal = torch.linspace(model.price_range.lower, model.price_range.upper, 20001, dtype=torch.float64).to(dtype)
    t_lateral = torch.linspace(contract.interval_start(interval), date, 2001, dtype=torch.float64).to(dtype)
    with torch.no_grad():
        terminal = (model(s_terminal, torch.full_like(s_terminal, date)) - model.terminal_datum(s_terminal)).abs()
        upper_datum, lower_datum = far_field_data(contract, interval, date - t_lateral)
        lower = (model(torch.full_like(t_lateral, model.price_range.lower), t_lateral)
                 - lower_datum(model.price_range.lower)).abs()
        upper = (model(torch.full_like(t_lateral, model.price_range.upper), t_lateral) - upper_datum).abs()
    metrics["constraint_violation"] = {"terminal_max_abs": float(terminal.max()),
                                       "lower_face_max_abs": float(lower.max()),
                                       "upper_face_max_abs": float(upper.max())}
    # Far-field data against the reference (truncation of the price range, measured).
    lateral_tau = np.linspace(0.0, length, 201)
    metrics["far_field_datum_error"] = {
        "lower_face_max_abs": float(max(abs(pricer.price_on_interval(interval, np.array([model.price_range.lower]), x)[0]
                                            - model.price_range.lower) for x in lateral_tau)),
        "upper_face_max_abs": float(max(abs(pricer.price_on_interval(interval, np.array([model.price_range.upper]), x)[0]
                                            - (1.0 + contract.coupon(interval)) * math.exp(-contract.rate * x))
                                        for x in lateral_tau))}
    # Datum of the interval (i < N): continuation table against the exact continuation value.
    if continuation is not None:
        exact_on_nodes = pricer.continuation_value(interval, continuation.nodes)
        below = continuation.nodes < contract.recall_level
        step = 1e-5
        exact_slope = float((pricer.continuation_value(interval, np.array([contract.recall_level + step]))[0]
                             - pricer.continuation_value(interval, np.array([contract.recall_level - step]))[0])
                            / (2.0 * step))
        exact_value = float(pricer.continuation_value(interval, np.array([contract.recall_level]))[0])
        tabulated_value = float(continuation(torch.tensor([contract.recall_level], dtype=torch.float64))[0])
        point = torch.tensor([contract.recall_level], dtype=torch.float64, requires_grad=True)
        (tabulated_slope,) = torch.autograd.grad(continuation(point).sum(), point)
        metrics["datum"] = {
            "continuation_max_abs_error_below_recall_level": float(
                np.abs(continuation.values[below] - exact_on_nodes[below]).max()),
            "jump_learned": 1.0 + contract.coupon(interval) - tabulated_value,
            "jump_exact": 1.0 + contract.coupon(interval) - exact_value,
            "slope_at_recall_level_learned": float(tabulated_slope[0]),
            "slope_at_recall_level_exact": exact_slope}
    if model.mode == "learned_profile":
        xi = torch.linspace(-10.0, 10.0, 2001, dtype=torch.float64)
        with torch.no_grad():
            profile_values = model.similarity_profile(xi.to(dtype)).to(torch.float64)
        arrays["profile_xi"] = xi.numpy()
        arrays["profile_learned"] = profile_values.numpy()
        arrays["profile_exact"] = whole_line_error_function_profile(xi).numpy()
        metrics["learned_profile"] = profile_distance_to_error_function(model.similarity_profile)
    model.train()
    return {"metrics": metrics, "arrays": arrays}


# ---------------------------------------------------------------------------------------------------
# Training of one interval
# ---------------------------------------------------------------------------------------------------

def save_checkpoint(path: Path, iteration: int, model, optimizer, scheduler, history: dict, best: dict,
                    collocation_generator: torch.Generator, boundary_generator: torch.Generator | None,
                    interval: int) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"iteration": iteration, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "history": history, "best": best,
                "rng_state": _capture_rng_state(), "collocation_generator_state": collocation_generator.get_state(),
                "boundary_generator_state": None if boundary_generator is None else boundary_generator.get_state()},
               temporary)
    temporary.replace(path)
    logger.info(f"[interval {interval}] checkpoint saved at iteration {iteration} -> {path.resolve()}")


def train_interval(model: AutocallIntervalTrialSolution, interval_dir: Path, hyperparameters: dict, seeds: dict,
                   resume: bool) -> dict:
    """Train one interval, restore the state of minimum validation loss, save it; return the training summary."""
    contract, interval, mode = model.contract, model.interval, model.mode
    dtype = torch.get_default_dtype()
    date, length = contract.interval_end(interval), contract.interval_length(interval)
    iterations = hyperparameters["iters"]
    collocation = JumpTriangleMixtureSampling(
        model.price_range, date, length, hyperparameters["smallest_time_to_date"], contract.jump_locations(interval),
        hyperparameters["triangle_size"], hyperparameters["fraction_per_jump"])
    boundary = (AutocallPenaltySampling(model.price_range, contract.interval_start(interval), date,
                                        contract.jump_locations(interval), hyperparameters["penalty_window"],
                                        hyperparameters["penalty_smallest_distance"],
                                        hyperparameters["penalty_log_uniform_fraction"])
                if mode == "penalty" else None)
    penalty_weights = {"terminal": hyperparameters["penalty_terminal_weight"],
                       "lateral": hyperparameters["penalty_lateral_weight"]}
    per_jump = collocation.number_of_points_per_jump(hyperparameters["n_f"])
    effective_fraction = per_jump / hyperparameters["n_f"]
    inside_weight = 1.0 / ((1.0 - len(contract.jump_locations(interval)) * effective_fraction)
                           + effective_fraction * collocation.triangle_density() / collocation.uniform_density())
    logger.info(f"[interval {interval}] Q_{interval} = [{model.price_range.lower}, {model.price_range.upper}] x "
                f"({contract.interval_start(interval):.6g}, {date:.6g}); jumps "
                f"{[(round(j, 6), round(d, 6)) for j, d in model.jumps]} (location, Delta)"
                + ("" if model.continuation_slope_at_recall_level is None else
                   f"; F_i(A) = {model.continuation_at_recall_level:.6g}, kappa_i = "
                   f"{model.continuation_slope_at_recall_level:.6g}"))
    logger.info(f"[interval {interval}] collocation: {hyperparameters['n_f']} points per batch, "
                f"{hyperparameters['n_f'] - per_jump * len(contract.jump_locations(interval))} uniform, {per_jump} on "
                f"each triangle |s - J| + tau <= {hyperparameters['triangle_size']:g} (tau >= tau_min); importance "
                f"weights u/m = {1.0 / (1.0 - len(contract.jump_locations(interval)) * effective_fraction):.6g} outside "
                f"the triangles, {inside_weight:.6e} inside")
    number_of_parameters = sum(p.numel() for p in model.parameters())
    logger.info(f"[interval {interval}] model: {number_of_parameters} trained parameters (mode {mode}); seeds {seeds}")

    validation_generator = torch.Generator().manual_seed(seeds["validation_set"])
    validation_s, validation_t, validation_weights, _ = collocation.sample_mixture(
        hyperparameters["validation_set_size"], validation_generator, dtype)
    validation_set = {"s": validation_s, "t": validation_t, "weights": validation_weights}
    boundary_validation_set = (boundary.sample(DEFAULT_BOUNDARY_VALIDATION_POINTS,
                                               torch.Generator().manual_seed(seeds["boundary_validation_set"]), dtype)
                               if boundary is not None else None)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    collocation_generator = torch.Generator().manual_seed(seeds["collocation_sampler"])
    boundary_generator = torch.Generator().manual_seed(seeds["boundary_sampler"]) if boundary is not None else None
    history = {"iter": [], "loss": [], "grad_norm": [], "lr": [], "interior": [], "terminal": [], "lower_face": [],
               "upper_face": [], "validation_iter": [], "validation_total": [], "validation_interior": [],
               "validation_terminal": [], "validation_lower_face": [], "validation_upper_face": [],
               "validation_elapsed_seconds": []}
    best = {"validation_loss": float("inf"), "iteration": 0, "model_state": None}
    start_iteration = 1
    checkpoint_path = interval_dir / "checkpoint.pt"
    if resume and checkpoint_path.exists():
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
        logger.info(f"[interval {interval}] resumed from {checkpoint_path.resolve()} at iteration {payload['iteration']}")

    log_every = hyperparameters["log_every"] or adaptive_log_every(iterations)
    elapsed_before = history["validation_elapsed_seconds"][-1] if history["validation_elapsed_seconds"] else 0.0
    start = time.time()
    model.train()
    for iteration in range(start_iteration, iterations + 1):
        optimizer.zero_grad()
        s, t, weights, statistics = collocation.sample_mixture(hyperparameters["n_f"], collocation_generator, dtype)
        loss_interior = interior_loss(model, s, t, weights)
        loss = loss_interior
        terms = None
        if boundary is not None:
            terms = penalty_terms(model, boundary.sample(hyperparameters["penalty_points"], boundary_generator, dtype))
            loss = loss + total_penalty(terms, penalty_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"[interval {interval}] non-finite loss {float(loss)} at iteration {iteration}")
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
            message = ""
            if terms is not None:
                for key in ("terminal", "lower_face", "upper_face"):
                    history[key].append(float(terms[key].detach()))
                message = (f"  (interior {float(loss_interior):.4e}, terminal {float(terms['terminal']):.4e}, lower "
                           f"face {float(terms['lower_face']):.4e}, upper face {float(terms['upper_face']):.4e})")
            logger.info(f"[interval {interval}] iteration {iteration:>6d}/{iterations}  loss={float(loss):.6e}{message}  "
                        f"|grad|={gradient_norm:.3e}  lr={optimizer.param_groups[0]['lr']:.6f}  "
                        f"redraws={statistics['number_of_observation_date_rounding_redraws']}  "
                        f"({time.time() - start:.1f} s)")

        if iteration % hyperparameters["validation_every"] == 0 or iteration == iterations:
            losses = validation_losses(model, validation_set, boundary_validation_set, penalty_weights)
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
            logger.info(f"[interval {interval}] iteration {iteration:>6d}  validation loss={losses['total']:.6e}  "
                        f"{losses}{'  (new best state)' if improved else ''}  best={best['validation_loss']:.6e}"
                        f"@{best['iteration']}")

        if hyperparameters["checkpoint_every"] > 0 and (iteration % hyperparameters["checkpoint_every"] == 0
                                                        or iteration == iterations):
            save_checkpoint(checkpoint_path, iteration, model, optimizer, scheduler, history, best,
                            collocation_generator, boundary_generator, interval)

    wall_clock = time.time() - start
    iterations_done = iterations - start_iteration + 1
    torch.save(model.state_dict(), interval_dir / "model_last.pt")
    logger.info(f"[interval {interval}] last state saved -> {(interval_dir / 'model_last.pt').resolve()}")
    model.load_state_dict(best["model_state"])
    torch.save(model.state_dict(), interval_dir / "model_best.pt")
    logger.info(f"[interval {interval}] restored the best state (validation loss {best['validation_loss']:.6e} at "
                f"iteration {best['iteration']}) -> {(interval_dir / 'model_best.pt').resolve()}")
    logger.info(f"[interval {interval}] wall-clock training time {wall_clock:.1f} s over {iterations_done} iterations, "
                f"{wall_clock / max(iterations_done, 1):.4f} s per iteration")
    with open(interval_dir / "history.yaml", "w") as handle:
        yaml.safe_dump(history, handle, sort_keys=False)
    return {"best_validation_loss": best["validation_loss"], "best_iteration": best["iteration"],
            "iterations": iterations, "wall_clock_seconds": wall_clock,
            "seconds_per_iteration": wall_clock / max(iterations_done, 1),
            "number_of_parameters": number_of_parameters}


# ---------------------------------------------------------------------------------------------------
# Figures (built only from saved artefacts)
# ---------------------------------------------------------------------------------------------------

FORMULA_TEXT_MODE = {
    "enrichment": (r"Enrichment: $\Phi_i=U_i+E_i+h_i+\ell_i+d_i\Psi_i$, $E_i=\sum_J\chi_J\Delta_J\frac{1}{2}(1+\mathrm{erf}\,\xi_J)$, "
                   r"$\xi_J=\ln(s/J)/(\sigma\sqrt{2\tau})$, $\chi_J=\eta(|s-J|)\eta(\tau)$, $d_i=\tau(s-s_{\min})(s_{\max}-s)/(s_{\max}-s_{\min})$"),
    "learned_profile": (r"Learned profile: $E_i=\sum_J\chi_J\Delta_J\Lambda_{\theta'}(\xi_J)$, "
                        r"$\Lambda_{\theta'}=\frac{1}{2}(1+\tanh\xi)+\mathrm{sech}(\xi)\,g_{\theta'}(\xi)$, rest as enrichment"),
    "penalty": (r"Penalty: $\Phi_i=\Psi_i$, loss $=\overline{w(\mathcal{L}^{BS}\Phi_i)^2}+\lambda_T\overline{w(\Phi_i(s,t_i)-g_i)^2}"
                r"+\lambda_\ell(\overline{(\Phi_i(s_{\min},t)-\psi)^2}+\overline{(\Phi_i(s_{\max},t)-\psi)^2})$; "
                r"terminal and lateral conditions approximate"),
}
FORMULA_TEXT_COMMON = (
    r"$\tau=t_i-t$; $g_N=\min(s,P)+c_N\mathbf{1}_{s\geq A}+(1-P)\mathbf{1}_{s\geq P}$, $g_i=(1+c_i)\mathbf{1}_{s\geq A}"
    r"+F_i\mathbf{1}_{s<A}$, $F_i=\Phi_{i+1}(\cdot,t_i)$ (spline table); "
    r"$U_N=s-C(s;P,\tau)$, $U_i=-\kappa_iC(s;A,\tau)$, $\kappa_i=F_i'(A)$" "\n"
    r"Reference $V$: closed form on $Q_N$, Gaussian convolution in time and Gauss-Legendre quadrature on $Q_i$, $i<N$; "
    r"error $e=\Phi_i-V$; jump windows $|s-J|+\tau\leq0.1$"
)


MODE_COLOURS = {"enrichment": "tab:blue", "learned_profile": "tab:orange", "penalty": "tab:green"}
FORMULA_TEXT_GREEKS = (r"Greeks: $\partial_s\Phi_i$, $\partial_{ss}\Phi_i$ by automatic differentiation (training dtype); "
                       r"$\partial_sV$, $\partial_{ss}V$ of the reference by differentiation of the Gaussian kernel "
                       r"under the integral (float64)")


def formula_text(mode: str) -> str:
    return FORMULA_TEXT_MODE[mode] + "\n" + FORMULA_TEXT_COMMON


def plot_training_histories(histories: dict, mode: str, out_path: Path) -> None:
    intervals = sorted(histories, reverse=True)
    fig, axes = plt.subplots(1, len(intervals), figsize=(4.6 * len(intervals) + 2.5, 4.6), squeeze=False)
    fig.subplots_adjust(bottom=0.32, wspace=0.3, right=0.82)
    for ax, interval in zip(axes[0], intervals):
        history = histories[interval]
        ax.semilogy(history["iter"], history["loss"], color="tab:blue", lw=1.0, label="Training batch loss")
        ax.semilogy(history["validation_iter"], history["validation_total"], color="tab:red", lw=1.5,
                    label="Validation loss (selection criterion)")
        if mode == "penalty":
            for key, colour, label in (("validation_interior", "tab:green", "Validation interior term"),
                                       ("validation_terminal", "tab:purple", "Validation terminal penalty"),
                                       ("validation_lower_face", "tab:orange", "Validation lower-face penalty"),
                                       ("validation_upper_face", "tab:brown", "Validation upper-face penalty")):
                ax.semilogy(history["validation_iter"], history[key], color=colour, lw=0.9, label=label)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.set_title(f"Interval {interval}")
    fig.suptitle(f"Training history, mode {mode} (intervals trained from right to left)")
    legend = axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend], formula=formula_text(mode), axes=list(axes[0]))


def _shown_levels(levels: np.ndarray) -> list[int]:
    shown = [index for index, tau in enumerate(levels)
             if any(math.isclose(tau, x, rel_tol=1e-9) for x in LEVELS_SHOWN_IN_FIGURES)]
    return shown + [levels.size - 1]


def _level_label(tau: float) -> str:
    exponent = math.log10(tau)
    return rf"$\tau=10^{{{round(exponent)}}}$" if abs(exponent - round(exponent)) < 1e-9 else rf"$\tau={tau:.4g}$"


def plot_price_and_error(arrays: dict, mode: str, interval: int, out_path: Path) -> None:
    levels = arrays["time_to_date_levels"]
    shown = _shown_levels(levels)
    colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(shown)))
    fig, (ax_price, ax_error) = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.subplots_adjust(bottom=0.3, wspace=0.3, right=0.8)
    for colour, index in zip(colours, shown):
        s = arrays["s_grid"][index]
        label = _level_label(levels[index])
        ax_price.plot(s, arrays["learned"][index], color=colour, lw=1.5, label=f"Trained, {label}")
        ax_price.plot(s, arrays["reference"][index], color=colour, lw=1.0, ls="--", label=f"Reference, {label}")
        ax_error.semilogy(s, np.abs(arrays["learned"][index] - arrays["reference"][index]) + 1e-300, color=colour,
                          lw=1.3, label=label)
    ax_price.set_xlabel("Price $s$")
    ax_price.set_ylabel(r"$\Phi_i(s,t_i-\tau)$ and $V(s,t_i-\tau)$")
    ax_price.set_title(f"Price, interval {interval}, mode {mode}")
    ax_error.set_xlabel("Price $s$")
    ax_error.set_ylabel(r"$|e(s,t_i-\tau)|$")
    ax_error.set_title("Absolute price error")
    legend = ax_error.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    legend_price = ax_error.legend(*ax_price.get_legend_handles_labels(), loc="upper left",
                                   bbox_to_anchor=(1.02, 0.6), fontsize=7, title="Price panel (left)")
    ax_error.add_artist(legend)
    finalize_figure(fig, out_path, legends=[legend, legend_price], formula=formula_text(mode),
                    axes=[ax_price, ax_error])


def plot_errors_by_level(summary: dict, mode: str, out_path: Path) -> None:
    intervals = sorted((int(k) for k in summary["intervals"]), reverse=True)
    quantities = list(QUANTITY_ARRAY_KEYS)
    fig, axes = plt.subplots(len(quantities), len(intervals), figsize=(4.6 * len(intervals) + 2.5,
                                                                       3.4 * len(quantities)), squeeze=False)
    fig.subplots_adjust(bottom=0.2, hspace=0.45, wspace=0.3, right=0.82)
    for column, interval in enumerate(intervals):
        for row_index, quantity in enumerate(quantities):
            ax = axes[row_index, column]
            rows = summary["intervals"][interval]["evaluation"][quantity]["per_level"]
            for region, colour, label in (("jump_windows", "tab:blue", "Jump windows"),
                                          ("outside_jump_windows", "tab:green", "Outside the jump windows")):
                pairs = [(row["time_to_date"], row[region]["max_abs_error"]) for row in rows if row[region] is not None]
                if pairs:
                    ax.loglog(*zip(*pairs), color=colour, marker="o", ms=3, lw=1.3, label=label)
            ax.set_xlabel(r"Time to date $\tau$")
            ax.set_ylabel(f"Max abs. error, {quantity.capitalize()}")
            ax.set_title(f"Interval {interval}, {quantity.capitalize()}")
    fig.suptitle(f"Maximal absolute errors by level, mode {mode}")
    legend = axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend], formula=formula_text(mode) + "\n" + FORMULA_TEXT_GREEKS,
                    axes=list(axes.ravel()))


def plot_greek_errors(arrays: dict, mode: str, interval: int, out_path: Path) -> None:
    levels = arrays["time_to_date_levels"]
    shown = _shown_levels(levels)
    colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(shown)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.subplots_adjust(bottom=0.32, wspace=0.3, right=0.82)
    for ax, (quantity, symbol) in zip(axes, (("delta", r"\partial_s"), ("gamma", r"\partial_{ss}"))):
        learned_key, reference_key = QUANTITY_ARRAY_KEYS[quantity]
        for colour, index in zip(colours, shown):
            ax.semilogy(arrays["s_grid"][index], np.abs(arrays[learned_key][index] - arrays[reference_key][index])
                        + 1e-300, color=colour, lw=1.3, label=_level_label(levels[index]))
        ax.set_xlabel("Price $s$")
        ax.set_ylabel(rf"$|{symbol}\Phi_i-{symbol}V|$")
        ax.set_title(f"{quantity.capitalize()} error, interval {interval}, mode {mode}")
    legend = axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend], formula=formula_text(mode) + "\n" + FORMULA_TEXT_GREEKS,
                    axes=list(axes))



def plot_learned_profiles(evaluations: dict, out_path: Path) -> None:
    intervals = sorted(evaluations, reverse=True)
    fig, (ax_profile, ax_error) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    fig.subplots_adjust(bottom=0.3, wspace=0.3, right=0.8)
    colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(intervals)))
    first = evaluations[intervals[0]]
    ax_profile.plot(first["profile_xi"], first["profile_exact"], color="black", lw=1.0, ls="--",
                    label=r"$\frac{1}{2}(1+\mathrm{erf}\,\xi)$ (exact)")
    for colour, interval in zip(colours, intervals):
        arrays = evaluations[interval]
        ax_profile.plot(arrays["profile_xi"], arrays["profile_learned"], color=colour, lw=1.4,
                        label=rf"$\Lambda_{{\theta'}}$, interval {interval}")
        ax_error.semilogy(arrays["profile_xi"], np.abs(arrays["profile_learned"] - arrays["profile_exact"]) + 1e-300,
                          color=colour, lw=1.3, label=f"Interval {interval}")
    ax_profile.set_xlabel(r"Similarity variable $\xi$")
    ax_profile.set_ylabel("Profile")
    ax_profile.set_title("Learned and exact profiles")
    ax_error.set_xlabel(r"Similarity variable $\xi$")
    ax_error.set_ylabel(r"$|\Lambda_{\theta'}-\frac{1}{2}(1+\mathrm{erf})|$")
    ax_error.set_title("Distance to the exact profile")
    legend = ax_error.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    legend_profile = ax_error.legend(*ax_profile.get_legend_handles_labels(), loc="upper left",
                                     bbox_to_anchor=(1.02, 0.6), fontsize=8, title="Profile panel (left)")
    ax_error.add_artist(legend)
    finalize_figure(fig, out_path, legends=[legend, legend_profile], formula=formula_text("learned_profile"),
                    axes=[ax_profile, ax_error])


def replot_run(run_dir: Path) -> None:
    """Rebuild the figures of one run from its summary.yaml, histories and evaluation arrays."""
    with open(run_dir / "summary.yaml") as handle:
        summary = yaml.safe_load(handle)
    mode = summary["mode"]
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    histories, evaluations = {}, {}
    for key in summary["intervals"]:
        interval = int(key)
        interval_dir = run_dir / f"interval_{interval}"
        with open(interval_dir / "history.yaml") as handle:
            histories[interval] = yaml.safe_load(handle)
        evaluations[interval] = dict(np.load(interval_dir / "evaluation.npz"))
        plot_price_and_error(evaluations[interval], mode, interval, figures / f"price_and_error_interval_{interval}.png")
        plot_greek_errors(evaluations[interval], mode, interval, figures / f"greek_errors_interval_{interval}.png")
    plot_training_histories(histories, mode, figures / "training_history.png")
    plot_errors_by_level(summary, mode, figures / "errors_by_level.png")
    if mode == "learned_profile":
        plot_learned_profiles(evaluations, figures / "learned_profiles.png")
    logger.info(f"figures rebuilt from the saved artefacts in {figures.resolve()}")


# ---------------------------------------------------------------------------------------------------
# Aggregation of several runs
# ---------------------------------------------------------------------------------------------------

def _median_interval(values: list) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"median": None, "minimum": None, "maximum": None, "number_of_runs": 0}
    return {"median": float(np.median(values)), "minimum": float(min(values)), "maximum": float(max(values)),
            "number_of_runs": len(values)}


AGGREGATE_REGIONS = ("whole_range", "jump_windows", "outside_jump_windows")


def _interval_row(summary: dict, interval: int) -> dict | None:
    return summary["intervals"].get(interval) or summary["intervals"].get(str(interval))


def aggregate_runs(run_dirs: list[Path], out_dir: Path | None) -> None:
    """Per mode, median [minimum, maximum] over the runs (seeds) of the maximal absolute error of the price, Delta and
    Gamma, per interval and per price slice, at the start slice t = t_(i-1) and pooled over the levels, read from the
    saved summaries (no training, no loss value); a yaml file, a markdown file and figures."""
    summaries = []
    for run_dir in run_dirs:
        path = run_dir / "summary.yaml"
        if not path.exists():
            logger.warning(f"no summary.yaml in {run_dir}: skipped (run not finished?)")
            continue
        with open(path) as handle:
            summaries.append((run_dir, yaml.safe_load(handle)))
    if not summaries:
        raise SystemExit("ERROR: no finished run among the given directories.")
    out_dir = out_dir or script_data_dir(__file__) / "aggregates" / datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = contract_from_values(_run_contract(summaries[0][0]))
    slice_names = [name for name, _, _ in price_slices(contract)]
    regions = list(AGGREGATE_REGIONS) + slice_names
    modes = [m for m in MODES if any(s["mode"] == m for _, s in summaries)]
    intervals = sorted({int(k) for _, s in summaries for k in s["intervals"]}, reverse=True)
    table = {}
    for mode in modes:
        runs = [s for _, s in summaries if s["mode"] == mode]
        entry = {"seeds": sorted(s["seed"] for s in runs),
                 "inception_price_abs_error": _median_interval([s["inception"]["abs_error"] for s in runs])}
        for interval in intervals:
            rows = [r for r in (_interval_row(s, interval) for s in runs) if r is not None]
            per_quantity = {}
            for quantity in QUANTITY_ARRAY_KEYS:
                metrics = [r["evaluation"][quantity] for r in rows]
                per_quantity[quantity] = {
                    "start_slice_max_abs_error": {
                        region: _median_interval([m["per_level"][-1][region]["max_abs_error"]
                                                  if m["per_level"][-1][region] is not None else None for m in metrics])
                        for region in regions},
                    "all_levels_max_abs_error": {
                        region: _median_interval([m["pooled"][region]["max_abs_error"] for m in metrics])
                        for region in regions},
                    "start_slice_relative_l2_error": _median_interval(
                        [m["start_slice"]["relative_l2_error"] for m in metrics])}
            entry[f"interval_{interval}"] = per_quantity
        table[mode] = entry
    with open(out_dir / "aggregate.yaml", "w") as handle:
        yaml.safe_dump({"runs": [str(p.resolve()) for p, _ in summaries], "price_slices": [list(x) for x in
                                                                                          price_slices(contract)],
                        "by_mode": table}, handle, sort_keys=False)

    def cell(stats: dict) -> str:
        if stats["median"] is None:
            return "not measured"
        return f"{stats['median']:.2e} [{stats['minimum']:.2e}, {stats['maximum']:.2e}]"

    lines = ["Maximal absolute error |Phi - V|, |d_s Phi - d_s V|, |d_ss Phi - d_ss V| on each price slice: median "
             "[minimum, maximum] over the seeds. Slices: " + ", ".join(f"{n} = [{a:g}, {b:g})" for n, a, b in
                                                                      price_slices(contract)) + " (last one closed).", "",
             "| Mode | Seeds | Price error at (S_0, 0) |", "|---|---|---|"]
    for mode, entry in table.items():
        lines.append(f"| {mode} | {','.join(map(str, entry['seeds']))} | {cell(entry['inception_price_abs_error'])} |")
    for key, title in (("start_slice_max_abs_error", "at the start slice t = t_(i-1)"),
                       ("all_levels_max_abs_error", "over all the levels tau_k")):
        for interval in intervals:
            for quantity in QUANTITY_ARRAY_KEYS:
                lines += ["", f"### Interval {interval}, {quantity.capitalize()}, {title}", "",
                          "| Mode | " + " | ".join(slice_names + ["Jump windows", "Whole range"]) + " |",
                          "|---|" + "---|" * (len(slice_names) + 2)]
                for mode, entry in table.items():
                    stats = entry[f"interval_{interval}"][quantity][key]
                    lines.append(f"| {mode} | " + " | ".join(cell(stats[r]) for r in slice_names
                                                            + ["jump_windows", "whole_range"]) + " |")
    (out_dir / "aggregate.md").write_text("\n".join(lines) + "\n")
    plot_aggregate_by_slice(table, intervals, slice_names, modes, out_dir / "errors_by_slice_by_mode.png")
    for quantity in QUANTITY_ARRAY_KEYS:
        plot_aggregate_by_level(summaries, intervals, modes, quantity,
                                out_dir / f"errors_by_level_by_mode_{quantity}.png")
    logger.info(f"aggregate of {len(summaries)} runs -> {out_dir.resolve()}")
    logger.info("\n" + "\n".join(lines))


def _run_contract(run_dir: Path) -> dict:
    with open(run_dir / "metadata.yaml") as handle:
        return yaml.safe_load(handle)["contract"]


def plot_aggregate_by_slice(table: dict, intervals: list, slice_names: list, modes: list, out_path: Path) -> None:
    quantities = list(QUANTITY_ARRAY_KEYS)
    fig, axes = plt.subplots(len(quantities), len(intervals), figsize=(4.6 * len(intervals) + 2.5,
                                                                       3.3 * len(quantities)), squeeze=False)
    fig.subplots_adjust(bottom=0.22, hspace=0.6, wspace=0.35, right=0.82)
    positions = np.arange(len(slice_names))
    for column, interval in enumerate(intervals):
        for row, quantity in enumerate(quantities):
            ax = axes[row, column]
            for offset, mode in zip(np.linspace(-0.2, 0.2, len(modes)), modes):
                stats = table[mode][f"interval_{interval}"][quantity]["start_slice_max_abs_error"]
                median = np.array([stats[n]["median"] if stats[n]["median"] is not None else np.nan
                                   for n in slice_names])
                low = np.array([stats[n]["minimum"] if stats[n]["minimum"] is not None else np.nan for n in slice_names])
                high = np.array([stats[n]["maximum"] if stats[n]["maximum"] is not None else np.nan
                                 for n in slice_names])
                ax.errorbar(positions + offset, median, yerr=[median - low, high - median], fmt="o", ms=4,
                            color=MODE_COLOURS[mode], capsize=2, label=mode)
            ax.set_yscale("log")
            ax.set_xticks(positions)
            ax.set_xticklabels([n.removeprefix("s_").replace("_", "-") for n in slice_names], fontsize=7, rotation=30)
            ax.set_xlabel("Price slice $s$")
            ax.set_ylabel(f"Max abs. error, {quantity.capitalize()}")
            ax.set_title(f"Interval {interval}, {quantity.capitalize()}, $t=t_{{i-1}}$", fontsize=9)
    legend = axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
                                title="Median, range over seeds")
    fig.suptitle("Errors at the start slice of each interval, by price slice")
    finalize_figure(fig, out_path, legends=[legend],
                    formula="\n".join(FORMULA_TEXT_MODE[m] for m in modes) + "\n" + FORMULA_TEXT_COMMON + "\n"
                    + FORMULA_TEXT_GREEKS, axes=list(axes.ravel()))


def plot_aggregate_by_level(summaries: list, intervals: list, modes: list, quantity: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(intervals), figsize=(4.6 * len(intervals) + 2.5, 6.4), squeeze=False)
    # Up to six formula lines below the axes: the bottom margin keeps them clear of the axis labels.
    fig.subplots_adjust(bottom=0.45, wspace=0.3, right=0.82)
    for ax, interval in zip(axes[0], intervals):
        for mode in modes:
            curves = []
            for _, s in summaries:
                row = _interval_row(s, interval) if s["mode"] == mode else None
                if row is not None:
                    curves.append([(r["time_to_date"], r["whole_range"]["max_abs_error"])
                                   for r in row["evaluation"][quantity]["per_level"]])
            if not curves:
                continue
            tau = np.array([x for x, _ in curves[0]])
            values = np.array([[y for _, y in c] for c in curves])
            ax.loglog(tau, np.median(values, axis=0), color=MODE_COLOURS[mode], lw=1.5, marker="o", ms=3,
                      label=f"{mode} (median, {len(curves)} seeds)")
            ax.fill_between(tau, values.min(axis=0), values.max(axis=0), color=MODE_COLOURS[mode], alpha=0.2)
        ax.set_xlabel(r"Time to date $\tau$")
        ax.set_ylabel(rf"Max abs. error on $[{EVALUATION_S_MIN:g},{EVALUATION_S_MAX:g}]$, {quantity.capitalize()}")
        ax.set_title(f"Interval {interval}")
    fig.suptitle(f"Maximal absolute error of the {quantity} by level: median and range over the seeds")
    legend = axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend],
                    formula="\n".join(FORMULA_TEXT_MODE[m] for m in modes) + "\n" + FORMULA_TEXT_COMMON
                    + ("" if quantity == "price" else "\n" + FORMULA_TEXT_GREEKS), axes=list(axes[0]))



# ---------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default="enrichment")
    parser.add_argument("--observation-dates", type=float, nargs="+", default=list(DEFAULT_OBSERVATION_DATES))
    parser.add_argument("--coupons", type=float, nargs="+", default=list(DEFAULT_COUPONS))
    parser.add_argument("--recall-level", type=float, default=DEFAULT_RECALL_LEVEL, help="A.")
    parser.add_argument("--protection-level", type=float, default=DEFAULT_PROTECTION_LEVEL, help="P, 0 < P < A.")
    parser.add_argument("--r", type=float, default=DEFAULT_R)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--s-min", type=float, default=DEFAULT_S_MIN, help="Lower end of the truncated price range.")
    parser.add_argument("--s-max", type=float, default=DEFAULT_S_MAX, help="Upper end of the truncated price range.")
    parser.add_argument("--delta0", type=float, default=DEFAULT_DELTA0, help="Inner radius of the cutoffs.")
    parser.add_argument("--delta1", type=float, default=DEFAULT_DELTA1, help="Outer radius of the cutoffs.")
    parser.add_argument("--profile-hidden-width", type=int, default=32, help="Learned profile: width of g_theta'.")
    parser.add_argument("--profile-hidden-depth", type=int, default=2, help="Learned profile: depth of g_theta'.")
    parser.add_argument("--smallest-time-to-date", type=float, default=DEFAULT_SMALLEST_TIME_TO_DATE,
                        help="tau_min > 0: every collocation point has t_i - t >= tau_min.")
    parser.add_argument("--triangle-size", type=float, default=DEFAULT_TRIANGLE_SIZE,
                        help="delta_T of the two-sided triangles |s - J| + tau <= delta_T of the collocation mixture.")
    parser.add_argument("--fraction-per-jump", type=float, default=DEFAULT_FRACTION_PER_JUMP,
                        help="Fraction of each batch drawn on the triangle of each jump.")
    parser.add_argument("--penalty-terminal-weight", type=float, default=1.0, help="lambda_T (mode penalty).")
    parser.add_argument("--penalty-lateral-weight", type=float, default=1.0, help="lambda_l (mode penalty).")
    parser.add_argument("--penalty-points", type=int, default=1024,
                        help="Points on the terminal face and on each lateral face per batch (mode penalty).")
    parser.add_argument("--penalty-window", type=float, default=0.1,
                        help="Upper end of the log-uniform law of |s - J| on the terminal face (mode penalty).")
    parser.add_argument("--penalty-smallest-distance", type=float, default=1e-6,
                        help="Lower end of the log-uniform law of |s - J| (mode penalty).")
    parser.add_argument("--penalty-log-uniform-fraction", type=float, default=0.5)
    parser.add_argument("--iters", type=int, default=50_000, help="Training iterations per interval.")
    parser.add_argument("--n-f", type=int, default=4096, help="Interior collocation points per batch.")
    parser.add_argument("--validation-every", type=int, default=1000)
    parser.add_argument("--validation-set-size", type=int, default=DEFAULT_VALIDATION_SET_SIZE,
                        help=f"Interior validation points (a multiple of {VALIDATION_CHUNK_SIZE}).")
    parser.add_argument("--log-every", type=int, default=None, help="Log interval (default: adaptive).")
    parser.add_argument("--checkpoint-every", type=int, default=2000, help="Checkpoint period (0 disables).")
    parser.add_argument("--resume", action="store_true",
                        help="Load the finished intervals of --out-dir and resume the current one from its checkpoint.")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Run directory (default data/autocall_discrete_dates/<timestamp>_<config tag>).")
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
    if args.resume and args.out_dir is None:
        sys.exit("ERROR: --resume needs --out-dir (the run directory to continue).")
    try:
        contract = AutocallContract(tuple(args.observation_dates), tuple(args.coupons), args.recall_level,
                                    args.protection_level, args.r, args.sigma)
        price_range = TruncatedPriceRange(args.s_min, args.s_max)
    except ValueError as error:
        sys.exit(f"ERROR: {error}")
    hyperparameters = {k: v for k, v in vars(args).items() if k not in ("replot", "aggregate", "aggregate_out_dir")}

    # ---- run directory and log file
    debug_prefix = "_debug_" if args.debug else ""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    mode_tag = (f"_lambdaT{args.penalty_terminal_weight:g}_lambdal{args.penalty_lateral_weight:g}"
                f"_nb{args.penalty_points}" if args.mode == "penalty" else f"_d0{args.delta0:g}_d1{args.delta1:g}")
    tag = (f"{debug_prefix}{timestamp}_{args.mode}_iters{args.iters}_seed{args.seed}{mode_tag}"
           f"_triangle{args.triangle_size:g}_fraction{args.fraction_per_jump:g}_taumin{args.smallest_time_to_date:g}"
           f"_{args.dtype}")
    out_dir = Path(args.out_dir) if args.out_dir is not None else script_data_dir(__file__) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = (out_dir / "training.log").resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)], force=True)
    logging.getLogger("matplotlib.mathtext").setLevel(logging.WARNING)

    seeds = derived_seeds(args.seed, contract.number_of_intervals)
    git = get_git_metadata(find_repo_root(Path(__file__)))
    logger.info(f"Test case 3, autocall observed at discrete dates, mode {args.mode}, sequential training")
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
    logger.info(f"  Contract: {contract_values(contract)}")
    logger.info(f"  Truncated price range [{price_range.lower}, {price_range.upper}], far-field data psi(s_min, t) = "
                f"s_min and psi(s_max, t) = (1 + c_i) exp(-r (t_i - t))")
    logger.info(f"  Optimiser: Adam, learning rate 0.01, decay 0.85 every 2000 iterations up to 10000 then every 5000; "
                f"{args.iters} iterations per interval; validation every {args.validation_every} on "
                f"{args.validation_set_size} fixed points (restored state: minimum validation loss)")
    logger.info(f"  Master seed: {args.seed}; derived seeds: {seeds}")
    logger.info(f"  All arguments: {vars(args)}")

    # ---- reference, checked once against Monte Carlo at (S_0, 0)
    pricer = AutocallReferencePricer(contract)
    reference_at_inception = float(pricer.price(np.array([contract.initial_spot]), 0.0)[0])
    monte_carlo_seed = derive_seed(args.seed, "monte_carlo_check")
    mc_mean, mc_error = monte_carlo_autocall_price(contract, contract.initial_spot, MONTE_CARLO_PATHS,
                                                   np.random.default_rng(monte_carlo_seed))
    logger.info(f"  Reference V(S_0, 0) = {reference_at_inception:.10f}; Monte Carlo ({MONTE_CARLO_PATHS} paths, seed "
                f"{monte_carlo_seed}) {mc_mean:.6f} +/- {mc_error:.2e} (difference {(reference_at_inception - mc_mean) / mc_error:+.2f} "
                f"standard errors)")

    metadata = {"mode": args.mode, "seed": args.seed, "derived_seeds": seeds, "command": " ".join(sys.argv),
                "host": socket.gethostname(), "python": sys.version.split()[0], "torch": str(torch.__version__),
                "git": git, "contract": contract_values(contract),
                "price_range": {"lower": price_range.lower, "upper": price_range.upper},
                "hyperparameters": hyperparameters,
                "reference_check": {"reference_at_inception": reference_at_inception, "monte_carlo_mean": mc_mean,
                                    "monte_carlo_standard_error": mc_error, "monte_carlo_paths": MONTE_CARLO_PATHS,
                                    "monte_carlo_seed": monte_carlo_seed}}
    if not (out_dir / "metadata.yaml").exists() or not args.resume:
        with open(out_dir / "metadata.yaml", "w") as handle:
            yaml.safe_dump(metadata, handle, sort_keys=False)

    # ---- sequential training, from the last interval to the first
    interval_summaries = {}
    continuation = None
    total_start = time.time()
    for interval in range(contract.number_of_intervals, 0, -1):
        interval_dir = out_dir / f"interval_{interval}"
        interval_dir.mkdir(exist_ok=True)
        if continuation is not None:
            np.savez(interval_dir / "continuation_table.npz", nodes=continuation.nodes, values=continuation.values)
        model = build_interval_model(contract, interval, args.mode, price_range, hyperparameters,
                                     seeds[f"interval_{interval}"], continuation).to(DEVICE)
        summary_path = interval_dir / "interval_summary.yaml"
        if args.resume and summary_path.exists():
            model.load_state_dict(torch.load(interval_dir / "model_best.pt", map_location=DEVICE, weights_only=True))
            with open(summary_path) as handle:
                interval_summaries[interval] = yaml.safe_load(handle)
            logger.info(f"[interval {interval}] finished in a previous session: restored state loaded from "
                        f"{(interval_dir / 'model_best.pt').resolve()}")
        else:
            training = train_interval(model, interval_dir, hyperparameters, seeds[f"interval_{interval}"], args.resume)
            evaluation = evaluate_interval(model, pricer, continuation)
            np.savez(interval_dir / "evaluation.npz", **evaluation["arrays"])
            interval_summaries[interval] = {**training, "evaluation": evaluation["metrics"]}
            with open(summary_path, "w") as handle:
                yaml.safe_dump(interval_summaries[interval], handle, sort_keys=False)
            metrics = evaluation["metrics"]
            for quantity in QUANTITY_ARRAY_KEYS:
                for region, values in metrics[quantity]["pooled"].items():
                    logger.info(f"[interval {interval}] {quantity}, {region}, pooled over the levels: {values}")
                for row in metrics[quantity]["per_level"]:
                    maxima = {k: (None if v is None else f"{v['max_abs_error']:.3e}") for k, v in row.items()
                              if isinstance(v, dict) or v is None}
                    logger.info(f"[interval {interval}] {quantity}, tau={row['time_to_date']:.4g}: maximal absolute "
                                f"errors {maxima}")
                logger.info(f"[interval {interval}] {quantity}, start slice t = t_(i-1): "
                            f"{metrics[quantity]['start_slice']}")
            logger.info(f"[interval {interval}] constraint violations: {metrics['constraint_violation']}")
            logger.info(f"[interval {interval}] far-field data against the reference: {metrics['far_field_datum_error']}")
            logger.info(f"[interval {interval}] largest rounding of tau in the training dtype: "
                        f"{metrics['largest_time_rounding']:.3e}")
            if "datum" in metrics:
                logger.info(f"[interval {interval}] datum (continuation table against the exact one): {metrics['datum']}")
            if "learned_profile" in metrics:
                logger.info(f"[interval {interval}] learned profile: {metrics['learned_profile']}")
            logger.info(f"[interval {interval}] summary -> {summary_path.resolve()}")
        nodes, values = continuation_table(model, price_range)
        continuation = FrozenContinuationSpline(nodes, values)
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    # ---- headline: price at inception, (S_0, t = 0), on the first interval
    with torch.no_grad():
        s0 = torch.tensor([contract.initial_spot], dtype=torch.get_default_dtype())
        learned_at_inception = float(model(s0, torch.zeros_like(s0))[0])
    inception = {"learned": learned_at_inception, "reference": reference_at_inception,
                 "abs_error": abs(learned_at_inception - reference_at_inception),
                 "relative_error": abs(learned_at_inception - reference_at_inception) / abs(reference_at_inception)}
    logger.info(f"Price at inception (S_0 = {contract.initial_spot}, t = 0): {inception}")
    summary = {"mode": args.mode, "seed": args.seed, "iterations_per_interval": args.iters,
               "total_wall_clock_seconds_this_session": time.time() - total_start, "inception": inception,
               "evaluation_grid": {"price": f"{EVALUATION_PRICE_POINTS} uniform points of [{EVALUATION_S_MIN}, "
                                            f"{EVALUATION_S_MAX}] and {SIMILARITY_POINTS_PER_SIDE} points per side of "
                                            f"each jump, uniform in the similarity variable",
                                   "jump_window": EVALUATION_JUMP_WINDOW},
               "penalty_weights": ({"terminal": args.penalty_terminal_weight, "lateral": args.penalty_lateral_weight}
                                   if args.mode == "penalty" else None),
               "intervals": interval_summaries}
    for interval, row in sorted(interval_summaries.items(), reverse=True):
        logger.info(f"[interval {interval}] best validation loss {row['best_validation_loss']:.6e} at iteration "
                    f"{row['best_iteration']}; {row['wall_clock_seconds']:.1f} s, {row['seconds_per_iteration']:.4f} s "
                    f"per iteration")
    with open(out_dir / "summary.yaml", "w") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    logger.info(f"Total wall-clock time of this session: {summary['total_wall_clock_seconds_this_session']:.1f} s")
    logger.info(f"summary -> {(out_dir / 'summary.yaml').resolve()}")
    replot_run(out_dir)


if __name__ == "__main__":
    main()
