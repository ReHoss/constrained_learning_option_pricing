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
    double_barrier_boundary_constraint_violations,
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
#: Smallest distance to a corner of the boundary-violation grids (the lower end of the penalty sampling laws).
BOUNDARY_VIOLATION_SMALLEST_DISTANCE = 1e-6
EVALUATION_PRICE_POINTS = 401
EVALUATION_TIME_TO_MATURITY_LEVELS = tuple(10.0 ** (-6.0 + k / 2.0) for k in range(13))
MODES = ("E", "P")
#: Price strips of the Greek evaluation: [B_d, B_d + width] and [B_u - width, B_u], faces included.
GREEK_STRIP_WIDTH = 0.05
GREEK_STRIP_POINTS = 101
#: Clustered points per barrier of the evaluation grids, uniform in the similarity variable on (0, xi_max],
#: xi_max = min(SIMILARITY_VARIABLE_MAX, xi at the far end of the interval).
SIMILARITY_POINTS_PER_BARRIER = 50
SIMILARITY_VARIABLE_MAX = 5.0
#: Levels drawn in the per-run figures.
LEVELS_SHOWN_IN_FIGURES = (1e-6, 1e-4, 1e-2, 1.0)
#: Level of the pointwise relative price error |Phi - V| / V (tau = T, i.e. t = 0 for T = 1).
RELATIVE_ERROR_TIME_TO_MATURITY = 1.0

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

def level_price_grid(lower_end: float, upper_end: float, barrier_side: str | None, contract: DoubleBarrierContract,
                     time_to_maturity: float, number_of_uniform_points: int) -> np.ndarray:
    r"""Sorted float64 price grid of one level: ``number_of_uniform_points`` uniform points of
    ``[lower_end, upper_end]`` (end points included), and, at each barrier of ``barrier_side`` (``"both"``,
    ``"lower"`` or ``"upper"``), :data:`SIMILARITY_POINTS_PER_BARRIER` points uniform in the similarity variable
    :math:`\xi_i\in(0,\xi_{\max}]`, :math:`s = B_d e^{\xi\sigma\sqrt{2\tau}}` or :math:`s = B_u e^{-\xi\sigma\sqrt{2\tau}}`,
    with :math:`\xi_{\max} = \min(5, \xi_i(m))`, :math:`m` the far end of the interval seen from the barrier (the
    midpoint of the corridor for the price grid). The clustered points resolve the corner layer, of width
    :math:`\sigma B_i\sqrt{2\tau}` (:math:`2.5\cdot10^{-4}` at :math:`B_d`, :math:`\tau=10^{-6}`), which the uniform
    points do not resolve at small :math:`\tau`."""
    scale = contract.volatility * math.sqrt(2.0 * time_to_maturity)
    points = [np.linspace(lower_end, upper_end, number_of_uniform_points)]
    fraction = np.arange(1, SIMILARITY_POINTS_PER_BARRIER + 1) / SIMILARITY_POINTS_PER_BARRIER
    if barrier_side in ("both", "lower"):
        far_end = 0.5 * (contract.lower_barrier + contract.upper_barrier) if barrier_side == "both" else upper_end
        similarity_max = min(SIMILARITY_VARIABLE_MAX, math.log(far_end / contract.lower_barrier) / scale)
        points.append(contract.lower_barrier * np.exp(fraction * similarity_max * scale))
    if barrier_side in ("both", "upper"):
        far_end = 0.5 * (contract.lower_barrier + contract.upper_barrier) if barrier_side == "both" else lower_end
        similarity_max = min(SIMILARITY_VARIABLE_MAX, math.log(contract.upper_barrier / far_end) / scale)
        points.append(contract.upper_barrier * np.exp(-fraction * similarity_max * scale))
    return np.sort(np.concatenate(points))


def region_error_metrics(s: np.ndarray, learned: np.ndarray, reference: np.ndarray, masks: dict) -> dict:
    r"""Error metrics of :math:`e = \text{learned} - \text{reference}` on levels ``k`` (rows) of sorted price grids.

    For a region :math:`R` (``masks[name]``, one boolean row per level, contiguous in :math:`s`), with
    :math:`R_k` its trace on level :math:`k` and :math:`K_R` the levels where :math:`R_k` is not empty:

    - per level: :math:`\|e\|_{L^2(R_k)} = (\int_{R_k}e^2\,ds)^{1/2}` and the relative
      :math:`\|e\|_{L^2(R_k)}/\|V\|_{L^2(R_k)}`, the integrals by the trapezoidal rule on the grid points of
      :math:`R_k`, and :math:`\max_{R_k}|e|`;
    - pooled: :math:`(|K_R|^{-1}\sum_{k\in K_R}\int_{R_k}e^2\,ds)^{1/2}`, the relative
      :math:`(\sum_k\int_{R_k}e^2/\sum_k\int_{R_k}V^2)^{1/2}`, and :math:`\max_R|e|`.
    """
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
                "number_of_points": int(row.sum()),
                "l2_error": math.sqrt(squared_error),
                "relative_l2_error": math.sqrt(squared_error / squared_reference) if squared_reference > 0 else None,
                "max_abs_error": maximum,
                "max_abs_reference": float(np.abs(reference[level, row]).max()),
            }
        pooled[name] = {
            "number_of_levels": len(maxima),
            "l2_error": math.sqrt(sum(error_integrals) / len(error_integrals)),
            "relative_l2_error": (math.sqrt(sum(error_integrals) / sum(reference_integrals))
                                  if sum(reference_integrals) > 0 else None),
            "max_abs_error": max(maxima),
            "max_abs_reference": float(max(np.abs(reference[level, mask[level]]).max()
                                           for level in range(s.shape[0]) if mask[level].any())),
        }
    return {"pooled": pooled, "per_level": per_level}


def evaluate_against_reference(model: ETCNN, contract: DoubleBarrierContract, corner_window: float) -> dict:
    r"""Price errors at the 13 levels :math:`\tau_k = 10^{-6+k/2}` on the grid of :func:`level_price_grid`
    (401 uniform points of :math:`[B_d, B_u]`, faces included, and 50 points uniform in each similarity variable).

    The model is evaluated in the training dtype; the reference in float64 at the prices and time to maturity the
    model sees (rounded to the training dtype). Regions (:func:`region_error_metrics`): the whole corridor, the
    :math:`\ell^1` corner windows :math:`(s-B_d)+\tau\le w` and :math:`(B_u-s)+\tau\le w`, and the complement of
    both windows. Also recorded: :math:`|\Phi|` at the two faces.
    """
    dtype = torch.get_default_dtype()
    levels = np.asarray(EVALUATION_TIME_TO_MATURITY_LEVELS)
    grids = [level_price_grid(contract.lower_barrier, contract.upper_barrier, "both", contract, tau, EVALUATION_PRICE_POINTS)
             for tau in levels]
    s_seen = np.empty((levels.size, grids[0].size))
    learned, reference = np.empty_like(s_seen), np.empty_like(s_seen)
    tau_effective = np.empty(levels.size)
    model.eval()
    with torch.no_grad():
        for index, tau in enumerate(levels):
            s_model = torch.from_numpy(grids[index]).to(dtype)
            t_model = torch.full_like(s_model, contract.maturity - tau)
            tau_effective[index] = contract.maturity - float(t_model[0].to(torch.float64))
            s_seen[index] = s_model.to(torch.float64).numpy()
            learned[index] = evaluate_trial_solution(model, s_model, t_model).to(torch.float64).numpy()
            reference[index] = dko_put(s_seen[index], tau_effective[index], K=contract.strike, B=contract.lower_barrier,
                                       U=contract.upper_barrier, r=contract.rate, sigma=contract.volatility,
                                       n_max=REFERENCE_NUMBER_OF_IMAGES)
    model.train()
    arrays = {"s_grid": s_seen, "time_to_maturity_levels": levels, "time_to_maturity_effective": tau_effective,
              "learned": learned, "reference": reference}
    metrics = price_error_metrics(arrays, contract, corner_window)
    return {"metrics": metrics, "arrays": arrays}


def price_error_metrics(arrays: dict, contract: DoubleBarrierContract, corner_window: float) -> dict:
    """Metrics of :func:`evaluate_against_reference`, computed from its saved arrays only."""
    s = arrays["s_grid"]
    tau = arrays["time_to_maturity_effective"][:, None]
    lower = (s - contract.lower_barrier) + tau <= corner_window
    upper = (contract.upper_barrier - s) + tau <= corner_window
    masks = {"whole_corridor": np.ones_like(lower), "lower_corner_window": lower, "upper_corner_window": upper,
             "outside_corner_windows": ~(lower | upper)}
    metrics = region_error_metrics(s, arrays["learned"], arrays["reference"], masks)
    for level, row in enumerate(metrics["per_level"]):
        row["time_to_maturity"] = float(arrays["time_to_maturity_levels"][level])
        row["time_to_maturity_effective"] = float(arrays["time_to_maturity_effective"][level])
        row["abs_value_on_lower_face"] = float(abs(arrays["learned"][level, 0]))
        row["abs_value_on_upper_face"] = float(abs(arrays["learned"][level, -1]))
    metrics["relative_error_at_tau_1"] = relative_error_at_level(arrays, RELATIVE_ERROR_TIME_TO_MATURITY)
    return metrics


def relative_error_at_level(arrays: dict, time_to_maturity: float) -> dict:
    r"""Pointwise relative price error :math:`|\Phi-V|/V` on the level :math:`\tau` = ``time_to_maturity`` of the
    saved evaluation arrays, over the grid points strictly inside the corridor: the first and the last point of the
    level, the faces :math:`s=B_d` and :math:`s=B_u` as the model sees them (in float32, float32(0.6) = 0.60000002),
    are excluded, since :math:`V=0` there up to the rounding of the grid and of the image series (measured at tau = 1: residual
    :math:`V` between :math:`1.3\times10^{-95}` and :math:`6.5\times10^{-9}` at the face points, which makes the ratio
    meaningless). Its
    maximum, and its :math:`L^2` norm :math:`(\int(|\Phi-V|/V)^2\,ds)^{1/2}` by the trapezoidal rule on those points
    (the same grid as the other price metrics)."""
    levels = np.asarray(arrays["time_to_maturity_levels"])
    matches = np.flatnonzero(np.isclose(levels, time_to_maturity, rtol=1e-9, atol=0.0))
    if matches.size != 1:
        raise ValueError(f"level {time_to_maturity:g} is not one of the evaluation levels {levels}.")
    level = int(matches[0])
    s, learned, reference = arrays["s_grid"][level], arrays["learned"][level], arrays["reference"][level]
    if not np.all(np.diff(s) >= 0):  # repeated points (zero trapezoid width) can occur in the merged grid
        raise ValueError("the price grid of the level is not sorted.")
    if not (s[0] < s[1] and s[-2] < s[-1]):
        raise ValueError("the face point of the grid is repeated: excluding the first and last point is not enough.")
    positive = np.zeros(s.size, dtype=bool)
    positive[1:-1] = True  # the two face points of the grid are excluded
    if np.any(reference[positive] <= 0.0):
        raise ValueError("V <= 0 at a grid point strictly inside the corridor.")
    relative = np.abs(learned[positive] - reference[positive]) / reference[positive]
    at_maximum = int(np.argmax(relative))
    return {"time_to_maturity": float(levels[level]), "number_of_points": int(positive.sum()),
            "max_relative_error": float(relative[at_maximum]),
            "price_at_max_relative_error": float(s[positive][at_maximum]),
            "l2_relative_error": float(math.sqrt(np.trapezoid(relative ** 2, s[positive]))),
            "smallest_reference_value": float(reference[positive].min())}


def reference_price_and_greeks(s: np.ndarray, time_to_maturity: float, contract: DoubleBarrierContract
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(V, Delta, Gamma) of dko_put in float64, the derivatives by automatic differentiation of the image series
    (torch backend of the reference module; checked against the numpy backend and finite differences in
    test/pricing/test_double_barrier.py)."""
    s_tensor = torch.tensor(s, dtype=torch.float64, requires_grad=True)
    value = dko_put(s_tensor, torch.tensor(time_to_maturity, dtype=torch.float64), K=contract.strike,
                    B=contract.lower_barrier, U=contract.upper_barrier, r=contract.rate, sigma=contract.volatility,
                    n_max=REFERENCE_NUMBER_OF_IMAGES, xp=torch, ndtr=torch.special.ndtr)
    (delta,) = torch.autograd.grad(value.sum(), s_tensor, create_graph=True)
    (gamma,) = torch.autograd.grad(delta.sum(), s_tensor)
    return value.detach().numpy(), delta.detach().numpy(), gamma.detach().numpy()


def trial_solution_greeks(model: ETCNN, s: torch.Tensor, t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(d_s Phi, d_ss Phi) by automatic differentiation, in the training dtype, returned in float64."""
    s = s.detach().clone().requires_grad_(True)
    value = evaluate_trial_solution(model, s, t.detach())
    (delta,) = torch.autograd.grad(value.sum(), s, create_graph=True)
    (gamma,) = torch.autograd.grad(delta.sum(), s)
    return delta.detach().to(torch.float64).numpy(), gamma.detach().to(torch.float64).numpy()


def evaluate_greeks_near_barriers(model: ETCNN, contract: DoubleBarrierContract) -> dict:
    r"""Delta and Gamma of :math:`\Phi` and of the reference on the strips :math:`[B_d, B_d + 0.05]` and
    :math:`[B_u - 0.05, B_u]`, at the 13 levels :math:`\tau_k`; per strip and level, 101 uniform points (faces
    included) and 50 points uniform in the similarity variable of the strip's barrier (:func:`level_price_grid`).
    Metrics of :func:`region_error_metrics` on each strip, for each Greek. The reference is evaluated at the
    prices and time to maturity the model sees.
    """
    dtype = torch.get_default_dtype()
    levels = np.asarray(EVALUATION_TIME_TO_MATURITY_LEVELS)
    strips = {"lower": (contract.lower_barrier, contract.lower_barrier + GREEK_STRIP_WIDTH),
              "upper": (contract.upper_barrier - GREEK_STRIP_WIDTH, contract.upper_barrier)}
    arrays, pooled, per_level = {"time_to_maturity_levels": levels}, {}, [dict() for _ in levels]
    model.eval()
    for name, (lower_end, upper_end) in strips.items():
        grids = [level_price_grid(lower_end, upper_end, name, contract, tau, GREEK_STRIP_POINTS) for tau in levels]
        shape = (levels.size, grids[0].size)
        s_seen, model_delta, model_gamma, reference_delta, reference_gamma = (np.empty(shape) for _ in range(5))
        tau_effective = np.empty(levels.size)
        for index, tau in enumerate(levels):
            s_model = torch.from_numpy(grids[index]).to(dtype)
            t_model = torch.full_like(s_model, contract.maturity - tau)
            tau_effective[index] = contract.maturity - float(t_model[0].to(torch.float64))
            s_seen[index] = s_model.to(torch.float64).numpy()
            model_delta[index], model_gamma[index] = trial_solution_greeks(model, s_model, t_model)
            _, reference_delta[index], reference_gamma[index] = reference_price_and_greeks(
                s_seen[index], tau_effective[index], contract)
        arrays.update({f"{name}_strip_s": s_seen, f"{name}_strip_time_to_maturity_effective": tau_effective,
                       f"{name}_strip_model_delta": model_delta, f"{name}_strip_model_gamma": model_gamma,
                       f"{name}_strip_reference_delta": reference_delta,
                       f"{name}_strip_reference_gamma": reference_gamma})
        everywhere = {"strip": np.ones(shape, dtype=bool)}
        for greek, learned, reference in (("delta", model_delta, reference_delta), ("gamma", model_gamma, reference_gamma)):
            metrics = region_error_metrics(s_seen, learned, reference, everywhere)
            pooled[f"{name}_strip_{greek}"] = metrics["pooled"]["strip"]
            for level in range(levels.size):
                per_level[level][f"{name}_strip_{greek}"] = metrics["per_level"][level]["strip"]
    model.train()
    for level, tau in enumerate(levels):
        per_level[level]["time_to_maturity"] = float(tau)
    return {"metrics": {"pooled": pooled, "per_level": per_level}, "arrays": arrays}



# ---------------------------------------------------------------------------------------------------
# Figures (built only from saved artefacts: history.yaml, evaluation.npz, greeks.npz, summary.yaml)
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
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    # The right margin is reserved for the legend placed outside the axes.
    fig.subplots_adjust(bottom=0.3, right=0.75)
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


def _shown_levels(levels: np.ndarray) -> list[int]:
    return [index for index, tau in enumerate(levels)
            if any(math.isclose(tau, x, rel_tol=1e-9) for x in LEVELS_SHOWN_IN_FIGURES)]


def plot_price_and_error_slices(arrays: dict, mode: str, out_path: Path) -> None:
    levels = arrays["time_to_maturity_levels"]
    shown = _shown_levels(levels)
    colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(shown)))
    fig, (ax_price, ax_error) = plt.subplots(1, 2, figsize=(13, 5.4))
    # The right margin is reserved for the two legends placed outside the error panel.
    fig.subplots_adjust(bottom=0.3, wspace=0.3, right=0.8)
    for colour, index in zip(colours, shown):
        s = arrays["s_grid"][index]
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
    rows = summary["price"]["per_level"]
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    # The right margin is reserved for the legend placed outside the axes.
    fig.subplots_adjust(bottom=0.3, right=0.8)
    for region, colour, label in (("lower_corner_window", "tab:blue", "Lower corner window"),
                                  ("upper_corner_window", "tab:orange", "Upper corner window"),
                                  ("outside_corner_windows", "tab:green", "Outside both windows")):
        pairs = [(row["time_to_maturity"], row[region]["max_abs_error"]) for row in rows if row[region] is not None]
        ax.loglog(*zip(*pairs), color=colour, marker="o", lw=1.4, label=label)
    ax.set_xlabel(r"Time to maturity $\tau$")
    ax.set_ylabel(r"$\max|e(\cdot,T-\tau)|$ on the region")
    ax.set_title(f"Maximal absolute price error by level, mode {mode}")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend], formula=formula_text_for_mode(mode), axes=[ax])
    plt.close(fig)


FORMULA_TEXT_GREEKS = (
    r"Greeks: $\Delta=\partial_s$, $\Gamma=\partial_{ss}$ of $\Phi$ (automatic differentiation, evaluation dtype) and of $V$ "
    r"(automatic differentiation of the image series, float64), on $[B_d,B_d+0.05]$ and $[B_u-0.05,B_u]$"
)


def plot_greek_errors_near_barriers(arrays: dict, mode: str, out_path: Path) -> None:
    levels = arrays["time_to_maturity_levels"]
    shown = _shown_levels(levels)
    colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(shown)))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(bottom=0.24, hspace=0.35, wspace=0.3)
    for column, strip in enumerate(("lower", "upper")):
        for row, (greek, symbol) in enumerate((("delta", r"\Delta"), ("gamma", r"\Gamma"))):
            ax = axes[row, column]
            error = np.abs(arrays[f"{strip}_strip_model_{greek}"] - arrays[f"{strip}_strip_reference_{greek}"])
            for colour, index in zip(colours, shown):
                ax.semilogy(arrays[f"{strip}_strip_s"][index], error[index] + 1e-300, color=colour, lw=1.3,
                            label=rf"$\tau=10^{{{round(math.log10(levels[index]))}}}$")
            ax.set_xlabel("Price $s$")
            ax.set_ylabel(rf"$|{symbol}_\Phi-{symbol}_V|$")
            ax.set_title(f"{'Lower' if strip == 'lower' else 'Upper'} barrier, {greek.capitalize()}, mode {mode}")
    legend = axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    finalize_figure(fig, out_path, legends=[legend],
                    formula=formula_text_for_mode(mode) + "\n" + FORMULA_TEXT_GREEKS, axes=list(axes.ravel()))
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
    if (run_dir / "greeks.npz").exists():
        plot_greek_errors_near_barriers(dict(np.load(run_dir / "greeks.npz")), mode,
                                        figures / "greek_errors_near_barriers.png")
    logger.info(f"figures rebuilt from the saved artefacts in {figures}")


def reevaluate_run(run_dir: Path, evaluation_dtype_name: str) -> Path:
    r"""Evaluate the restored state ``models/model_best.pt`` of a finished run again, in ``evaluation_dtype_name``:
    the network weights are converted to that dtype, and :math:`\Phi`, its Greeks (automatic differentiation) and
    the grids are computed in it, with the same grids, strips, corner windows and metrics as at the end of training
    (:func:`evaluate_against_reference`, :func:`evaluate_greeks_near_barriers`). The reference stays in float64.

    Writes ``<run_dir>/evaluation_<dtype>/``: ``reevaluation.log``, ``evaluation.npz``, ``greeks.npz`` and a
    ``summary.yaml`` with the keys read by :func:`aggregate_runs` (mode, seed, best iteration and validation loss of
    the run, ``evaluation_dtype``, price and Greek metrics). The training artefacts of the run are not modified.
    """
    dtypes = {"float32": torch.float32, "float64": torch.float64}
    if evaluation_dtype_name not in dtypes:
        raise ValueError(f"evaluation dtype must be one of {tuple(dtypes)}; got {evaluation_dtype_name!r}.")
    with open(run_dir / "metadata.yaml") as handle:
        metadata = yaml.safe_load(handle)
    with open(run_dir / "summary.yaml") as handle:
        training_summary = yaml.safe_load(handle)
    hyperparameters = metadata["hyperparameters"]
    contract_values = metadata["contract"]
    contract = DoubleBarrierContract(contract_values["K"], contract_values["lower_barrier"],
                                     contract_values["upper_barrier"], contract_values["r"], contract_values["sigma"],
                                     contract_values["T"])
    out_dir = run_dir / f"evaluation_{evaluation_dtype_name}"
    out_dir.mkdir(exist_ok=True)
    handler = logging.FileHandler(out_dir / "reevaluation.log", mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    previous_dtype = torch.get_default_dtype()
    try:
        logger.info(f"command: {' '.join(sys.argv)}")
        logger.info(f"host {socket.gethostname()}, python {sys.version.split()[0]}, torch {torch.__version__}, "
                    f"numpy {np.__version__}, CUDA available {torch.cuda.is_available()} (not used, CPU only), "
                    f"threads {torch.get_num_threads()}")
        logger.info(f"run {run_dir}: mode {metadata['mode']}, seed {metadata['seed']}, training dtype "
                    f"{hyperparameters['dtype']}, restored state of iteration {training_summary['best_iteration']}")
        torch.set_default_dtype(dtypes[evaluation_dtype_name])
        model = build_model(metadata["mode"], contract, hyperparameters["delta0"], hyperparameters["delta1_resolved"],
                            metadata["derived_seeds"]["model_initialisation"])
        state = torch.load(run_dir / "models" / "model_best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(dtypes[evaluation_dtype_name])
        parameter_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
        logger.info(f"weights of models/model_best.pt converted from {sorted({str(v.dtype) for v in state.values()})} "
                    f"to {parameter_dtypes}; evaluation dtype {torch.get_default_dtype()}")
        evaluation = evaluate_against_reference(model, contract, hyperparameters["corner_window"])
        greeks = evaluate_greeks_near_barriers(model, contract)
        boundary = double_barrier_boundary_constraint_violations(
            model, contract, smallest_distance=BOUNDARY_VIOLATION_SMALLEST_DISTANCE,
            corner_window=hyperparameters["corner_window"])
    finally:
        torch.set_default_dtype(previous_dtype)
    np.savez(out_dir / "evaluation.npz", **evaluation["arrays"])
    np.savez(out_dir / "greeks.npz", **greeks["arrays"])
    summary = {"mode": training_summary["mode"], "seed": training_summary["seed"],
               "iterations": training_summary["iterations"],
               "best_validation_loss": training_summary["best_validation_loss"],
               "best_iteration": training_summary["best_iteration"], "evaluation_dtype": evaluation_dtype_name,
               "training_dtype": hyperparameters["dtype"], "evaluated_state": "models/model_best.pt",
               "penalty_weights": penalty_weights_of_run(metadata),
               "evaluation_grid": training_summary["evaluation_grid"],
               "price": evaluation["metrics"], "greeks": greeks["metrics"], "boundary_violation": boundary}
    with open(out_dir / "summary.yaml", "w") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    for region, values in evaluation["metrics"]["pooled"].items():
        logger.info(f"  price, {region}: {values}")
    logger.info(f"  price, relative error at tau=1: {evaluation['metrics']['relative_error_at_tau_1']}")
    logger.info(f"  boundary violation: {boundary}")
    for region, values in greeks["metrics"]["pooled"].items():
        logger.info(f"  greeks, {region}: {values}")
    logger.info(f"written: {out_dir}")
    logger.removeHandler(handler)
    handler.close()
    return out_dir


def penalty_weights_of_run(metadata: dict) -> dict | None:
    """(lambda_T, lambda_d, lambda_u) of a mode-P run from its metadata; None in mode E."""
    if metadata["mode"] != "P":
        return None
    hyperparameters = metadata["hyperparameters"]
    return {"terminal": float(hyperparameters["penalty_terminal_weight"]),
            "lower_face": float(hyperparameters["penalty_lower_face_weight"]),
            "upper_face": float(hyperparameters["penalty_upper_face_weight"])}


def _run_metadata(run_dir: Path) -> dict | None:
    """metadata.yaml of a run directory, or of its parent for a re-evaluation folder."""
    for directory in (run_dir, run_dir.parent):
        if (directory / "metadata.yaml").exists():
            with open(directory / "metadata.yaml") as handle:
                return yaml.safe_load(handle)
    return None


def variant_label(summary: dict, run_dir: Path) -> tuple[tuple, str]:
    """Sort key and label of the variant of a run: 'Mode E', or 'Mode P' with its penalty weights."""
    if summary["mode"] == "E":
        return (0,), "Mode E"
    weights = summary.get("penalty_weights")
    if weights is None:
        metadata = _run_metadata(run_dir)
        weights = penalty_weights_of_run(metadata) if metadata is not None else None
    if weights is None:
        return (1,), "Mode P"
    values = (weights["terminal"], weights["lower_face"], weights["upper_face"])
    if len(set(values)) == 1:
        return (1, values), f"Mode P, lambda = {values[0]:g}"
    return (1, values), f"Mode P, (lambda_T, lambda_d, lambda_u) = ({values[0]:g}, {values[1]:g}, {values[2]:g})"


def _evaluation_dtype(summary: dict, run_dir: Path) -> str:
    """Dtype of Phi in the evaluation of a summary: its ``evaluation_dtype`` key, else the training dtype of the run."""
    if "evaluation_dtype" in summary:
        return summary["evaluation_dtype"]
    metadata_path = run_dir / "metadata.yaml"
    if metadata_path.exists():
        with open(metadata_path) as handle:
            return yaml.safe_load(handle)["hyperparameters"]["dtype"]
    return "unknown"


def _relative_error_at_tau_1(summary: dict, run_dir: Path) -> dict:
    """The relative-error metric of a summary, or, for a summary written before it existed, the same metric computed
    from the saved ``evaluation.npz`` of the run (no recomputation of the model)."""
    if "relative_error_at_tau_1" in summary["price"]:
        return summary["price"]["relative_error_at_tau_1"]
    return relative_error_at_level(dict(np.load(run_dir / "evaluation.npz")), RELATIVE_ERROR_TIME_TO_MATURITY)


def _interval(values: list) -> list:
    finite = [v for v in values if v is not None]
    return [min(finite), max(finite)] if finite else [None, None]


def aggregate_runs(run_dirs: list[Path], out_dir: Path | None) -> None:
    """Comparison of several runs (modes, seeds) from their summary.yaml files only: interval [min, max] over the
    runs of each mode for every pooled metric (and every per-level maximal error), a Markdown table, a figure."""
    summaries = []
    for run_dir in run_dirs:
        with open(run_dir / "summary.yaml") as handle:
            summary = yaml.safe_load(handle)
        summary["run_dir"] = str(run_dir)
        summary["evaluation_dtype"] = _evaluation_dtype(summary, run_dir)
        summary["price"]["relative_error_at_tau_1"] = _relative_error_at_tau_1(summary, run_dir)
        summary["variant_sort_key"], summary["variant"] = variant_label(summary, run_dir)
        summaries.append(summary)
    out_dir = out_dir or (script_data_dir(__file__) / f"comparison_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    # One group per variant (mode E; mode P per penalty weights), the seeds of a variant pooled into [min, max].
    sort_keys = {s["variant"]: s["variant_sort_key"] for s in summaries}
    modes = sorted(sort_keys, key=lambda label: sort_keys[label])
    by_mode = {mode: sorted((s for s in summaries if s["variant"] == mode), key=lambda s: s["seed"]) for mode in modes}
    pooled_rows, level_rows = {}, {}
    for mode, runs in by_mode.items():
        for family in ("price", "greeks"):
            for region, values in runs[0][family]["pooled"].items():
                for metric in ("l2_error", "relative_l2_error", "max_abs_error", "max_abs_reference"):
                    key = (family, region, metric)
                    pooled_rows.setdefault(key, {})[mode] = _interval([r[family]["pooled"][region][metric] for r in runs])
        for metric in ("max_relative_error", "l2_relative_error"):
            key = ("price", "relative_error_at_tau_1", metric)
            pooled_rows.setdefault(key, {})[mode] = _interval(
                [r["price"]["relative_error_at_tau_1"][metric] for r in runs])
        level_of_tau_1 = [index for index, row in enumerate(runs[0]["price"]["per_level"])
                          if math.isclose(row["time_to_maturity"], RELATIVE_ERROR_TIME_TO_MATURITY, rel_tol=1e-9)][0]
        pooled_rows.setdefault(("price", "whole_corridor_at_tau_1", "relative_l2_error"), {})[mode] = _interval(
            [r["price"]["per_level"][level_of_tau_1]["whole_corridor"]["relative_l2_error"] for r in runs])
        if all("boundary_violation" in r for r in runs):
            for face in ("lid", "lower_face", "upper_face"):
                for suffix in ("", "_outside_corner"):
                    key = ("boundary", face, f"max_abs_violation{suffix}")
                    pooled_rows.setdefault(key, {})[mode] = _interval(
                        [r["boundary_violation"][f"{face}_max_abs_violation{suffix}"] for r in runs])
            for level_index, row in enumerate(runs[0][family]["per_level"]):
                for region, values in row.items():
                    is_region = values is None or isinstance(values, dict)
                    if not is_region:  # time to maturity and face values: not regions
                        continue
                    key = (family, region, row["time_to_maturity"])
                    level_rows.setdefault(key, {})[mode] = _interval(
                        [r[family]["per_level"][level_index][region]["max_abs_error"]
                         if r[family]["per_level"][level_index][region] is not None else None for r in runs])
    evaluation_dtypes = sorted({s["evaluation_dtype"] for s in summaries})
    record = {"evaluation_dtypes": evaluation_dtypes, "variants": modes,
              "runs": {mode: [{"seed": r["seed"], "run_dir": r["run_dir"], "best_iteration": r["best_iteration"],
                               "best_validation_loss": r["best_validation_loss"],
                               "evaluation_dtype": r["evaluation_dtype"],
                               "relative_error_at_tau_1": r["price"]["relative_error_at_tau_1"]} for r in runs]
                       for mode, runs in by_mode.items()},
              "pooled_min_max": [{"family": k[0], "region": k[1], "metric": k[2], **v} for k, v in pooled_rows.items()],
              "per_level_max_abs_error_min_max": [{"family": k[0], "region": k[1], "time_to_maturity": k[2], **v}
                                                  for k, v in level_rows.items()]}
    with open(out_dir / "comparison_summary.yaml", "w") as handle:
        yaml.safe_dump(record, handle, sort_keys=False)

    def cell(value: list | None) -> str:
        return "-" if value is None or value[0] is None else f"[{value[0]:.3e}, {value[1]:.3e}]"
    header = "| Quantity | Region | Metric | " + " | ".join(
        f"{m}, [min, max] over seeds {[r['seed'] for r in by_mode[m]]}" for m in modes) + " |"
    dtype_line = f"Evaluation dtype of Phi and of its derivatives: {', '.join(evaluation_dtypes)}; reference in float64."
    relative_line = ("relative_error_at_tau_1: |Phi - V| / V on the level tau = 1 (t = 0), on the grid points strictly "
                     "inside the corridor (the two face points excluded); maximum, and L2 norm (integral of "
                     "(|Phi - V| / V)^2 ds)^(1/2) by the trapezoidal rule. whole_corridor_at_tau_1: "
                     "||Phi - V||_L2 / ||V||_L2 on the level tau = 1 (trapezoidal rule, same grid).")
    boundary_line = ("boundary: max |Phi(s,T) - (K-s)^+| on the lid, max |Phi(B_i,t)| on the faces, on the union of a "
                     f"geometric grid of the distance to the corner on [{BOUNDARY_VIOLATION_SMALLEST_DISTANCE:g}, .] and "
                     "a uniform grid (2001 points each), corners excluded; '_outside_corner': distance (lid) or time "
                     "to maturity (faces) larger than the corner window.")
    lines = [dtype_line, "", relative_line, "", boundary_line, "", header, "|---|---|---|" + "---|" * len(modes)]
    lines += [f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(cell(v.get(m)) for m in modes) + " |"
              for k, v in pooled_rows.items()]
    (out_dir / "comparison_table.md").write_text("\n".join(lines) + "\n")
    header = "| Quantity | Region | tau | " + " | ".join(f"{m}, max abs error [min, max]" for m in modes) + " |"
    lines = [dtype_line, "", header, "|---|---|---|" + "---|" * len(modes)]
    lines += [f"| {k[0]} | {k[1]} | {k[2]:.3g} | " + " | ".join(cell(v.get(m)) for m in modes) + " |"
              for k, v in sorted(level_rows.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))]
    (out_dir / "comparison_table_by_level.md").write_text("\n".join(lines) + "\n")

    regions = (("price", "lower_corner_window", "Price, lower corner window"),
               ("price", "upper_corner_window", "Price, upper corner window"),
               ("price", "outside_corner_windows", "Price, outside both windows"),
               ("greeks", "lower_strip_delta", "Delta, lower strip"), ("greeks", "upper_strip_delta", "Delta, upper strip"),
               ("greeks", "lower_strip_gamma", "Gamma, lower strip"), ("greeks", "upper_strip_gamma", "Gamma, upper strip"))
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.5))
    fig.subplots_adjust(bottom=0.25, hspace=0.35, wspace=0.3)
    penalty_variants = [m for m in modes if m.startswith("Mode P")]
    colours = {"Mode E": "tab:blue"}
    if len(penalty_variants) == 1:
        colours[penalty_variants[0]] = "tab:red"
    else:  # a sweep of the penalty weight: sequential palette along the sweep axis
        colours.update(zip(penalty_variants, plt.cm.viridis(np.linspace(0.0, 0.9, len(penalty_variants)))))
    for ax, (family, region, title) in zip(axes.ravel(), regions):
        for mode in modes:
            keys = sorted(k for k in level_rows if k[0] == family and k[1] == region)
            pairs = [(k[2], level_rows[k][mode]) for k in keys if level_rows[k][mode][0] is not None]
            if not pairs:
                continue
            levels = [p[0] for p in pairs]
            ax.fill_between(levels, [p[1][0] for p in pairs], [p[1][1] for p in pairs], color=colours.get(mode, "k"),
                            alpha=0.3, label=f"{mode}, [min, max] over {len(by_mode[mode])} seed(s)")
            ax.loglog(levels, [p[1][1] for p in pairs], color=colours.get(mode, "k"), lw=1.0)
            ax.loglog(levels, [p[1][0] for p in pairs], color=colours.get(mode, "k"), lw=1.0)
        ax.set_title(title)
        ax.set_xlabel(r"Time to maturity $\tau$")
        ax.set_ylabel("Maximal absolute error")
    axes.ravel()[-1].axis("off")
    legend = axes.ravel()[-1].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", fontsize=9)
    note = ("Modes E and P minimise different objectives (P adds three boundary penalties): their loss values are "
            "not comparable; the price and Greek errors are. Evaluation dtype of $\\Phi$ and of its derivatives: "
            f"{', '.join(evaluation_dtypes)}; reference in float64.")
    finalize_figure(fig, out_dir / "figures" / "errors_by_level_modes.png", legends=[legend],
                    formula=FORMULA_TEXT_MODE_E + "\n" + FORMULA_TEXT_MODE_P + "\n" + FORMULA_TEXT_REFERENCE + "\n"
                    + FORMULA_TEXT_GREEKS + "\n" + note, axes=list(axes.ravel()))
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
    parser.add_argument("--reevaluate", type=str, nargs="+", default=None, metavar="RUN_DIR",
                        help="Evaluate the restored state of finished runs again in --evaluation-dtype (weights "
                             "converted), into <run_dir>/evaluation_<dtype>/, without training.")
    parser.add_argument("--evaluation-dtype", choices=("float32", "float64"), default="float64",
                        help="Dtype of Phi, of its Greeks and of the grids for --reevaluate.")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.replot is not None or args.aggregate is not None or args.reevaluate is not None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
        logging.getLogger("matplotlib.mathtext").setLevel(logging.WARNING)
        if args.num_threads is not None:
            torch.set_num_threads(args.num_threads)
        if args.reevaluate is not None:
            for run_dir in args.reevaluate:
                reevaluate_run(Path(run_dir), args.evaluation_dtype)
        elif args.replot is not None:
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
    np.savez(out_dir / "evaluation.npz", **evaluation["arrays"])
    greeks = evaluate_greeks_near_barriers(model, contract)
    np.savez(out_dir / "greeks.npz", **greeks["arrays"])
    boundary = double_barrier_boundary_constraint_violations(
        model, contract, smallest_distance=BOUNDARY_VIOLATION_SMALLEST_DISTANCE, corner_window=args.corner_window)
    logger.info(f"  boundary violation of the restored state: {boundary}")
    for family, metrics in (("price", evaluation["metrics"]), ("greeks", greeks["metrics"])):
        for region, values in metrics["pooled"].items():
            logger.info(f"  {family}, {region}, pooled over the levels: {values}")
        for row in metrics["per_level"]:
            maxima = {k: (None if v is None else f"{v['max_abs_error']:.3e}") for k, v in row.items() if isinstance(v, dict)
                      or v is None}
            logger.info(f"  {family}, tau={row['time_to_maturity']:.3g}: maximal absolute errors {maxima}")
    summary = {"mode": args.mode, "seed": args.seed, "iterations": args.iters,
               "best_validation_loss": best["validation_loss"], "best_iteration": best["iteration"],
               "wall_clock_seconds": wall_clock, "seconds_per_iteration": wall_clock / max(iterations_done, 1),
               "number_of_parameters": number_of_parameters,
               "evaluation_grid": {"time_to_maturity_levels": list(EVALUATION_TIME_TO_MATURITY_LEVELS),
                                   "price": f"{EVALUATION_PRICE_POINTS} uniform points of [B_d, B_u] and "
                                            f"{SIMILARITY_POINTS_PER_BARRIER} points uniform in each similarity variable",
                                   "greek_strips": f"[B_d, B_d + {GREEK_STRIP_WIDTH}] and [B_u - {GREEK_STRIP_WIDTH}, B_u], "
                                                   f"{GREEK_STRIP_POINTS} uniform points and "
                                                   f"{SIMILARITY_POINTS_PER_BARRIER} in the similarity variable",
                                   "corner_window": args.corner_window},
               "penalty_weights": penalty_weights if args.mode == "P" else None,
               "price": evaluation["metrics"], "greeks": greeks["metrics"], "boundary_violation": boundary}
    with open(out_dir / "summary.yaml", "w") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    with open(out_dir / "history.yaml", "w") as handle:
        yaml.safe_dump(history, handle, sort_keys=False)
    logger.info(f"summary -> {(out_dir / 'summary.yaml').resolve()}")
    replot_run(out_dir)


if __name__ == "__main__":
    main()
