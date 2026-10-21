r"""Why the corner points are distributed in (xi, log tau) and not uniformly in a corner window: the
three collocation laws of the learned similarity profile E_theta', decade by decade of the time to
maturity tau = T - t.

Laws compared (each with n_f = 4096 points per batch):

- ``uniform``: uniform on Q = (B, s_inf) x (0, T) (no ``--corner-sampling``);
- ``triangle``: half uniform on Q, half uniform on the ell^1 triangle {(s-B)+(T-t) <= 0.1}
  (``--corner-sampling --corner-sampling-law l1_triangle``), weights u/m;
- ``similarity``: half uniform on Q, half with tau log-uniform on [1e-6, T] and xi uniform on [0, 5]
  (``--corner-sampling``), weights u/m.

Measured, with no training:

1. the transition layer of the exact price (closed form): V_DO(., T - tau) against s - B and against
   the similarity variable xi = ln(s/B)/(sigma sqrt(2 tau)), for several tau;
2. the number of points per decade of tau: expected, from the densities of the three laws, and
   counted on the first 100 training batches of the seed-0 runs (exact replay of the generator of role
   ``sampler``), and the first batch of each law;
3. for given states of E_theta' (snapshot ``run_dir@iteration``, or ``initial@seed`` for the state at
   initialisation, rebuilt from the seeds of the run), on the common fixed validation set
   (derive_seed(0, "validation_set"), 65536 points of the similarity mixture, weights w = u/m):

   - the contribution of each decade d of tau to the interior objective,
     J_d = (1/N) sum_j w_j R_j^2 1_d(tau_j), an unbiased estimate of int_{Q, tau in d} u R^2;
   - the second moment of the single-point estimator under each law, restricted to the decade,
     E_S[(w_S R^2)^2 1_d], estimated on the same set by (1/N) sum_j w_j w_S(x_j)^2 / w_j ... namely
     uniform: (1/N) sum w R^4; similarity: (1/N) sum w^2 R^4; triangle: (1/N) sum w w_T R^4. For a
     batch of n_f points with fixed group sizes, the variance of the batch loss is at most this
     second moment divided by n_f;
   - for the leading-order prediction at initialisation (Lambda_theta' = Lambda_0, defect integral
     I = 1/2): J_d = u Delta^2 B sigma sqrt(2) I / 16 * 2 (tau_1^{-1/2} - tau_2^{-1/2}) on the decade
     [tau_1, tau_2] (methodology section 18, Propositions 6 and 8 of the note);

4. for the same states, the per-batch gradient of the batch loss on the first 100 training batches of
   each law: trace of the covariance, norm of the mean, relative noise sqrt(trace)/||mean||, on
   theta' (profile network) and theta (backbone), and the standard deviation of the batch loss;
5. from the results of ``compare_corner_treatments_on_fixed_validation_set.py`` (``--comparison-results``),
   the price, Delta and Gamma errors of the restored states of the three E_theta' groups against tau.

Outputs (``data/compare_corner_sampling_laws_by_time_to_maturity_decade/<timestamp>/``): ``results.pt``,
``summary.yaml``, ``analysis.log`` and ``figures/``. ``--replot <out_dir>`` rebuilds the figures from
``results.pt`` alone.

Usage:
    python3 experiments/python_scripts/exp_barrier_option/diagnostic_scripts/compare_corner_sampling_laws_by_time_to_maturity_decade.py \
        --comparison-results data/compare_corner_treatments_on_fixed_validation_set/<out_dir>/results.pt
"""
from __future__ import annotations

import argparse
import logging
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learning_option_pricing.pricing.barrier import reiner_rubinstein_down_and_out_put  # noqa: E402
from learning_option_pricing.pricing.corner_similarity_sampling import CornerSimilaritySampling  # noqa: E402
from learning_option_pricing.pricing.corner_triangle_sampling import CornerTriangleSampling  # noqa: E402
from learning_option_pricing.pricing.terminal import bsm_operator  # noqa: E402
from learning_option_pricing.utils.figure_layout import finalize_figure  # noqa: E402
from learning_option_pricing.utils.run_context import find_repo_root, get_git_metadata, script_data_dir  # noqa: E402
from pilot_down_and_out_put import (  # noqa: E402
    DEFAULT_VALIDATION_SET_SIZE, DEVICE, VALIDATION_CHUNK_SIZE, build_model, compute_loss, derive_seed,
    draw_validation_set, load_trained_model, read_run_metadata, sample_collocation, validation_loss,
)

logger = logging.getLogger("compare_corner_sampling_laws_by_time_to_maturity_decade")

K, B, R, SIGMA, T, S_INF = 1.0, 0.6, 0.03, 0.3, 1.0, 3.0
JUMP = K - B
BATCH_SIZE = 4096
CORNER_FRACTION = 0.5
TRIANGLE_SIZE = 0.1
NUMBER_OF_BATCHES = 100
DECADE_EDGES = 10.0 ** np.arange(-6, 1)  # [1e-6, 1e-5, ..., 1]
#: Defect integral I = int (Lambda'' + 2 xi Lambda')^2 of Lambda_0 = 1 - exp(-xi) (methodology section 18).
INITIAL_PROFILE_DEFECT_INTEGRAL = 0.5
LAWS = ("uniform", "triangle", "similarity")
LAW_DISPLAY = {
    "uniform": {"label": "Uniform on $Q$", "colour": "#D55E00"},
    "triangle": {"label": r"Half uniform on the $\ell^1$ triangle $\{(s-B)+(T-t)\leq0.1\}$", "colour": "#CC79A7"},
    "similarity": {"label": r"Half in $(\xi,\ln\tau)$: corner sampler", "colour": "#E69F00"},
}
COMPARISON_GROUPS = {"uniform": ("learned_similarity_profile", "uniform"),
                     "triangle": ("learned_similarity_profile", "triangle"),
                     "similarity": ("learned_similarity_profile", "corner")}
RUN_DIRECTORY_PATTERNS = {  # seed-0 runs of the three laws (E_theta', far field, 50000 iterations)
    "uniform": "data/pilot_down_and_out_put/20261013_001259_iters50000_eps0_seed0_learnedprofile_blackscholes_d00.1_d10.3_w32_l2_farfield",
    "triangle": "data/pilot_down_and_out_put/20261020_014500_iters50000_eps0_seed0_learnedprofile_blackscholes_d00.1_d10.3_w32_l2_farfield_cornersampling0.5_l1triangle0.1",
    "similarity": "data/pilot_down_and_out_put/20261013_001259_iters50000_eps0_seed0_learnedprofile_blackscholes_d00.1_d10.3_w32_l2_farfield_cornersampling0.5",
}
DEFAULT_STATES = ["initial@0", "uniform@2000", "triangle@47000", "similarity@42000"]

SIMILARITY_SAMPLING = CornerSimilaritySampling(barrier=B, truncation_price=S_INF, maturity=T, volatility=SIGMA,
                                               corner_fraction=CORNER_FRACTION)
TRIANGLE_SAMPLING = CornerTriangleSampling(barrier=B, truncation_price=S_INF, maturity=T, triangle_size=TRIANGLE_SIZE,
                                           corner_fraction=CORNER_FRACTION)


# ---------------------------------------------------------------------------
# Batches of the three laws, replayed from the training generator
# ---------------------------------------------------------------------------

def draw_batch(law: str, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """One training batch of ``law``, exactly as the pilot draws it (s, t on DEVICE, requiring grad)."""
    if law == "uniform":
        s, t = sample_collocation(BATCH_SIZE, B, S_INF, T, generator)
        return s, t, None
    sampling = SIMILARITY_SAMPLING if law == "similarity" else TRIANGLE_SAMPLING
    s, t, weights, _ = sampling.sample_mixture(BATCH_SIZE, generator, torch.get_default_dtype())
    return s.to(DEVICE).requires_grad_(True), t.to(DEVICE).requires_grad_(True), weights.to(DEVICE)


def training_generator() -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(derive_seed(0, "sampler"))
    return generator


def expected_points_per_decade(law: str) -> np.ndarray:
    """Expected number of points of one batch in each decade of tau, from the densities of the law."""
    number_of_corner_points = int(round(CORNER_FRACTION * BATCH_SIZE))
    lower, upper = DECADE_EDGES[:-1], DECADE_EDGES[1:]
    if law == "uniform":
        return BATCH_SIZE * (upper - lower) / T
    uniform_part = (BATCH_SIZE - number_of_corner_points) * (upper - lower) / T
    if law == "triangle":
        delta = TRIANGLE_SIZE
        cumulative = lambda tau: (2.0 / delta**2) * (delta * np.minimum(tau, delta) - np.minimum(tau, delta) ** 2 / 2.0)  # noqa: E731
        return uniform_part + number_of_corner_points * (cumulative(upper) - cumulative(lower))
    slope = math.log(S_INF / B) / (SIGMA * math.sqrt(2.0) * SIMILARITY_SAMPLING.similarity_variable_max)
    normalisation = SIMILARITY_SAMPLING.acceptance_probability() * SIMILARITY_SAMPLING.log_time_range()
    corner_part = []
    for tau_lower, tau_upper in zip(lower, upper):
        log_tau = np.linspace(math.log(tau_lower), math.log(tau_upper), 20001)
        integrand = np.minimum(1.0, slope * np.exp(-log_tau / 2.0))  # acceptance given tau, against d ln tau
        corner_part.append(np.trapezoid(integrand, log_tau) / normalisation)
    return uniform_part + number_of_corner_points * np.array(corner_part)


def layer_width(tau: np.ndarray) -> np.ndarray:
    """Width in s - B of the corner layer {0 <= xi <= xi_max} at time to maturity tau (capped at s_inf - B)."""
    return np.minimum(B * (np.exp(SIMILARITY_SAMPLING.similarity_variable_max * SIGMA * np.sqrt(2.0 * tau)) - 1.0), S_INF - B)


def expected_points_in_layer_per_decade(law: str) -> np.ndarray:
    """Expected number of points of one batch with 0 <= xi <= xi_max in each decade of tau."""
    number_of_corner_points = int(round(CORNER_FRACTION * BATCH_SIZE))
    number_of_uniform_points = BATCH_SIZE if law == "uniform" else BATCH_SIZE - number_of_corner_points
    counts = []
    for tau_lower, tau_upper in zip(DECADE_EDGES[:-1], DECADE_EDGES[1:]):
        tau = np.exp(np.linspace(math.log(tau_lower), math.log(tau_upper), 20001))
        count = number_of_uniform_points * np.trapezoid(layer_width(tau) / ((S_INF - B) * T), tau)
        if law == "triangle":
            delta = TRIANGLE_SIZE
            inside = np.clip(np.minimum(layer_width(tau), delta - tau), 0.0, None)
            count += number_of_corner_points * np.trapezoid((2.0 / delta**2) * inside, tau)
        counts.append(count)
    counts = np.array(counts)
    if law == "similarity":  # every accepted corner point has xi <= xi_max
        counts += expected_points_per_decade("similarity") - expected_points_per_decade("uniform") * 0.5
    return counts


# ---------------------------------------------------------------------------
# States of E_theta'
# ---------------------------------------------------------------------------

def load_state(specification: str, repo_root: Path):
    """``initial@<master seed>``: the state at initialisation, rebuilt from the seeds of the run (the
    three laws share it at equal seed); ``<law>@<iteration>``: a snapshot of the seed-0 run of that law."""
    name, value = specification.split("@")
    meta = read_run_metadata(repo_root / RUN_DIRECTORY_PATTERNS["similarity"])
    if name == "initial":
        seed = int(value)
        hyper = meta["hyperparameters"]
        model = build_model(K, B, T, 0.0, derive_seed(seed, "model_init"), black_scholes_payoff=True, r=R, sigma=SIGMA,
                            s_inf=S_INF, far_field_dirichlet=True, corner_treatment="learned_similarity_profile",
                            subtraction_terminal_profile="black_scholes", enrichment_delta0=hyper["enrichment_delta0"],
                            enrichment_delta1=hyper["enrichment_delta1"],
                            similarity_profile_seed=derive_seed(seed, "similarity_profile_init")).to(DEVICE)
        return model, {"state": specification, "description": f"initialisation, master seed {seed}"}
    run_directory = repo_root / RUN_DIRECTORY_PATTERNS[name]
    meta = read_run_metadata(run_directory)
    model = load_trained_model(run_directory, 0.0, meta)
    path = run_directory / "models" / "snapshots_eps0" / f"model_iter{int(value):06d}.pt"
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model, {"state": specification, "description": f"{name} law, seed 0, iteration {value}", "snapshot": str(path)}


def residual_per_point(model, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """R = L^BS Phi_theta at every point, by the two-term route of compute_loss (chunks of 8192)."""
    values = []
    for start in range(0, s.numel(), VALIDATION_CHUNK_SIZE):
        s_chunk = s[start:start + VALIDATION_CHUNK_SIZE].clone().requires_grad_(True)
        t_chunk = t[start:start + VALIDATION_CHUNK_SIZE].clone().requires_grad_(True)
        x = torch.stack([s_chunk, t_chunk], dim=1)
        neural_manifold = model.forward_neural_manifold(x).squeeze()
        residual = bsm_operator(neural_manifold, s_chunk, t_chunk, R, 0.0, SIGMA)
        with torch.no_grad():
            residual = residual + model.g2.black_scholes_residual(s_chunk.detach(), t_chunk.detach(), R, SIGMA)
        values.append(residual.detach().double().cpu())
    return torch.cat(values)


def decade_index(tau: torch.Tensor) -> torch.Tensor:
    """Index of the decade of tau (0 for [1e-6, 1e-5), ..., 5 for [0.1, 1]); -1 below 1e-6."""
    index = torch.floor(torch.log10(tau) + 6.0).long()
    return torch.where(tau < 1e-6, torch.full_like(index, -1), torch.clamp(index, max=5))


def decade_analysis(model, validation_set: dict) -> dict:
    s, t, weights = validation_set["s"], validation_set["t"], validation_set["weights"].double().cpu()
    residual = residual_per_point(model, s, t)
    tau = T - t.double().cpu()
    triangle_weights = TRIANGLE_SAMPLING.importance_weights(s.double().cpu(), tau, 0.5)
    index = decade_index(tau)
    size = s.numel()
    squared = residual**2
    rows = {"objective": [], "second_moment_uniform": [], "second_moment_triangle": [], "second_moment_similarity": [],
            "number_of_validation_points": []}
    for decade in range(-1, 6):
        mask = (index == decade).double()
        rows["objective"].append(float((weights * squared * mask).sum() / size))
        rows["second_moment_uniform"].append(float((weights * squared**2 * mask).sum() / size))
        rows["second_moment_similarity"].append(float((weights**2 * squared**2 * mask).sum() / size))
        rows["second_moment_triangle"].append(float((weights * triangle_weights * squared**2 * mask).sum() / size))
        rows["number_of_validation_points"].append(int(mask.sum()))
    total_objective = float((weights * squared).mean())
    check = validation_loss(model, validation_set, R, SIGMA)
    if abs(total_objective - check) > 1e-4 * abs(check):
        raise RuntimeError(f"per-point residual inconsistent with validation_loss: {total_objective} vs {check}")
    rows["decades"] = ["tau < 1e-6"] + [f"[1e{k}, 1e{k + 1})" for k in range(-6, 0)]
    rows["total_objective"] = total_objective
    return rows


def gradient_noise(model) -> dict:
    """Per-batch gradients on theta' and theta over the first NUMBER_OF_BATCHES training batches of each law."""
    groups = {"theta_prime_profile_network": list(model.g2.similarity_profile_network.parameters()),
              "theta_backbone": list(model.resnet.parameters())}
    measured = {}
    for law in LAWS:
        generator = training_generator()
        gradients = {name: [] for name in groups}
        losses, counts, layer_counts = [], np.zeros(len(DECADE_EDGES) - 1), np.zeros(len(DECADE_EDGES) - 1)
        for _ in range(NUMBER_OF_BATCHES):
            s, t, weights = draw_batch(law, generator)
            tau = (T - t.detach().double().cpu()).numpy()
            counts += np.histogram(tau, bins=DECADE_EDGES)[0]
            xi = np.log(s.detach().double().cpu().numpy() / B) / (SIGMA * np.sqrt(2.0 * tau))
            in_layer = xi <= SIMILARITY_SAMPLING.similarity_variable_max
            layer_counts += np.histogram(tau[in_layer], bins=DECADE_EDGES)[0]
            model.zero_grad()
            loss = compute_loss(model, s, t, R, SIGMA, weights)
            loss.backward()
            losses.append(float(loss.detach()))
            for name, parameters in groups.items():
                gradients[name].append(torch.cat([p.grad.detach().reshape(-1).double().cpu() for p in parameters]))
        measured[law] = {"batch_loss_mean": float(np.mean(losses)), "batch_loss_standard_deviation": float(np.std(losses, ddof=1)),
                         "batch_loss_minimum": float(np.min(losses)), "batch_loss_maximum": float(np.max(losses)),
                         "points_per_decade_measured": (counts / NUMBER_OF_BATCHES).tolist(),
                         "points_in_layer_per_decade_measured": (layer_counts / NUMBER_OF_BATCHES).tolist()}
        for name in groups:
            stacked = torch.stack(gradients[name])
            mean = stacked.mean(dim=0)
            trace = float(((stacked - mean) ** 2).sum(dim=1).sum() / (NUMBER_OF_BATCHES - 1))
            measured[law][name] = {"trace_of_covariance": trace, "norm_of_mean": float(mean.norm()),
                                   "relative_noise": math.sqrt(trace) / float(mean.norm())}
    return measured


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

FORMULA_LAWS = (r"$\xi=\ln(s/B)/(\sigma\sqrt{2\tau})$, $\tau=T-t$;  laws of one batch ($n_f=4096$): uniform on $Q=(B,s_\infty)\times(0,T)$;  "
                r"triangle: 2048 uniform on $Q$ + 2048 uniform on $\{(s-B)+(T-t)\leq0.1\}$;  corner: 2048 uniform on $Q$ + 2048 with "
                r"$\tau$ log-uniform on $[10^{-6},1]$, $\xi$ uniform on $[0,5]$")


def plot_transition_layer(path: Path) -> dict:
    taus = [1e-6, 1e-4, 1e-2, 1e-1]
    colours = plt.cm.viridis(np.linspace(0.0, 0.85, len(taus)))
    distance = torch.logspace(-6, math.log10(S_INF - B), 2000, dtype=torch.float64)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    curves = {}
    for tau, colour in zip(taus, colours):
        s = B + distance
        price = reiner_rubinstein_down_and_out_put(s, K, B, R, SIGMA, torch.full_like(s, tau))
        xi = torch.log(s / B) / (SIGMA * math.sqrt(2.0 * tau))
        width = B * math.sqrt(2.0 * tau) * SIGMA
        axes[0].semilogx(distance.numpy(), price.numpy(), color=colour, lw=1.8,
                         label=rf"$\tau={tau:g}$: layer width $B\sigma\sqrt{{2\tau}}={width:.1e}$")
        inside = xi <= 5.0
        axes[1].plot(xi[inside].numpy(), (price[inside] / JUMP).numpy(), color=colour, lw=1.8)
        curves[tau] = {"distance_to_barrier": distance, "price": price, "xi": xi}
    xi_grid = np.linspace(0.0, 5.0, 500)
    axes[1].plot(xi_grid, torch.erf(torch.from_numpy(xi_grid)).numpy(), color="black", lw=1.2, linestyle="--",
                 label=r"$\mathrm{erf}(\xi)$ (short-time limit)")
    axes[0].set_xlabel(r"Distance to the barrier $s-B$")
    axes[0].set_ylabel(r"Exact price $V_{DO}(s,T-\tau)$")
    axes[0].set_title("The corner layer in the price variable")
    axes[1].set_xlabel(r"Similarity variable $\xi=\ln(s/B)/(\sigma\sqrt{2\tau})$")
    axes[1].set_ylabel(r"$V_{DO}/\Delta$, $\Delta=K-B$")
    axes[1].set_title("The same curves in the similarity variable")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    handles, labels = axes[0].get_legend_handles_labels()
    handles2, labels2 = axes[1].get_legend_handles_labels()
    legend = fig.legend(handles + handles2, labels + labels2, loc="upper center", bbox_to_anchor=(0.5, 0.2), ncol=3, fontsize=8)
    fig.subplots_adjust(bottom=0.38, wspace=0.22)
    finalize_figure(fig, path, legends=[legend], axes=list(axes),
                    formula=r"$V_{DO}$: Reiner-Rubinstein closed form, $K=1$, $B=0.6$, $r=0.03$, $\sigma=0.3$;  "
                            r"$\xi=\ln(s/B)/(\sigma\sqrt{2\tau})$; the transition from 0 to $\Delta$ occurs at $\xi$ of order 1, i.e. "
                            r"at $s-B$ of order $B\sigma\sqrt{2\tau}$")
    return {"taus": taus}


def plot_batches_and_counts(results: dict, path: Path) -> None:
    fig = plt.figure(figsize=(16, 9.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.9], hspace=0.42, wspace=0.42)
    for column, law in enumerate(LAWS):
        ax = fig.add_subplot(grid[0, column])
        batch = results["first_batches"][law]
        tau_grid = np.logspace(-6.5, 0, 400)
        ax.fill_betweenx(tau_grid, 1e-7, B * (np.exp(2.0 * SIGMA * np.sqrt(2.0 * tau_grid)) - 1.0), color="grey", alpha=0.25,
                         lw=0, label=r"Corner layer $0\leq\xi\leq2$")
        ax.scatter(np.maximum(batch["distance_to_barrier"], 1e-7), batch["tau"], s=2, color=LAW_DISPLAY[law]["colour"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-7, S_INF - B)
        ax.set_ylim(10**-6.5, 1.0)
        ax.set_xlabel(r"$s-B$")
        ax.set_ylabel(r"$\tau=T-t$")
        ax.set_title(LAW_DISPLAY[law]["label"].replace(r" $\{(s-B)+(T-t)\leq0.1\}$", "") + "\n(first training batch, seed 0)", fontsize=10)
        ax.grid(alpha=0.3, which="both")
    centres = np.sqrt(DECADE_EDGES[:-1] * DECADE_EDGES[1:])
    bottom_axes = [fig.add_subplot(grid[1, 0:1]), fig.add_subplot(grid[1, 1:2])]
    for ax, suffix, title in ((bottom_axes[0], "", "All points of the batch"),
                              (bottom_axes[1], "_in_layer", r"Points in the corner layer $0\leq\xi\leq5$")):
        for law in LAWS:
            display = LAW_DISPLAY[law]
            expected = np.array(results["points_per_decade"][law]["expected" + suffix])
            ax.loglog(centres[expected > 0], expected[expected > 0], color=display["colour"], lw=1.8, marker="o",
                      label=display["label"] + ": expected (density)")
            measured = np.array(results["points_per_decade"][law]["measured" + suffix])
            ax.loglog(centres[measured > 0], measured[measured > 0], color=display["colour"], linestyle="none", marker="x",
                      ms=9, label=display["label"] + f": counted on {NUMBER_OF_BATCHES} training batches")
        ax.set_xticks(centres)
        ax.set_xticklabels([f"$10^{{{k}}}$" for k in range(-6, 0)])
        ax.set_xlabel(r"Decade $[\tau_1,10\tau_1]$ of $\tau$, labelled by $\tau_1$")
        ax.set_ylabel("Points per batch in the decade")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
    legend = bottom_axes[1].legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=8)
    fig.subplots_adjust(right=0.66, bottom=0.2, top=0.92)
    finalize_figure(fig, path, legends=[legend],
                    formula=FORMULA_LAWS + "\n" + r"Grey band (top): corner layer $0\leq\xi\leq2$, i.e. $0\leq s-B\leq B(e^{2\sigma\sqrt{2\tau}}-1)$;  "
                    r"points with $s-B<10^{-7}$ drawn at $10^{-7}$")


ZOOM_DISTANCE_TO_BARRIER = 0.01
ZOOM_TIME_TO_MATURITY = 1e-3


def plot_batches_in_linear_scale(results: dict, path: Path) -> None:
    """The first training batch of each law in linear axes: the whole domain, then a zoom on the corner."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.0))
    tau_grid = np.linspace(0.0, 1.0, 2001)
    layer_edge = B * (np.exp(2.0 * SIGMA * np.sqrt(2.0 * tau_grid)) - 1.0)
    for column, law in enumerate(LAWS):
        batch = results["first_batches"][law]
        distance, tau = batch["distance_to_barrier"], batch["tau"]
        colour = LAW_DISPLAY[law]["colour"]
        title = LAW_DISPLAY[law]["label"].replace(r" $\{(s-B)+(T-t)\leq0.1\}$", "")
        for row, (distance_max, tau_max) in enumerate(((S_INF - B, T), (ZOOM_DISTANCE_TO_BARRIER, ZOOM_TIME_TO_MATURITY))):
            ax = axes[row, column]
            inside = (distance <= distance_max) & (tau <= tau_max)
            ax.scatter(distance[inside], tau[inside], s=2 if row == 0 else 8, color=colour)
            ax.plot(layer_edge, tau_grid, color="black", lw=1.0, linestyle=":", label=r"Edge of the layer $\xi=2$")
            ax.set_xlim(0.0, distance_max)
            ax.set_ylim(0.0, tau_max)
            ax.set_xlabel(r"$s-B$")
            ax.set_ylabel(r"$\tau=T-t$")
            ax.grid(alpha=0.3)
            scope = "whole domain" if row == 0 else rf"zoom $s-B\leq{distance_max:g}$, $\tau\leq{tau_max:g}$"
            ax.set_title(f"{title}\n{scope}: {int(inside.sum())} of {distance.size} points", fontsize=10)
    legend = axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.subplots_adjust(hspace=0.45, wspace=0.3, bottom=0.16)
    finalize_figure(fig, path, legends=[legend], axes=list(axes.ravel()),
                    formula=FORMULA_LAWS + "\n" + r"Linear axes; first training batch of each law, seed 0 (sampler seed "
                    r"599362081); dotted: $s-B=B(e^{2\sigma\sqrt{2\tau}}-1)$, edge of the layer $0\leq\xi\leq2$")


def plot_objective_by_decade(results: dict, path: Path) -> None:
    centres = np.sqrt(DECADE_EDGES[:-1] * DECADE_EDGES[1:])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    state_colours = {"initial": "#000000", "uniform": LAW_DISPLAY["uniform"]["colour"],
                     "triangle": LAW_DISPLAY["triangle"]["colour"], "similarity": LAW_DISPLAY["similarity"]["colour"]}
    for specification, analysis in results["states"].items():
        name = specification.split("@")[0]
        objective = np.array(analysis["decades"]["objective"][1:])
        axes[0].loglog(centres, objective, color=state_colours[name], lw=1.8, marker="o",
                       label=analysis["description"])
    prediction = np.array(results["leading_order_prediction_at_initialisation"])
    axes[0].loglog(centres, prediction, color="black", lw=1.2, linestyle="--",
                   label=r"Leading order at initialisation: $\propto I\,\tau^{-1/2}$, $I=1/2$")
    axes[0].set_ylabel(r"Contribution of the decade to $\mathcal{J}=\int_Q u\,R^2$")
    axes[0].set_title(r"Where the interior objective lies, decade by decade of $\tau$")
    state = results["variance_state"]
    analysis = results["states"][state]
    for law in LAWS:
        moments = np.array(analysis["decades"][f"second_moment_{law}"][1:])
        axes[1].loglog(centres, moments, color=LAW_DISPLAY[law]["colour"], lw=1.8, marker="o", label=LAW_DISPLAY[law]["label"])
    axes[1].set_ylabel(r"$\mathbb{E}_S[(w_S R^2)^2\,\mathbf{1}_{\tau\in d}]$ (one point)")
    axes[1].set_title("Second moment of the single-point estimator, by law\n(state: " + analysis["description"] + ")")
    for ax in axes:
        ax.set_xticks(centres)
        ax.set_xticklabels([f"[1e{k},1e{k + 1}]" for k in range(-6, 0)], fontsize=8)
        ax.set_xlabel(r"Decade $d$ of the time to maturity $\tau$")
        ax.grid(alpha=0.3, which="both")
    legend_left = axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    legend_right = axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    fig.subplots_adjust(bottom=0.42, wspace=0.25)
    finalize_figure(fig, path, legends=[legend_left, legend_right], axes=list(axes),
                    formula=r"$R=\mathcal{L}^{BS}\Phi_\theta$; estimates on ONE fixed set of 65536 points of the corner mixture, $w=u/m$:  "
                            r"$\mathcal{J}_d=\frac{1}{N}\sum_j w_jR_j^2\mathbf{1}_d$;  uniform: $\frac{1}{N}\sum wR^4\mathbf{1}_d$, "
                            r"corner: $\frac{1}{N}\sum w^2R^4\mathbf{1}_d$, triangle: $\frac{1}{N}\sum w\,w_TR^4\mathbf{1}_d$"
                            "\n" + r"Leading order: $\mathcal{J}_d=\frac{u\Delta^2B\sigma\sqrt{2}\,I}{16}\,2(\tau_1^{-1/2}-\tau_2^{-1/2})$ on "
                            r"$d=[\tau_1,\tau_2]$, $I=\int_0^\infty(\Lambda''+2\xi\Lambda')^2d\xi$ ($=1/2$ for $\Lambda_0=1-e^{-\xi}$)")


def plot_errors_by_law(results: dict, path: Path) -> None:
    comparison = results["comparison"]
    metrics = [("max_abs_error", r"$\max_s|\Phi_\theta-V_{DO}|$"),
               ("relative_delta_error", r"Relative Delta error"),
               ("relative_gamma_error", r"Relative Gamma error")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (metric, ylabel) in zip(axes, metrics):
        for law in LAWS:
            entry = comparison[law]
            tau = entry["tau"]
            values = np.array(entry[metric])
            ax.fill_between(tau, values.min(axis=0), values.max(axis=0), color=LAW_DISPLAY[law]["colour"], alpha=0.18, lw=0)
            ax.loglog(tau, np.median(values, axis=0), color=LAW_DISPLAY[law]["colour"], lw=1.8, marker="o", ms=3,
                      label=LAW_DISPLAY[law]["label"])
        ax.set_xlabel(r"Time to maturity $\tau$")
        ax.set_ylabel(ylabel + " on the slice")
        ax.grid(alpha=0.3, which="both")
    legend = axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=3,
                            title="Median of 5 seeds; band: min-max", title_fontsize=8)
    fig.subplots_adjust(bottom=0.4, wspace=0.3)
    finalize_figure(fig, path, legends=[legend], axes=list(axes),
                    formula=r"$E_{\theta'}$, 50000 iterations, restored state selected on the common validation set; per slice of the "
                            r"geometric grid $\tau=10^{-6},\dots,1$: 200 points uniform in $\xi\in[0,5]$ + 100 on the rest of $(B,s_\infty]$"
                            "\n" + r"relative errors: $\max_s|\partial\Phi_\theta-\partial V_{DO}|/\max_s|\partial V_{DO}|$ with "
                            r"$\partial=\partial_s,\partial_{ss}$ (automatic derivatives), $s=B$ excluded")


def write_figures(results: dict, out_dir: Path) -> None:
    figures = out_dir / "figures"
    figures.mkdir(exist_ok=True)
    plot_transition_layer(figures / "corner_layer_in_price_and_similarity_variable.png")
    plot_batches_and_counts(results, figures / "batches_and_points_per_decade.png")
    plot_batches_in_linear_scale(results, figures / "batches_in_linear_scale.png")
    plot_objective_by_decade(results, figures / "objective_and_second_moment_by_decade.png")
    if results.get("comparison"):
        plot_errors_by_law(results, figures / "errors_against_time_to_maturity_by_law.png")
    logger.info(f"Figures written to {figures}")


# ---------------------------------------------------------------------------

def leading_order_prediction() -> list[float]:
    uniform_density = 1.0 / ((S_INF - B) * T)
    constant = uniform_density * JUMP**2 * B * SIGMA * math.sqrt(2.0) * INITIAL_PROFILE_DEFECT_INTEGRAL / 16.0
    return [constant * 2.0 * (lower**-0.5 - upper**-0.5) for lower, upper in zip(DECADE_EDGES[:-1], DECADE_EDGES[1:])]


def read_comparison(path: Path) -> dict:
    comparison = torch.load(path, weights_only=False)
    by_law = {}
    for law, group in COMPARISON_GROUPS.items():
        runs = sorted((run for run in comparison["runs"] if (run["corner_treatment"], run["sampler"]) == group),
                      key=lambda run: run["seed"])
        slices = [run["selected"]["max_price_error_per_slice"] for run in runs]
        by_law[law] = {"seeds": [run["seed"] for run in runs], "tau": [entry["tau_effective"] for entry in slices[0]]}
        for metric in ("max_abs_error", "relative_delta_error", "relative_gamma_error"):
            by_law[law][metric] = [[entry[metric] for entry in run_slices] for run_slices in slices]
    return by_law


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--states", nargs="+", default=DEFAULT_STATES,
                        help="States of E_theta': 'initial@<seed>' or '<law>@<iteration>' (seed-0 run of that law).")
    parser.add_argument("--variance-state", type=str, default="uniform@2000",
                        help="State of the right panel of the decade figure (second moments by law).")
    parser.add_argument("--comparison-results", type=str, default=None,
                        help="results.pt of compare_corner_treatments_on_fixed_validation_set.py (errors by law).")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--replot", type=str, default=None, metavar="OUT_DIR")
    args = parser.parse_args()
    torch.set_num_threads(args.num_threads)
    repo_root = find_repo_root(Path(__file__).resolve())
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.replot) if args.replot else (Path(args.out_dir) if args.out_dir else
                                                      script_data_dir(__file__) / f"{timestamp}_seed0_batches{NUMBER_OF_BATCHES}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "analysis.log")])
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logger.info(f"Command: {' '.join(sys.argv)}")
    logger.info(f"Python {platform.python_version()}, PyTorch {torch.__version__}, CUDA "
                f"{torch.version.cuda if torch.cuda.is_available() else 'not available'}, host {platform.node()}, threads "
                f"{torch.get_num_threads()}; arguments {vars(args)}")
    if args.replot:
        results = torch.load(out_dir / "results.pt", weights_only=False)
        logger.info(f"--replot: results read from {out_dir / 'results.pt'}")
        write_figures(results, out_dir)
        return

    start = time.time()
    results = {"states": {}, "variance_state": args.variance_state, "points_per_decade": {}, "first_batches": {},
               "leading_order_prediction_at_initialisation": leading_order_prediction(),
               "sampler_seed": derive_seed(0, "sampler"), "validation_set_seed": derive_seed(0, "validation_set")}
    for law in LAWS:
        s, t, _ = draw_batch(law, training_generator())
        results["first_batches"][law] = {"distance_to_barrier": (s.detach().double().cpu() - B).numpy(),
                                        "tau": (T - t.detach().double().cpu()).numpy()}
        results["points_per_decade"][law] = {"expected": expected_points_per_decade(law).tolist(),
                                             "expected_in_layer": expected_points_in_layer_per_decade(law).tolist()}
        logger.info(f"[{law}] expected points per batch with xi <= 5 in the decades [1e-6,1e-5] ... [0.1,1]: "
                    + ", ".join(f"{value:.4g}" for value in results["points_per_decade"][law]["expected_in_layer"]))
        logger.info(f"[{law}] expected points per batch in the decades [1e-6,1e-5] ... [0.1,1]: "
                    + ", ".join(f"{value:.4g}" for value in results["points_per_decade"][law]["expected"]))
    validation_set = draw_validation_set(SIMILARITY_SAMPLING, DEFAULT_VALIDATION_SET_SIZE, derive_seed(0, "validation_set"))
    logger.info(f"Common validation set: seed {derive_seed(0, 'validation_set')}, statistics {validation_set['statistics']}")
    logger.info("Leading-order prediction at initialisation (I = 1/2), per decade: "
                + ", ".join(f"{value:.4g}" for value in results["leading_order_prediction_at_initialisation"]))
    for specification in args.states:
        model, information = load_state(specification, repo_root)
        state_start = time.time()
        information["decades"] = decade_analysis(model, validation_set)
        information["gradients"] = gradient_noise(model)
        results["states"][specification] = information
        logger.info(f"[{specification}] {information['description']}: objective {information['decades']['total_objective']:.4e}; "
                    "per decade (tau<1e-6, then [1e-6,1e-5] ... [0.1,1]): "
                    + ", ".join(f"{value:.3e}" for value in information["decades"]["objective"]))
        for law in LAWS:
            gradients = information["gradients"][law]
            logger.info(f"[{specification}] law {law}: second moment per decade "
                        + ", ".join(f"{value:.3e}" for value in information["decades"][f"second_moment_{law}"])
                        + f"; batch loss over {NUMBER_OF_BATCHES} training batches mean {gradients['batch_loss_mean']:.4e} "
                          f"std {gradients['batch_loss_standard_deviation']:.4e} range [{gradients['batch_loss_minimum']:.3e}, "
                          f"{gradients['batch_loss_maximum']:.3e}]; theta' gradient: trace of covariance "
                          f"{gradients['theta_prime_profile_network']['trace_of_covariance']:.4e}, relative noise "
                          f"{gradients['theta_prime_profile_network']['relative_noise']:.4f}; theta gradient: relative noise "
                          f"{gradients['theta_backbone']['relative_noise']:.4f}")
        logger.info(f"[{specification}] done in {time.time() - state_start:.0f}s")
    for law in LAWS:  # the training batches are the same for every state
        first_state_gradients = next(iter(results["states"].values()))["gradients"][law]
        results["points_per_decade"][law]["measured"] = first_state_gradients["points_per_decade_measured"]
        results["points_per_decade"][law]["measured_in_layer"] = first_state_gradients["points_in_layer_per_decade_measured"]
        logger.info(f"[{law}] points per batch with xi <= 5 counted on {NUMBER_OF_BATCHES} training batches: "
                    + ", ".join(f"{value:.4g}" for value in results["points_per_decade"][law]["measured_in_layer"]))
        logger.info(f"[{law}] points per batch counted on {NUMBER_OF_BATCHES} training batches: "
                    + ", ".join(f"{value:.4g}" for value in results["points_per_decade"][law]["measured"]))
    if args.comparison_results:
        results["comparison"] = read_comparison(repo_root / args.comparison_results)
        results["comparison_results"] = args.comparison_results
    torch.save(results, out_dir / "results.pt")
    logger.info(f"Results saved -> {out_dir / 'results.pt'} (wall-clock time {time.time() - start:.0f}s)")
    with open(out_dir / "summary.yaml", "w") as f:
        yaml.dump({"command": " ".join(sys.argv), "git": get_git_metadata(repo_root), "host": platform.node(),
                   "sampler_seed": results["sampler_seed"], "validation_set_seed": results["validation_set_seed"],
                   "points_per_decade": results["points_per_decade"],
                   "leading_order_prediction_at_initialisation": results["leading_order_prediction_at_initialisation"],
                   "states": {name: {"description": state["description"], "decades": state["decades"],
                                     "gradients": state["gradients"]} for name, state in results["states"].items()}},
                  f, sort_keys=False, default_flow_style=None)
    write_figures(results, out_dir)


if __name__ == "__main__":
    main()
