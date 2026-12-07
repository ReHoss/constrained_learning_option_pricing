"""Tests of test case 2 (double knock-out put): traces of the mode-E estimator, the reference price,
the autograd residual, the two-corner collocation mixture, and a smoke test of the experiment script.

Contract of the preparation document: K = 1, B_d = 0.6, B_u = 0.9, r = 0.03, sigma = 0.3, T = 1;
cutoff radii delta0 = 0.05, delta1 = (B_u - B_d)/2 = 0.15. All tests except the smoke test run in
float64.
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from learning_option_pricing.models.etcnn import ETCNN, InputNormalization
from learning_option_pricing.models.resnet import ResNet
from learning_option_pricing.pricing.barrier import reiner_rubinstein_down_and_out_put
from learning_option_pricing.pricing.double_barrier import (
    DoubleBarrierContract,
    DoubleBarrierCornerEnrichedExtension,
    TwoCornerTriangleSampling,
    double_barrier_boundary_constraint_violations,
    double_barrier_composite_distance,
)
from learning_option_pricing.pricing.double_barrier_reference import dko_put
from learning_option_pricing.pricing.terminal import bsm_operator


CONTRACT = DoubleBarrierContract(strike=1.0, lower_barrier=0.6, upper_barrier=0.9, rate=0.03, volatility=0.3,
                                 maturity=1.0)
DELTA0, DELTA1 = 0.05, 0.15
SCRIPT = Path(__file__).resolve().parents[2] / "experiments/python_scripts/exp_barrier_option/double_knock_out_put.py"


@pytest.fixture(autouse=True)
def _float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _estimator(network_seed: int) -> ETCNN:
    """Phi = E_d + E_u + h + d Psi with a randomly initialised ResNet Psi."""
    torch.manual_seed(network_seed)
    extension = DoubleBarrierCornerEnrichedExtension(CONTRACT, DELTA0, DELTA1)
    return ETCNN(resnet=ResNet(), g1=lambda s, t: double_barrier_composite_distance(s, t, CONTRACT), g2=extension,
                 normalizer=InputNormalization(CONTRACT.strike))


def _phi(model: ETCNN, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return model(torch.stack([s, t], dim=1)).squeeze(1)


# ---------------------------------------------------------------------------------------------------
# Traces of Phi for a random Psi
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("network_seed", [0, 1, 2])
def test_traces_of_phi_are_exact_for_a_random_network(network_seed):
    """Phi(B_d, t) = Phi(B_u, t) = 0 for tau in [1e-8, 1], and Phi(s, T) = (K - s)^+ on the open lid, within 1e-12."""
    model = _estimator(network_seed)
    tau = torch.logspace(-8, 0, 400)
    t = CONTRACT.maturity - tau
    with torch.no_grad():
        on_lower_face = _phi(model, torch.full_like(t, CONTRACT.lower_barrier), t)
        on_upper_face = _phi(model, torch.full_like(t, CONTRACT.upper_barrier), t)
        s = torch.linspace(CONTRACT.lower_barrier, CONTRACT.upper_barrier, 1001)[1:-1]
        on_lid = _phi(model, s, torch.full_like(s, CONTRACT.maturity))
    assert float(on_lower_face.abs().max()) <= 1e-12
    assert float(on_upper_face.abs().max()) <= 1e-12
    assert float((on_lid - torch.clamp(CONTRACT.strike - s, min=0.0)).abs().max()) <= 1e-12


def test_network_term_is_present_away_from_the_boundary():
    """Control of the trace test: two random networks give different Phi in the interior."""
    s = torch.tensor([0.7, 0.75, 0.8])
    t = torch.tensor([0.5, 0.9, 0.99])
    with torch.no_grad():
        difference = _phi(_estimator(0), s, t) - _phi(_estimator(1), s, t)
    assert float(difference.abs().min()) > 1e-6


# ---------------------------------------------------------------------------------------------------
# Reference price
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tau", [1e-3, 0.1, 0.5, 1.0])
def test_dko_put_with_a_far_upper_barrier_equals_the_down_and_out_put(tau):
    """U = 50: dko_put against the Reiner-Rubinstein down-and-out put of the repository on [B_d, 2]."""
    s = np.linspace(CONTRACT.lower_barrier, 2.0, 200)
    double_barrier = dko_put(s, tau, K=CONTRACT.strike, B=CONTRACT.lower_barrier, U=50.0, r=CONTRACT.rate,
                             sigma=CONTRACT.volatility, n_max=8)
    single_barrier = reiner_rubinstein_down_and_out_put(
        torch.from_numpy(s), CONTRACT.strike, CONTRACT.lower_barrier, CONTRACT.rate, CONTRACT.volatility,
        torch.full((s.size,), tau)).numpy()
    assert np.max(np.abs(double_barrier - single_barrier)) <= 1e-12


def _dko(s, tau):
    return dko_put(np.asarray(s, dtype=float), tau, K=CONTRACT.strike, B=CONTRACT.lower_barrier,
                   U=CONTRACT.upper_barrier, r=CONTRACT.rate, sigma=CONTRACT.volatility, n_max=8)


def test_dko_put_reproduces_the_values_of_the_preparation_document():
    """Values printed (rounded) in cas_test_2_double_barriere.tex, section 3; tolerance half a unit of the last digit."""
    at_time_zero = _dko([0.65, 0.70, 0.75, 0.80, 0.85], 1.0)
    np.testing.assert_allclose(at_time_zero, [0.01242, 0.02011, 0.02160, 0.01749, 0.00957], rtol=0, atol=5e-6)
    at_the_middle = [float(_dko(0.75, tau)) for tau in (0.01, 0.1, 0.5, 1.0)]
    np.testing.assert_allclose(at_the_middle, [0.2497, 0.2340, 0.0846, 0.0216], rtol=0, atol=5e-5)


@pytest.mark.parametrize("tau", [1e-4, 1e-2, 0.5, 1.0])
def test_torch_backend_of_dko_put_and_its_greeks(tau):
    """The torch backend of dko_put equals the numpy one (float64), and its autograd Delta and Gamma agree with
    central differences of the numpy backend, at prices at distance >= 0.002 from the faces. The difference
    quotients have a truncation error that decreases with the step and a rounding error that increases (dominant
    for Gamma at tau >= 1e-2), so the smallest discrepancy over the steps {1, 2, 4} x 1e-6 (Delta) and
    {1, 2, 4} x 1e-5 (Gamma) must be below 1e-4 of max |Greek|."""
    s = np.linspace(CONTRACT.lower_barrier + 0.002, CONTRACT.upper_barrier - 0.002, 301)
    s_tensor = torch.tensor(s, requires_grad=True)
    value = dko_put(s_tensor, torch.tensor(tau), K=CONTRACT.strike, B=CONTRACT.lower_barrier, U=CONTRACT.upper_barrier,
                    r=CONTRACT.rate, sigma=CONTRACT.volatility, n_max=8, xp=torch, ndtr=torch.special.ndtr)
    np.testing.assert_allclose(value.detach().numpy(), _dko(s, tau), rtol=0, atol=1e-15)
    (delta,) = torch.autograd.grad(value.sum(), s_tensor, create_graph=True)
    (gamma,) = torch.autograd.grad(delta.sum(), s_tensor)
    delta, gamma = delta.detach().numpy(), gamma.detach().numpy()

    def delta_error(step):
        return np.abs((_dko(s + step, tau) - _dko(s - step, tau)) / (2 * step) - delta).max()

    def gamma_error(step):
        return np.abs((_dko(s + step, tau) - 2 * _dko(s, tau) + _dko(s - step, tau)) / step**2 - gamma).max()

    for error, step, scale in ((delta_error, 1e-6, np.abs(delta).max()), (gamma_error, 1e-5, np.abs(gamma).max())):
        smallest = min(error(factor * step) for factor in (1, 2, 4))
        assert smallest <= 1e-4 * scale, (smallest, scale)


# ---------------------------------------------------------------------------------------------------
# Autograd residual against finite differences
# ---------------------------------------------------------------------------------------------------

def _finite_difference_residual(model: ETCNN, s: torch.Tensor, t: torch.Tensor, step_s: float, step_t: float):
    """L^BS Phi by central differences in s (first and second derivative) and t."""
    with torch.no_grad():
        centre = _phi(model, s, t)
        plus, minus = _phi(model, s + step_s, t), _phi(model, s - step_s, t)
        later, earlier = _phi(model, s, t + step_t), _phi(model, s, t - step_t)
    sigma, r = CONTRACT.volatility, CONTRACT.rate
    return ((later - earlier) / (2 * step_t) + 0.5 * sigma**2 * s**2 * (plus - 2 * centre + minus) / step_s**2
            + r * s * (plus - minus) / (2 * step_s) - r * centre)


def test_autograd_residual_of_the_whole_estimator_agrees_with_finite_differences():
    """Grid tau in {1e-3, 1e-2, 0.1, 0.5, 0.9}, s at distance >= 0.002 from the faces (corner layers included at
    tau = 1e-3, where sigma B_d sqrt(2 tau) = 8.0e-3). The finite-difference error is O(h^2): halving the steps
    must divide it by a factor between 3 and 5, and at the smaller steps it must be below 1e-4 of max |L Phi|."""
    model = _estimator(0)
    tau_values = torch.tensor([1e-3, 1e-2, 0.1, 0.5, 0.9])
    s_values = torch.linspace(CONTRACT.lower_barrier + 0.002, CONTRACT.upper_barrier - 0.002, 151)
    s_grid, tau_grid = torch.meshgrid(s_values, tau_values, indexing="ij")
    s = s_grid.reshape(-1).clone().requires_grad_(True)
    t = (CONTRACT.maturity - tau_grid.reshape(-1)).clone().requires_grad_(True)
    autograd = bsm_operator(_phi(model, s, t), s, t, CONTRACT.rate, 0.0, CONTRACT.volatility).detach()
    s, t = s.detach(), t.detach()
    coarse = (_finite_difference_residual(model, s, t, 2e-5, 2e-7) - autograd).abs().max()
    fine = (_finite_difference_residual(model, s, t, 1e-5, 1e-7) - autograd).abs().max()
    scale = autograd.abs().max()
    assert 3.0 <= float(coarse / fine) <= 5.0
    assert float(fine / scale) <= 1e-4


# ---------------------------------------------------------------------------------------------------
# Collocation mixture
# ---------------------------------------------------------------------------------------------------

def test_two_corner_mixture_support_and_unbiased_weights():
    """Support (tau >= tau_min, groups inside their triangles) and E[w] = 1 (weights u/m of a probability mixture)."""
    sampler = TwoCornerTriangleSampling(0.6, 0.9, 1.0, 1e-6, 0.1, 0.25)
    generator = torch.Generator().manual_seed(0)
    s, t, weights, statistics = sampler.sample_mixture(200_000, generator, torch.float64)
    tau = 1.0 - t
    assert bool((tau >= 1e-6 - 1e-15).all()) and bool((s >= 0.6).all()) and bool((s <= 0.9).all())
    uniform, per_corner = statistics["number_of_uniform_points"], statistics["number_of_points_per_corner"]
    lower = slice(uniform, uniform + per_corner)
    upper = slice(uniform + per_corner, None)
    assert bool(((s[lower] - 0.6) + tau[lower] <= 0.1 + 1e-15).all())
    assert bool(((0.9 - s[upper]) + tau[upper] <= 0.1 + 1e-15).all())
    standard_error = float(weights.std()) / math.sqrt(weights.numel())
    assert abs(float(weights.mean()) - 1.0) < 5.0 * standard_error


# ---------------------------------------------------------------------------------------------------
# Boundary-violation metric
# ---------------------------------------------------------------------------------------------------

def test_boundary_violations_vanish_for_the_hard_estimator():
    violations = double_barrier_boundary_constraint_violations(_estimator(0), CONTRACT, corner_window=0.1)
    for face in ("lid", "lower_face", "upper_face"):
        assert violations[f"{face}_max_abs_violation"] == 0.0
    assert violations["boundary_violation_grid"]["lid_points_excluded_by_rounding"] == 0


class _ConstantModel(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value.expand(x.shape[0], 1)


def test_boundary_violations_of_a_constant():
    """Phi = 0: the lid violation is the payoff at the lid point closest to B_d, (K - B_d - 1e-6); outside the
    corner window, at the first grid point at distance > 0.1 from B_d; the faces are not violated."""
    violations = double_barrier_boundary_constraint_violations(_ConstantModel(0.0), CONTRACT, corner_window=0.1)
    assert math.isclose(violations["lid_max_abs_violation"], CONTRACT.strike - CONTRACT.lower_barrier - 1e-6,
                        rel_tol=1e-12)
    assert math.isclose(violations["lid_max_abs_violation_price"], CONTRACT.lower_barrier + 1e-6, rel_tol=1e-12)
    assert CONTRACT.strike - CONTRACT.lower_barrier - 0.1 - 1e-3 < violations["lid_max_abs_violation_outside_corner"] \
        < CONTRACT.strike - CONTRACT.lower_barrier - 0.1
    assert violations["lower_face_max_abs_violation"] == violations["upper_face_max_abs_violation"] == 0.0
    violations = double_barrier_boundary_constraint_violations(_ConstantModel(0.25), CONTRACT)
    assert violations["lower_face_max_abs_violation"] == violations["upper_face_max_abs_violation"] == 0.25


# ---------------------------------------------------------------------------------------------------
# Smoke test of the experiment script, modes E and P
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["E", "P"])
def test_experiment_script_smoke(mode, tmp_path):
    run_dir = tmp_path / f"run_{mode}"
    command = [sys.executable, str(SCRIPT), "--mode", mode, "--debug", "--iters", "20", "--n-f", "256",
               "--validation-every", "10", "--validation-set-size", "8192", "--penalty-boundary-points", "64",
               "--checkpoint-every", "10", "--num-threads", "1", "--out-dir", str(run_dir)]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr[-4000:]
    with open(run_dir / "summary.yaml") as handle:
        summary = yaml.safe_load(handle)
    assert summary["mode"] == mode and len(summary["price"]["per_level"]) == 13
    assert set(summary["price"]["pooled"]) == {"whole_corridor", "lower_corner_window", "upper_corner_window",
                                               "outside_corner_windows"}
    assert set(summary["greeks"]["pooled"]) == {"lower_strip_delta", "lower_strip_gamma", "upper_strip_delta",
                                                "upper_strip_gamma"}
    for name in ("checkpoint.pt", "history.yaml", "evaluation.npz", "greeks.npz", "metadata.yaml", "models/model_best.pt",
                 "figures/training_history.png", "figures/price_and_error_slices.png", "figures/errors_by_level.png",
                 "figures/greek_errors_near_barriers.png"):
        assert (run_dir / name).exists(), name
    if mode == "E":
        faces = [max(row["abs_value_on_lower_face"], row["abs_value_on_upper_face"])
                 for row in summary["price"]["per_level"]]
        assert max(faces) == 0.0
    assert set(summary["boundary_violation"]) >= {"lid_max_abs_violation", "lower_face_max_abs_violation",
                                                  "upper_face_max_abs_violation"}
    if mode == "E":
        assert max(summary["boundary_violation"][f"{face}_max_abs_violation"]
                   for face in ("lower_face", "upper_face")) == 0.0
    relative = summary["price"]["relative_error_at_tau_1"]
    assert relative["number_of_points"] == np.load(run_dir / "evaluation.npz")["s_grid"].shape[1] - 2
    assert relative["smallest_reference_value"] > 0.0

    # re-evaluation of the restored state in float64: own folder, same keys, training artefacts untouched
    evaluation_before = (run_dir / "evaluation.npz").read_bytes()
    command = [sys.executable, str(SCRIPT), "--reevaluate", str(run_dir), "--evaluation-dtype", "float64",
               "--num-threads", "1"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr[-4000:]
    with open(run_dir / "evaluation_float64" / "summary.yaml") as handle:
        reevaluated = yaml.safe_load(handle)
    assert reevaluated["evaluation_dtype"] == "float64" and reevaluated["mode"] == mode
    assert set(reevaluated["price"]["pooled"]) == set(summary["price"]["pooled"])
    assert set(reevaluated["greeks"]["pooled"]) == set(summary["greeks"]["pooled"])
    assert np.load(run_dir / "evaluation_float64" / "evaluation.npz")["learned"].dtype == np.float64
    assert (run_dir / "evaluation.npz").read_bytes() == evaluation_before
    assert "lid_max_abs_violation" in reevaluated["boundary_violation"]
    assert reevaluated["boundary_violation"]["boundary_violation_grid"]["dtype"] == "torch.float64"
    # aggregation of the re-evaluation: one variant per mode (and per penalty weights in mode P)
    command = [sys.executable, str(SCRIPT), "--aggregate", str(run_dir / "evaluation_float64"),
               "--aggregate-out-dir", str(tmp_path / f"comparison_{mode}")]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr[-4000:]
    table = (tmp_path / f"comparison_{mode}" / "comparison_table.md").read_text()
    assert ("Mode E, [min, max]" if mode == "E" else "Mode P, lambda = 1, [min, max]") in table
    assert "| boundary | lid | max_abs_violation |" in table
    # float64 evaluation of float32 weights: the price differs from the float32 evaluation by float32 rounding only
    pooled_32 = summary["price"]["pooled"]["whole_corridor"]["max_abs_error"]
    pooled_64 = reevaluated["price"]["pooled"]["whole_corridor"]["max_abs_error"]
    assert abs(pooled_32 - pooled_64) <= 1e-3 * max(pooled_32, 1e-12) + 1e-5


def test_relative_error_at_level_excludes_the_two_face_points():
    s = np.linspace(0.6, 0.9, 7)
    reference = np.array([1e-90, 0.1, 0.2, 0.3, 0.2, 0.1, 1e-60])
    learned = reference * np.array([1.0, 1.1, 1.0, 0.9, 1.0, 1.05, 0.0]) + np.array([1e-3, 0, 0, 0, 0, 0, 0])
    arrays = {"time_to_maturity_levels": np.array([1e-6, 1.0]), "s_grid": np.vstack([s, s]),
              "learned": np.vstack([learned, learned]), "reference": np.vstack([reference, reference])}
    sys.path.insert(0, str(SCRIPT.parent))
    import double_knock_out_put as script
    metric = script.relative_error_at_level(arrays, 1.0)
    relative = np.array([0.1, 0.0, 0.1, 0.0, 0.05])
    assert metric["number_of_points"] == 5
    assert math.isclose(metric["max_relative_error"], 0.1, rel_tol=1e-12)
    assert math.isclose(metric["price_at_max_relative_error"], s[1], rel_tol=1e-12)
    assert math.isclose(metric["l2_relative_error"], math.sqrt(np.trapezoid(relative ** 2, s[1:-1])), rel_tol=1e-12)
