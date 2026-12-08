"""Tests of test case 3 (autocall observed at discrete dates): reference prices, exact traces and smoothness of the
trial solution, residual assembly, learned profile, samplers, frozen continuation table, and a smoke test of the
experiment script.

Contract of the plan: S_0 = A = 1, dates 1/3, 2/3, 1, coupons 0.05, 0.10, 0.15, P = 0.6, r = 0.03, sigma = 0.3;
price range [0.1, 2.5], radii delta0 = 0.05, delta1 = 0.15. All tests except the smoke test run in float64.
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from learning_option_pricing.models.resnet import ResNet
from learning_option_pricing.pricing.autocall import (
    AutocallContract,
    AutocallIntervalTrialSolution,
    AutocallPenaltySampling,
    FrozenContinuationSpline,
    JumpTriangleMixtureSampling,
    TruncatedPriceRange,
    WholeLineSimilarityProfile,
    black_scholes_call,
    black_scholes_cash_or_nothing_digital,
    black_scholes_residual,
    far_field_data,
    price_slice_masks,
    price_slices,
)
from learning_option_pricing.solvers.autocall_crank_nicolson import solve_autocall_crank_nicolson
from learning_option_pricing.pricing.autocall_reference import (
    AutocallReferencePricer,
    black_scholes_call_numpy,
    cash_or_nothing_digital_numpy,
    monte_carlo_autocall_price,
)


CONTRACT = AutocallContract((1.0 / 3.0, 2.0 / 3.0, 1.0), (0.05, 0.10, 0.15), 1.0, 0.6, 0.03, 0.3)
PRICE_RANGE = TruncatedPriceRange(0.1, 2.5)
DELTA0, DELTA1 = 0.05, 0.15
SCRIPT = Path(__file__).resolve().parents[2] / "experiments/python_scripts/exp_autocall/autocall_discrete_dates.py"


@pytest.fixture(autouse=True)
def _float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


@pytest.fixture(scope="module")
def pricer():
    return AutocallReferencePricer(CONTRACT)


def _chain_of_trial_solutions(mode: str, seed: int = 0) -> dict:
    """Trial solutions of the three intervals with random networks (and a random learned profile), each interval
    using the spline table of the start slice of the next one."""
    torch.manual_seed(seed)
    models, continuation = {}, None
    for interval in (3, 2, 1):
        profile = None
        if mode == "learned_profile":
            profile = WholeLineSimilarityProfile(initialisation_seed=seed + interval)
            with torch.no_grad():
                profile.output_layer.weight.normal_()
        model = AutocallIntervalTrialSolution(CONTRACT, interval, mode, PRICE_RANGE, ResNet(), DELTA0, DELTA1,
                                              continuation=continuation, similarity_profile=profile)
        nodes = np.linspace(PRICE_RANGE.lower, PRICE_RANGE.upper, 4001)
        with torch.no_grad():
            values = model(torch.from_numpy(nodes), torch.full((nodes.size,), CONTRACT.interval_start(interval)))
        continuation = FrozenContinuationSpline(nodes, values.numpy())
        models[interval] = model
    return models


# ---------------------------------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------------------------------

def test_reference_agrees_with_monte_carlo_at_inception(pricer):
    reference = float(pricer.price(np.array([1.0]), 0.0)[0])
    mean, standard_error = monte_carlo_autocall_price(CONTRACT, 1.0, 1_000_000, np.random.default_rng(12345))
    assert abs(reference - mean) < 4.0 * standard_error


def test_reference_quadrature_is_converged(pricer):
    coarse = AutocallReferencePricer(CONTRACT, number_of_table_points=3001, number_of_quadrature_nodes=128)
    s = np.linspace(0.3, 1.7, 57)
    for t in (0.0, 0.2, 0.5):
        assert np.max(np.abs(coarse.price(s, t) - pricer.price(s, t))) < 1e-10


def test_reference_tends_to_the_datum_at_each_date(pricer):
    s = np.array([0.3, 0.55, 0.65, 0.9, 0.98, 1.02, 1.3])
    for interval in (1, 2, 3):
        near = pricer.price_on_interval(interval, s, 1e-10)
        assert np.max(np.abs(near - pricer.terminal_datum(interval, s))) < 1e-6


def test_reference_is_continuous_across_dates(pricer):
    s = np.linspace(0.3, 0.95, 14)  # below A, the value just before t_i equals the value just after
    for interval in (1, 2):
        before = pricer.price_on_interval(interval, s, 1e-12)
        after = pricer.price_on_interval(interval + 1, s, CONTRACT.interval_length(interval + 1))
        assert np.max(np.abs(before - after)) < 1e-6


def test_torch_and_numpy_closed_forms_agree():
    s = np.linspace(0.2, 2.0, 37)
    for tau in (1e-4, 0.1, 1.0):
        call = black_scholes_call(torch.from_numpy(s), 0.8, 0.03, 0.3, torch.full((s.size,), tau)).numpy()
        digital = black_scholes_cash_or_nothing_digital(torch.from_numpy(s), 0.8, 0.03, 0.3,
                                                         torch.full((s.size,), tau)).numpy()
        assert np.allclose(call, black_scholes_call_numpy(s, 0.8, 0.03, 0.3, tau), atol=1e-13)
        assert np.allclose(digital, cash_or_nothing_digital_numpy(s, 0.8, 0.03, 0.3, tau), atol=1e-13)


def test_reference_greeks_agree_with_finite_differences_of_the_reference_price(pricer):
    """Consistency of the analytic Greeks with the price (same code path for the continuation value)."""
    s = np.linspace(0.3, 1.7, 29)
    step = 1e-4
    for interval in (1, 2, 3):
        for tau in (0.05, CONTRACT.interval_length(interval)):
            _, delta, gamma = pricer.price_and_greeks_on_interval(interval, s, tau)
            up, middle, down = (pricer.price_on_interval(interval, s + h, tau) for h in (step, 0.0, -step))
            assert np.max(np.abs(delta - (up - down) / (2.0 * step))) < 1e-6 * np.max(np.abs(delta)) + 1e-9
            assert np.max(np.abs(gamma - (up - 2.0 * middle + down) / step**2)) < 2e-5 * np.max(np.abs(gamma))


def test_reference_agrees_with_an_independent_crank_nicolson_solver_at_second_order(pricer):
    """Independent validation of price, Delta, Gamma: the Crank-Nicolson / Rannacher difference to the reference
    decreases by a factor of 4 per grid halving (second order), and its Richardson extrapolation agrees with the
    reference far below the discretisation error, at tau = L/4 and tau = L on each interval."""
    errors = {}
    solutions = {}
    for cells in (128, 256):
        steps = 2 * cells
        solutions[cells] = solve_autocall_crank_nicolson(CONTRACT, cells, steps, (steps // 4, steps))
    for interval in (1, 2, 3):
        for level in (0, 1):
            coarse_s, *coarse = solutions[128].greeks(interval)
            fine_s, *fine = solutions[256].greeks(interval)
            keep = (coarse_s >= 0.3) & (coarse_s <= 1.7)
            fine_index = np.searchsorted(fine_s, coarse_s[keep])
            assert np.allclose(fine_s[fine_index], coarse_s[keep], rtol=0.0, atol=1e-12)
            tau = solutions[128].time_to_date(interval)[level]
            exact = pricer.price_and_greeks_on_interval(interval, coarse_s[keep], tau)
            for quantity, c, f, e in zip(("price", "delta", "gamma"), coarse, fine, exact):
                coarse_error = np.abs(c[level, keep] - e).max()
                fine_error = np.abs(f[level, fine_index] - e).max()
                richardson = np.abs((4.0 * f[level, fine_index] - c[level, keep]) / 3.0 - e).max()
                assert 3.8 < coarse_error / fine_error < 4.2, (interval, level, quantity)
                assert richardson < 0.02 * fine_error, (interval, level, quantity)


def test_price_slices_partition_the_evaluation_range():
    s = np.linspace(0.3, 1.7, 1401)
    masks = price_slice_masks(s, CONTRACT)
    assert [name for name, _, _ in price_slices(CONTRACT)] == list(masks)
    assert np.all(sum(m.astype(int) for m in masks.values()) == 1)


# ---------------------------------------------------------------------------------------------------
# Trial solution
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["enrichment", "learned_profile"])
def test_traces_are_exact_for_every_network(mode):
    models = _chain_of_trial_solutions(mode)
    s = torch.linspace(PRICE_RANGE.lower, PRICE_RANGE.upper, 4001)
    for interval, model in models.items():
        date = CONTRACT.interval_end(interval)
        t = torch.linspace(CONTRACT.interval_start(interval), date, 301)
        upper_datum, lower_datum = far_field_data(CONTRACT, interval, date - t)
        with torch.no_grad():
            assert (model(s, torch.full_like(s, date)) - model.terminal_datum(s)).abs().max() < 1e-12
            assert (model(torch.full_like(t, PRICE_RANGE.lower), t) - lower_datum(PRICE_RANGE.lower)).abs().max() < 1e-12
            assert (model(torch.full_like(t, PRICE_RANGE.upper), t) - upper_datum).abs().max() < 1e-12


@pytest.mark.parametrize("mode", ["enrichment", "learned_profile"])
def test_trial_solution_is_continuously_differentiable_across_the_jumps_before_the_date(mode):
    """For t < t_i the trial solution has no jump and no first-derivative discontinuity at A (nor at P on Q_N)."""
    models = _chain_of_trial_solutions(mode)
    for interval, model in models.items():
        t_value = CONTRACT.interval_end(interval) - 0.01
        for location in CONTRACT.jump_locations(interval):
            for distance in (1e-7, 0.0):  # straddling the jump, and exactly at it
                s = torch.tensor([location - 1e-7, location + distance], requires_grad=True)
                value = model(s, torch.full_like(s, t_value))
                (slope,) = torch.autograd.grad(value.sum(), s)
                assert abs(float(value[1] - value[0])) < 1e-5
                assert abs(float(slope[1] - slope[0])) < 1e-4


def test_residual_excluding_the_exact_part_equals_the_full_residual():
    models = _chain_of_trial_solutions("enrichment")
    generator = torch.Generator().manual_seed(3)
    for interval, model in models.items():
        s = PRICE_RANGE.lower + PRICE_RANGE.width * torch.rand(200, generator=generator)
        t = CONTRACT.interval_end(interval) - 0.05 - 0.2 * torch.rand(200, generator=generator)
        residual = black_scholes_residual(model, s, t)
        s_full = s.clone().requires_grad_(True)
        t_full = t.clone().requires_grad_(True)
        value = model(s_full, t_full)
        d_s, d_t = torch.autograd.grad(value.sum(), (s_full, t_full), create_graph=True)
        (d_ss,) = torch.autograd.grad(d_s.sum(), s_full)
        full = d_t + 0.045 * s_full**2 * d_ss + 0.03 * s_full * d_s - 0.03 * value
        assert torch.allclose(residual, full, atol=1e-8)


def test_penalty_mode_is_the_bare_network():
    torch.manual_seed(0)
    model = AutocallIntervalTrialSolution(CONTRACT, 3, "penalty", PRICE_RANGE, ResNet(), DELTA0, DELTA1)
    s, t = torch.tensor([0.5, 1.5]), torch.tensor([0.7, 0.9])
    assert torch.equal(model(s, t), model.network(s, t))


def test_invalid_radii_are_rejected():
    with pytest.raises(ValueError):
        AutocallIntervalTrialSolution(CONTRACT, 3, "enrichment", PRICE_RANGE, ResNet(), DELTA0, 0.25)  # 2 delta1 > A - P


# ---------------------------------------------------------------------------------------------------
# Learned profile, samplers, continuation table
# ---------------------------------------------------------------------------------------------------

def test_learned_profile_has_the_right_limits_and_finite_gradients():
    profile = WholeLineSimilarityProfile(initialisation_seed=0)
    with torch.no_grad():
        profile.output_layer.weight.normal_()
    xi = torch.tensor([-1e3, -40.0, 0.0, 40.0, 1e3], requires_grad=True)
    value = profile(xi)
    assert abs(float(value[0])) < 1e-15 and abs(float(value[-1]) - 1.0) < 1e-15
    (gradient,) = torch.autograd.grad(value.sum(), xi)
    assert torch.isfinite(gradient).all()


def test_collocation_weights_are_unbiased():
    sampling = JumpTriangleMixtureSampling(PRICE_RANGE, 1.0, 1.0 / 3.0, 1e-6, (1.0, 0.6), 0.1, 0.25)
    s, t, weights, _ = sampling.sample_mixture(400_000, torch.Generator().manual_seed(0), torch.float64)
    assert abs(float(weights.mean()) - 1.0) < 5e-3
    # Weighted mean of a test function equals its uniform mean.
    f = torch.sin(3.0 * s) * (1.0 - t)
    uniform_s = PRICE_RANGE.lower + PRICE_RANGE.width * torch.rand(400_000, generator=torch.Generator().manual_seed(1))
    uniform_t = 1.0 - (1e-6 + (1.0 / 3.0 - 1e-6) * torch.rand(400_000, generator=torch.Generator().manual_seed(2)))
    assert abs(float((weights * f).mean()) - float((torch.sin(3.0 * uniform_s) * (1.0 - uniform_t)).mean())) < 5e-3


def test_terminal_penalty_weights_are_unbiased():
    sampling = AutocallPenaltySampling(PRICE_RANGE, 2.0 / 3.0, 1.0, (1.0, 0.6), 0.1, 1e-6)
    batch = sampling.sample(400_000, torch.Generator().manual_seed(0), torch.float64)
    assert abs(float(batch["terminal_weights"].mean()) - 1.0) < 5e-3


def test_continuation_spline_reproduces_a_smooth_function():
    nodes = np.linspace(0.1, 2.5, 4001)
    spline = FrozenContinuationSpline(nodes, np.sin(2.0 * nodes))
    s = torch.linspace(0.11, 2.49, 777, requires_grad=True)
    value = spline(s)
    (slope,) = torch.autograd.grad(value.sum(), s)
    assert torch.allclose(value, torch.sin(2.0 * s), atol=1e-12)
    assert torch.allclose(slope, 2.0 * torch.cos(2.0 * s), atol=1e-8)
    with pytest.raises(ValueError):
        spline(torch.tensor([3.0]))


# ---------------------------------------------------------------------------------------------------
# Experiment script
# ---------------------------------------------------------------------------------------------------

def test_experiment_script_smoke(tmp_path):
    run_dirs = []
    for mode in ("learned_profile", "penalty"):
        run_dir = tmp_path / mode
        command = [sys.executable, str(SCRIPT), "--mode", mode, "--debug", "--iters", "6", "--validation-every", "3",
                   "--validation-set-size", "8192", "--checkpoint-every", "3", "--num-threads", "1",
                   "--out-dir", str(run_dir)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=900)
        assert completed.returncode == 0, completed.stderr[-3000:]
        with open(run_dir / "summary.yaml") as handle:
            summary = yaml.safe_load(handle)
        assert set(summary["intervals"]) == {1, 2, 3}
        assert math.isfinite(summary["inception"]["abs_error"])
        assert (run_dir / "figures" / "errors_by_level.png").exists()
        assert (run_dir / "figures" / "greek_errors_interval_1.png").exists()
        for quantity in ("price", "delta", "gamma"):
            start_slice = summary["intervals"][1]["evaluation"][quantity]["start_slice"]
            assert set(start_slice["max_abs_error_by_slice"]) == {name for name, _, _ in price_slices(CONTRACT)}
        run_dirs.append(run_dir)
    completed = subprocess.run([sys.executable, str(SCRIPT), "--aggregate", *map(str, run_dirs),
                                "--aggregate-out-dir", str(tmp_path / "aggregate")],
                               capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert (tmp_path / "aggregate" / "aggregate.md").exists()
    assert (tmp_path / "aggregate" / "errors_by_slice_by_mode.png").exists()
    with open(tmp_path / "aggregate" / "aggregate.yaml") as handle:
        aggregate = yaml.safe_load(handle)
    row = aggregate["by_mode"]["penalty"]["interval_1"]
    assert set(row) == {"price", "delta", "gamma"}
    assert "loss" not in str(aggregate["by_mode"])


def test_experiment_script_refuses_short_runs_without_debug():
    completed = subprocess.run([sys.executable, str(SCRIPT), "--iters", "10"], capture_output=True, text=True,
                               timeout=120)
    assert completed.returncode != 0 and "smoke-test threshold" in completed.stderr
