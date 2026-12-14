r"""Tests of the analytic corner enrichment cut off on the space-time :math:`\ell^1` ball, with the hybrid
regular part (:class:`learning_option_pricing.pricing.barrier.SpaceTimeCutoffCornerEnrichedExtension`):

.. math::

    g_2 = \chi(s,t)\,\Delta\,\operatorname{erf}\xi + \pi - \pi(B,t)\,[1 - (1-\chi(s,t))\operatorname{erf}\xi],
    \qquad \chi(s,t) = 1 - \zeta\big(((s-B)+(T-t)-\delta_0)/(\delta_1-\delta_0)\big).

Everything is in float64. Contract of the one-dimensional pilot: :math:`K=1`, :math:`B=0.6`, :math:`r=0.03`,
:math:`\sigma=0.3`, :math:`T=1`, Black-Scholes terminal profile, radii :math:`(\delta_0,\delta_1)=(0.1,0.3)`.
"""
import math

import pytest
import torch

from learning_option_pricing.pricing.barrier import (
    ENRICHMENT_CUTOFF_GEOMETRIES,
    CornerEnrichedExtension,
    SpaceTimeCutoffCornerEnrichedExtension,
    make_corner_enriched_extension,
)
from learning_option_pricing.pricing.double_barrier import l1_space_time_corner_cutoff
from learning_option_pricing.pricing.terminal import payoff_put

STRIKE, BARRIER, RATE, VOLATILITY, MATURITY = 1.0, 0.6, 0.03, 0.3, 1.0
INNER_RADIUS, OUTER_RADIUS = 0.1, 0.3
FAR_FIELD_PRICE = 3.0
DTYPE = torch.float64


def _space_time_extension() -> SpaceTimeCutoffCornerEnrichedExtension:
    return make_corner_enriched_extension(
        STRIKE, BARRIER, RATE, VOLATILITY, MATURITY, terminal_profile="black_scholes",
        delta0=INNER_RADIUS, delta1=OUTER_RADIUS, cutoff_geometry="space_time",
    )


def _price_cutoff_extension() -> CornerEnrichedExtension:
    return make_corner_enriched_extension(
        STRIKE, BARRIER, RATE, VOLATILITY, MATURITY, terminal_profile="black_scholes",
        delta0=INNER_RADIUS, delta1=OUTER_RADIUS,
    )


def _grid(prices: torch.Tensor, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    price_grid, time_grid = torch.meshgrid(prices, times, indexing="ij")
    return price_grid.reshape(-1), time_grid.reshape(-1)


def _residual(extension, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return extension.black_scholes_residual(s, t, RATE, VOLATILITY)


# ---------------------------------------------------------------------------
# Factory and cutoff
# ---------------------------------------------------------------------------

def test_the_default_cutoff_geometry_is_the_price_cutoff() -> None:
    assert ENRICHMENT_CUTOFF_GEOMETRIES == ("price", "space_time")
    assert type(_price_cutoff_extension()) is CornerEnrichedExtension
    assert type(_space_time_extension()) is SpaceTimeCutoffCornerEnrichedExtension


def test_an_unknown_cutoff_geometry_is_refused() -> None:
    with pytest.raises(ValueError, match="cutoff_geometry"):
        make_corner_enriched_extension(STRIKE, BARRIER, RATE, VOLATILITY, MATURITY, cutoff_geometry="ball")


def test_the_cutoff_equals_the_l1_cutoff_of_the_double_barrier_module() -> None:
    extension = _space_time_extension()
    s, t = _grid(torch.linspace(0.6, 1.2, 121, dtype=DTYPE), torch.linspace(0.0, 1.0, 101, dtype=DTYPE))
    chi = extension.space_time_cutoff_value_and_derivatives(s, t)[0]
    expected = l1_space_time_corner_cutoff((s - BARRIER) + (MATURITY - t), INNER_RADIUS, OUTER_RADIUS)
    assert torch.equal(chi, expected)


def test_the_cutoff_derivatives_equal_finite_differences() -> None:
    extension = _space_time_extension()
    s, t = _grid(torch.linspace(0.6, 1.0, 81, dtype=DTYPE), torch.linspace(0.6, 1.0, 81, dtype=DTYPE))
    _, d_s, d_ss, d_t = extension.space_time_cutoff_value_and_derivatives(s, t)

    def chi(price, time):
        return extension.space_time_cutoff_value_and_derivatives(price, time)[0]

    step = 1e-5
    d_s_fd = (chi(s + step, t) - chi(s - step, t)) / (2 * step)
    d_t_fd = (chi(s, t + step) - chi(s, t - step)) / (2 * step)
    d_ss_fd = (chi(s + step, t) - 2 * chi(s, t) + chi(s - step, t)) / step**2
    assert torch.max(torch.abs(d_s - d_s_fd)) < 1e-6
    assert torch.max(torch.abs(d_t - d_t_fd)) < 1e-6
    assert torch.max(torch.abs(d_ss - d_ss_fd)) < 1e-3 * torch.max(torch.abs(d_ss))
    # The time derivative is the opposite of the price derivative (the distance is (s - B) + (T - t)).
    assert torch.equal(d_t, -d_s)


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------

def test_the_barrier_trace_vanishes_for_every_time_before_maturity() -> None:
    extension = _space_time_extension()
    t = torch.linspace(0.0, MATURITY, 10001, dtype=DTYPE)[:-1]  # t in [0, T)
    s = torch.full_like(t, BARRIER)
    assert torch.max(torch.abs(extension(s, t))) == 0.0
    assert torch.max(torch.abs(extension.regular_part(s, t))) == 0.0
    assert torch.max(torch.abs(extension.singular_part(s, t))) == 0.0


def test_the_terminal_trace_is_the_payoff() -> None:
    extension = _space_time_extension()
    s = torch.linspace(BARRIER, FAR_FIELD_PRICE, 4001, dtype=DTYPE)[1:]  # s > B
    t = torch.full_like(s, MATURITY)
    assert torch.max(torch.abs(extension(s, t) - payoff_put(s, STRIKE))) < 1e-15


def test_the_extension_converges_to_the_payoff_as_the_time_to_maturity_vanishes() -> None:
    extension = _space_time_extension()
    s = torch.linspace(BARRIER + 1e-3, FAR_FIELD_PRICE, 4001, dtype=DTYPE)
    errors = []
    for time_to_maturity in (1e-4, 1e-6, 1e-8, 1e-10):
        t = torch.full_like(s, MATURITY - time_to_maturity)
        errors.append(float(torch.max(torch.abs(extension(s, t) - payoff_put(s, STRIKE)))))
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] < 1e-5


# ---------------------------------------------------------------------------
# Structure of the construction
# ---------------------------------------------------------------------------

def test_the_extension_equals_the_price_cutoff_extension_on_the_inner_ball() -> None:
    """On (s - B) + (T - t) <= delta0 both cutoffs equal 1 (s - B <= delta0 there)."""
    space_time, price = _space_time_extension(), _price_cutoff_extension()
    s, t = _grid(torch.linspace(BARRIER, BARRIER + INNER_RADIUS, 101, dtype=DTYPE),
                 MATURITY - torch.linspace(0.0, INNER_RADIUS, 101, dtype=DTYPE))
    inner_ball = (s - BARRIER) + (MATURITY - t) <= INNER_RADIUS
    s, t = s[inner_ball], t[inner_ball]
    assert torch.max(torch.abs(space_time(s, t) - price(s, t))) < 1e-15


def test_outside_the_outer_ball_the_extension_is_the_profile_minus_a_complementary_error_function() -> None:
    extension = _space_time_extension()
    s, t = _grid(torch.linspace(BARRIER, FAR_FIELD_PRICE, 241, dtype=DTYPE),
                 torch.linspace(0.0, MATURITY - 1e-3, 101, dtype=DTYPE))
    outside = (s - BARRIER) + (MATURITY - t) >= OUTER_RADIUS
    s, t = s[outside], t[outside]
    profile, _, _, _ = extension.terminal_profile.value_and_derivatives(s, t)
    profile_at_barrier, _ = extension._profile_at_barrier(s, t)
    xi = torch.log(s / BARRIER) / (VOLATILITY * torch.sqrt(2.0 * (MATURITY - t)))
    expected = profile - profile_at_barrier * torch.erfc(xi)
    assert torch.max(torch.abs(extension(s, t) - expected)) < 1e-14


# ---------------------------------------------------------------------------
# Closed-form derivatives and residual
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("part", ["singular", "regular"])
def test_the_closed_form_derivatives_equal_finite_differences(part: str) -> None:
    """Grid crossing the inner ball, the transition band and the exterior; tau >= 0.01, s >= B + 0.01."""
    extension = _space_time_extension()
    s, t = _grid(torch.linspace(BARRIER + 0.01, 1.4, 140, dtype=DTYPE),
                 MATURITY - torch.linspace(0.01, 0.6, 60, dtype=DTYPE))
    method = (extension._singular_value_and_derivatives if part == "singular"
              else extension._regular_value_and_derivatives)

    def value(price, time):
        return method(price, time)[0]

    _, d_s, d_ss, d_t = method(s, t)
    first_step, second_step = 1e-6, 1e-4
    d_s_fd = (value(s + first_step, t) - value(s - first_step, t)) / (2 * first_step)
    d_t_fd = (value(s, t + first_step) - value(s, t - first_step)) / (2 * first_step)
    d_ss_fd = (value(s + second_step, t) - 2 * value(s, t) + value(s - second_step, t)) / second_step**2
    for closed_form, finite_difference in ((d_s, d_s_fd), (d_t, d_t_fd), (d_ss, d_ss_fd)):
        scale = torch.max(torch.abs(closed_form))
        assert torch.max(torch.abs(closed_form - finite_difference)) < 1e-4 * scale


def test_the_residual_equals_the_operator_applied_to_finite_differences() -> None:
    extension = _space_time_extension()
    s, t = _grid(torch.linspace(BARRIER + 0.01, 1.4, 140, dtype=DTYPE),
                 MATURITY - torch.linspace(0.01, 0.6, 60, dtype=DTYPE))
    first_step, second_step = 1e-6, 1e-4
    d_s = (extension(s + first_step, t) - extension(s - first_step, t)) / (2 * first_step)
    d_t = (extension(s, t + first_step) - extension(s, t - first_step)) / (2 * first_step)
    d_ss = (extension(s + second_step, t) - 2 * extension(s, t) + extension(s - second_step, t)) / second_step**2
    operator_fd = d_t + 0.5 * VOLATILITY**2 * s**2 * d_ss + RATE * s * d_s - RATE * extension(s, t)
    residual = _residual(extension, s, t)
    # Tolerance 1e-3: the second difference of the profile pi near the strike at tau = 0.01 has a truncation
    # error of order 1e-5 (step 1e-4), against a residual of order 0.16.
    assert torch.max(torch.abs(residual - operator_fd)) < 1e-3 * torch.max(torch.abs(residual))


#: Smallest distances of the grids below: not below the time-to-maturity floor 1e-8 of the similarity profile
#: (barrier._TAU_EPS), which would otherwise freeze the growth these tests measure.
SMALLEST_DISTANCES = (1e-4, 1e-6, 1e-8)


def _points_near_the_parabolic_boundary(smallest_distance: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Distances to the barrier and times to maturity on geometric grids down to ``smallest_distance``."""
    distances = torch.logspace(math.log10(smallest_distance), math.log10(FAR_FIELD_PRICE - BARRIER), 400, dtype=DTYPE)
    times_to_maturity = torch.logspace(math.log10(smallest_distance), 0.0, 400, dtype=DTYPE)
    s, tau = _grid(BARRIER + distances, times_to_maturity)
    return s, MATURITY - tau


def test_the_residual_is_bounded_outside_the_inner_ball() -> None:
    """sup |L^BS g2| over {(s - B) + (T - t) > delta0} does not grow as the grids approach the boundary."""
    extension = _space_time_extension()
    suprema = []
    for smallest_distance in SMALLEST_DISTANCES:
        s, t = _points_near_the_parabolic_boundary(smallest_distance)
        outside = (s - BARRIER) + (MATURITY - t) > INNER_RADIUS
        residual = _residual(extension, s[outside], t[outside])
        assert torch.all(torch.isfinite(residual))
        suprema.append(float(torch.max(torch.abs(residual))))
    assert suprema[-1] <= 1.001 * suprema[0]
    assert suprema[0] < 10.0


def test_the_residual_is_unbounded_inside_the_inner_ball() -> None:
    """Control of the previous test: inside the ball the residual of erf grows like tau^(-1/2) (a factor of 100
    between the smallest times to maturity 1e-4 and 1e-8), so the grids do reach the singular region."""
    extension = _space_time_extension()
    suprema = []
    for smallest_distance in (SMALLEST_DISTANCES[0], SMALLEST_DISTANCES[-1]):
        s, t = _points_near_the_parabolic_boundary(smallest_distance)
        inside = (s - BARRIER) + (MATURITY - t) <= INNER_RADIUS
        suprema.append(float(torch.max(torch.abs(_residual(extension, s[inside], t[inside])))))
    assert suprema[1] > 30.0 * suprema[0]


def test_the_derivatives_of_the_barrier_correction_of_the_regular_part_are_bounded() -> None:
    """h - pi = -pi(B,t) m, m = 1 - (1 - chi) erf(xi), is C^{2,1} with bounded derivatives on the whole domain,
    the corner included: the suprema do not grow as the grids approach the boundary. (pi itself, the
    Black-Scholes put, has a Gamma unbounded at the strike as tau -> 0, independent of the cutoff.)"""
    extension = _space_time_extension()
    suprema = []
    for smallest_distance in SMALLEST_DISTANCES:
        s, t = _points_near_the_parabolic_boundary(smallest_distance)
        regular = extension._regular_value_and_derivatives(s, t)
        profile = extension.terminal_profile.value_and_derivatives(s, t)
        suprema.append([float(torch.max(torch.abs(h_part - pi_part))) for h_part, pi_part in zip(regular, profile)])
    for index in range(4):
        assert suprema[-1][index] <= 1.001 * suprema[0][index]
    # The largest supremum (about 1e2) is that of d_ss, from d_ss chi = -zeta''/(delta1 - delta0)^2 times pi(B,t).
    assert max(suprema[-1]) < 1e3
