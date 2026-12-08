r"""Autocall observed at discrete dates (test case 3): contract, trial solution of one observation
interval, collocation and penalty samplers.

Contract. Spot :math:`S_0 = 1`, observation dates :math:`0 = t_0 < t_1 < \dots < t_N = T`, recall level
:math:`A`, coupons :math:`c_1, \dots, c_N > 0`, protection level :math:`P \in (0, A)` observed at maturity
only, Black--Scholes model with constant rate :math:`r` and volatility :math:`\sigma`. At a date
:math:`t_i`, :math:`i < N`, the product pays :math:`1 + c_i` and stops if :math:`S_{t_i} \ge A`. At
maturity it pays :math:`g_N(s) = (1 + c_N)\mathbf 1_{s \ge A} + \mathbf 1_{P \le s < A} + s\,\mathbf 1_{s < P}`.

On :math:`Q_i = \Omega \times (t_{i-1}, t_i)` the price :math:`V` solves
:math:`\mathcal L^{BS}V = 0` with terminal datum :math:`g_i` on :math:`\Sigma_{t_i}`, where for :math:`i < N`,
:math:`g_i = (1 + c_i)` on :math:`s \ge A` and :math:`g_i = V(\cdot, t_i^+)` on :math:`s < A`: a cascade of
:math:`N` European problems solved backwards in time.

Trial solution of one interval (:class:`AutocallIntervalTrialSolution`). With :math:`\tau = t_i - t` and
the price range truncated to :math:`[s_{\min}, s_{\max}]`:

.. math::

    \Phi_i = U_i + E_i + h_i + \ell_i + d_i\,\Psi_i, \qquad
    d_i(s,t) = \frac{\tau\,(s - s_{\min})(s_{\max} - s)}{s_{\max} - s_{\min}},

- :math:`E_i = \sum_J \chi_J\,\Delta_J\,\Lambda(\xi_J)`, one term per jump :math:`J` of :math:`g_i` (:math:`A`
  for :math:`i < N`; :math:`A` and :math:`P` at maturity), :math:`\xi_J = \ln(s/J)/(\sigma\sqrt{2\tau})`,
  :math:`\Lambda = \tfrac12(1 + \operatorname{erf})` (enrichment) or the learned profile
  :math:`\Lambda_{\theta'}` of :class:`WholeLineSimilarityProfile`;
- :math:`\chi_J(s,t) = \eta(|s - J|)\,\eta(\tau)`, :math:`\eta(r) = 1 - \zeta((r - \delta_0)/(\delta_1 - \delta_0))`,
  a tensor-product cutoff (equal to 1 on :math:`\{|s-J| \le \delta_0,\ \tau \le \delta_0\}`, zero outside
  :math:`\{|s-J| < \delta_1,\ \tau < \delta_1\}`, :math:`C^\infty` because :math:`\eta` is constant near 0);
- :math:`U_i` is an exact Black--Scholes solution that absorbs the first-derivative discontinuity of the
  continuous part of :math:`g_i`: :math:`U_N = s - C(s; P, \tau)` (price of the payoff :math:`\min(s, P)`),
  :math:`U_i = -\kappa_i\,C(s; A, \tau)` for :math:`i < N`, with :math:`C` the Black--Scholes call and
  :math:`\kappa_i = \partial_s F_i(A)`;
- :math:`h_i` is frozen in time and :math:`C^1` in :math:`s`: :math:`h_N = \sum_J (1 - \eta(|s-J|))\Delta_J
  \mathbf 1_{s \ge J}` and, for :math:`i < N`, :math:`h_i = \bar F_i(s) + (1 - \eta(|s-A|))\Delta_i\mathbf 1_{s\ge A}`,
  where :math:`F_i(s) = \Phi_{i+1}(s, t_i)` is the frozen continuation value supplied by the network of the
  next interval and :math:`\bar F_i` equals :math:`F_i` for :math:`s < A` and its tangent
  :math:`F_i(A) + \kappa_i(s - A)` for :math:`s \ge A`;
- :math:`\ell_i` is the linear-in-:math:`s` lift that sets the lateral traces to the far-field data
  :math:`\psi(s_{\min}, t) = s_{\min}` and :math:`\psi(s_{\max}, t) = (1 + c_i)e^{-r\tau}`.

Jumps: :math:`\Delta_i = 1 + c_i - F_i(A)` for :math:`i < N`; at maturity :math:`\Delta_A = c_N`,
:math:`\Delta_P = 1 - P`. Traces, for every :math:`\Psi_i` (``test/pricing/test_autocall.py``): on
:math:`\Sigma_{t_i}`, :math:`\Phi_i = g_i`; on :math:`s = s_{\min}` and :math:`s = s_{\max}`,
:math:`\Phi_i = \psi`. The two data agree at the corners :math:`(s_{\min}, t_i)` and :math:`(s_{\max}, t_i)`
as soon as :math:`F_i(s_{\min}) = s_{\min}` (exact when the next interval has the same lateral datum) and
:math:`\eta(|s_{\max} - A|) = 0`.

Penalty baseline: :math:`\Phi_i = \Psi_i`, terminal and lateral conditions as weighted penalties.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

from learning_option_pricing.pricing.barrier import _smoothstep01


#: Guard on the redraw loop that removes draws whose time rounds to the observation date in the training dtype.
OBSERVATION_DATE_ROUNDING_REDRAW_MAXIMUM_NUMBER_OF_PASSES = 100

JUMP_TREATMENTS = ("enrichment", "learned_profile")


@dataclass(frozen=True)
class AutocallContract:
    r"""Autocall observed at discrete dates (module docstring).

    Attributes:
        observation_dates: :math:`(t_1, \dots, t_N)`, increasing, :math:`t_1 > 0`; :math:`t_0 = 0`.
        coupons: :math:`(c_1, \dots, c_N)`, all :math:`> 0`.
        recall_level: :math:`A > 0`.
        protection_level: :math:`P \in (0, A)`.
        rate: :math:`r`.
        volatility: :math:`\sigma > 0`.
        initial_spot: :math:`S_0`.
    """

    observation_dates: tuple[float, ...]
    coupons: tuple[float, ...]
    recall_level: float
    protection_level: float
    rate: float
    volatility: float
    initial_spot: float = 1.0

    def __post_init__(self) -> None:
        dates = (0.0,) + tuple(self.observation_dates)
        if len(self.observation_dates) < 1 or any(b <= a for a, b in zip(dates[:-1], dates[1:])):
            raise ValueError(f"observation dates must be increasing and > 0; got {self.observation_dates}.")
        if len(self.coupons) != len(self.observation_dates) or any(c <= 0.0 for c in self.coupons):
            raise ValueError(f"need one coupon > 0 per date; got {self.coupons} for {self.observation_dates}.")
        if not 0.0 < self.protection_level < self.recall_level:
            raise ValueError(f"need 0 < P < A; got P={self.protection_level}, A={self.recall_level}.")
        if self.volatility <= 0.0:
            raise ValueError(f"need sigma > 0; got {self.volatility}.")

    @property
    def number_of_intervals(self) -> int:
        return len(self.observation_dates)

    @property
    def maturity(self) -> float:
        return self.observation_dates[-1]

    def interval_end(self, interval: int) -> float:
        r""":math:`t_i`, for ``interval`` :math:`= i \in \{1, \dots, N\}`."""
        self._check_interval(interval)
        return self.observation_dates[interval - 1]

    def interval_start(self, interval: int) -> float:
        r""":math:`t_{i-1}`."""
        self._check_interval(interval)
        return 0.0 if interval == 1 else self.observation_dates[interval - 2]

    def interval_length(self, interval: int) -> float:
        return self.interval_end(interval) - self.interval_start(interval)

    def coupon(self, interval: int) -> float:
        self._check_interval(interval)
        return self.coupons[interval - 1]

    def jump_locations(self, interval: int) -> tuple[float, ...]:
        r"""Points where :math:`g_i` jumps: :math:`(A,)` for :math:`i < N`, :math:`(A, P)` at maturity."""
        self._check_interval(interval)
        if interval == self.number_of_intervals:
            return (self.recall_level, self.protection_level)
        return (self.recall_level,)

    def maturity_payoff(self, s: torch.Tensor) -> torch.Tensor:
        r""":math:`g_N(s)`."""
        one = torch.ones_like(s)
        return torch.where(s >= self.recall_level, (1.0 + self.coupons[-1]) * one,
                           torch.where(s >= self.protection_level, one, s))

    def _check_interval(self, interval: int) -> None:
        if not 1 <= interval <= self.number_of_intervals:
            raise ValueError(f"interval must be in 1..{self.number_of_intervals}; got {interval}.")


#: Price range and half-width of the slices of the evaluation (see :func:`price_slices`).
EVALUATION_PRICE_RANGE = (0.3, 1.7)
PRICE_SLICE_HALF_WIDTH = 0.1


def price_slices(contract: AutocallContract) -> list[tuple[str, float, float]]:
    r"""Partition of the evaluation range :math:`[0.3, 1.7]` into slices :math:`[\text{lower}, \text{upper})` (the last
    one closed), with edges :math:`0.3,\ P \pm 0.1,\ A \pm 0.1,\ 1.7`: one slice centred on each of :math:`P` and
    :math:`A`, and the slices between them. With :math:`P = 0.6`, :math:`A = 1`: :math:`[0.3, 0.5)`, :math:`[0.5, 0.7)`,
    :math:`[0.7, 0.9)`, :math:`[0.9, 1.1)`, :math:`[1.1, 1.7]`. The same slices are used on every interval."""
    low, high = EVALUATION_PRICE_RANGE
    w = PRICE_SLICE_HALF_WIDTH
    edges = [low, contract.protection_level - w, contract.protection_level + w, contract.recall_level - w,
             contract.recall_level + w, high]
    if any(b <= a for a, b in zip(edges[:-1], edges[1:])):
        raise ValueError(f"the slice edges {edges} are not increasing for this contract.")
    return [(f"s_{a:g}_{b:g}", a, b) for a, b in zip(edges[:-1], edges[1:])]


def price_slice_masks(s, contract: AutocallContract) -> dict:
    """Boolean masks (numpy) of :func:`price_slices` for the array ``s``; the last slice includes its upper end."""
    slices = price_slices(contract)
    return {name: (s >= a) & ((s < b) if index < len(slices) - 1 else (s <= b))
            for index, (name, a, b) in enumerate(slices)}


# ---------------------------------------------------------------------------------------------------
# Closed forms in torch
# ---------------------------------------------------------------------------------------------------

def _safe_positive_time(time_to_date: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(mask tau > 0, tau with the non-positive entries replaced by one): the discarded branch never divides by zero."""
    positive = time_to_date > 0.0
    return positive, torch.where(positive, time_to_date, torch.ones_like(time_to_date))


def black_scholes_call(s: torch.Tensor, strike: float, rate: float, volatility: float,
                       time_to_date: torch.Tensor) -> torch.Tensor:
    r""":math:`C(s;K,\tau) = s\,N(d_1) - K e^{-r\tau}N(d_2)`; :math:`(s - K)^+` at :math:`\tau \le 0`."""
    positive, tau = _safe_positive_time(time_to_date)
    standard_deviation = volatility * torch.sqrt(tau)
    d1 = (torch.log(s / strike) + (rate + 0.5 * volatility**2) * tau) / standard_deviation
    d2 = d1 - standard_deviation
    price = s * torch.special.ndtr(d1) - strike * torch.exp(-rate * tau) * torch.special.ndtr(d2)
    return torch.where(positive, price, torch.clamp(s - strike, min=0.0))


def black_scholes_cash_or_nothing_digital(s: torch.Tensor, strike: float, rate: float, volatility: float,
                                          time_to_date: torch.Tensor) -> torch.Tensor:
    r""":math:`D(s;K,\tau) = e^{-r\tau}N(d_2)`; :math:`\mathbf 1_{s \ge K}` at :math:`\tau \le 0`."""
    positive, tau = _safe_positive_time(time_to_date)
    standard_deviation = volatility * torch.sqrt(tau)
    d2 = (torch.log(s / strike) + (rate - 0.5 * volatility**2) * tau) / standard_deviation
    price = torch.exp(-rate * tau) * torch.special.ndtr(d2)
    return torch.where(positive, price, (s >= strike).to(s.dtype))


def similarity_variable(s: torch.Tensor, jump_location: float, volatility: float,
                        time_to_date: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""(mask :math:`\tau > 0`, :math:`\xi = \ln(s/J)/(\sigma\sqrt{2\tau})`), with :math:`\tau` replaced by one where
    :math:`\tau \le 0` (safe masking: the caller selects the limit there)."""
    positive, tau = _safe_positive_time(time_to_date)
    return positive, torch.log(s / jump_location) / (volatility * torch.sqrt(2.0 * tau))


def whole_line_error_function_profile(xi: torch.Tensor) -> torch.Tensor:
    r""":math:`\Lambda(\xi) = \tfrac12(1 + \operatorname{erf}\xi)`, solution of the local problem (Proposition 3 of the plan)."""
    return 0.5 * (1.0 + torch.erf(xi))


def smooth_cutoff(distance: torch.Tensor, delta0: float, delta1: float) -> torch.Tensor:
    r""":math:`\eta(r) = 1 - \zeta((r - \delta_0)/(\delta_1 - \delta_0))`: 1 for :math:`r \le \delta_0`, 0 for :math:`r \ge \delta_1`."""
    return 1.0 - _smoothstep01((distance - delta0) / (delta1 - delta0))


# ---------------------------------------------------------------------------------------------------
# Learned profile on the whole line
# ---------------------------------------------------------------------------------------------------

def whole_line_base_profile_and_vanishing_factor(xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""(:math:`\Lambda_0`, :math:`\omega`) of the learned profile on :math:`\mathbb R`:
    :math:`\Lambda_0(\xi) = \tfrac12(1 + \tanh\xi)` and :math:`\omega(\xi) = \operatorname{sech}\xi`, so that
    :math:`\Lambda_0 \to 0, 1` and :math:`\omega \to 0` as :math:`\xi \to \mp\infty`. :math:`\omega` is computed as
    :math:`2e^{-|\xi|}/(1 + e^{-2|\xi|})`, finite with a finite gradient for every :math:`\xi` (the direct
    :math:`1/\cosh\xi` has a 0/0 gradient once :math:`\cosh` overflows)."""
    decaying = torch.exp(-torch.abs(xi))
    return 0.5 * (1.0 + torch.tanh(xi)), 2.0 * decaying / (1.0 + decaying * decaying)


class WholeLineSimilarityProfile(torch.nn.Module):
    r"""Learned profile :math:`\Lambda_{\theta'} = \Lambda_0 + \omega\,g_{\theta'}` on :math:`\mathbb R`.

    :math:`g_{\theta'}` is a fully connected ``tanh`` network (bounded), so :math:`\Lambda_{\theta'}(\xi) \to 0` as
    :math:`\xi \to -\infty` and :math:`\to 1` as :math:`\xi \to +\infty` for every :math:`\theta'`: the traces of the
    trial solution at the observation date are exact. The hidden weights are drawn (Xavier-uniform, zero biases)
    from an explicit generator; the output layer is zero, so that at initialisation
    :math:`\Lambda_{\theta'} = \Lambda_0`, which contains no information on :math:`\operatorname{erf}`. The known
    answer is :math:`\tfrac12(1 + \operatorname{erf}\xi)`; the corresponding :math:`g^\star = (\tfrac12(1 + \operatorname{erf}\xi)
    - \Lambda_0)/\omega` is bounded (it tends to 0 as :math:`|\xi| \to \infty`).

    Args:
        hidden_width: Neurons per hidden layer.
        hidden_depth: Number of hidden layers, ``>= 1``.
        initialisation_seed: Seed of the explicit generator of the hidden weights.
    """

    def __init__(self, hidden_width: int = 32, hidden_depth: int = 2, initialisation_seed: int = 0) -> None:
        super().__init__()
        if hidden_width < 1 or hidden_depth < 1:
            raise ValueError(f"hidden_width and hidden_depth must be >= 1; got {hidden_width=}, {hidden_depth=}.")
        widths = [1] + [hidden_width] * hidden_depth
        # Building torch.nn.Linear draws from the global generator: fork it so that the caller's streams are untouched.
        with torch.random.fork_rng(devices=[]):
            self.hidden_layers = torch.nn.ModuleList(
                torch.nn.Linear(widths[k], widths[k + 1]) for k in range(hidden_depth))
            self.output_layer = torch.nn.Linear(hidden_width, 1)
        generator = torch.Generator(device="cpu").manual_seed(initialisation_seed)
        with torch.no_grad():
            for layer in self.hidden_layers:
                torch.nn.init.xavier_uniform_(layer.weight, generator=generator)
                layer.bias.zero_()
            self.output_layer.weight.zero_()
            self.output_layer.bias.zero_()

    def network(self, xi: torch.Tensor) -> torch.Tensor:
        r""":math:`g_{\theta'}(\xi)`, same shape as ``xi``."""
        hidden = xi.reshape(-1, 1)
        for layer in self.hidden_layers:
            hidden = torch.tanh(layer(hidden))
        return self.output_layer(hidden).reshape(xi.shape)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        base, vanishing_factor = whole_line_base_profile_and_vanishing_factor(xi)
        return base + vanishing_factor * self.network(xi)


def profile_distance_to_error_function(profile: Callable[[torch.Tensor], torch.Tensor], xi_max: float = 10.0,
                                       number_of_points: int = 4001) -> dict:
    r""":math:`\max|\Lambda - \tfrac12(1 + \operatorname{erf})|` on a uniform float64 grid of :math:`[-\xi_{\max}, \xi_{\max}]`,
    evaluated in the dtype of the profile's parameters."""
    xi = torch.linspace(-xi_max, xi_max, number_of_points, dtype=torch.float64)
    parameter = next(profile.parameters(), None) if isinstance(profile, torch.nn.Module) else None
    with torch.no_grad():
        value = profile(xi.to(parameter.dtype) if parameter is not None else xi).to(torch.float64)
    distance = (value - whole_line_error_function_profile(xi)).abs()
    index = int(torch.argmax(distance))
    return {"sup_distance_to_half_one_plus_error_function": float(distance[index]), "argmax_xi": float(xi[index]),
            "xi_max": xi_max, "number_of_points": number_of_points}


# ---------------------------------------------------------------------------------------------------
# Frozen continuation value
# ---------------------------------------------------------------------------------------------------

class FrozenContinuationSpline:
    r"""Cubic spline (not-a-knot, coefficients in float64 by :class:`scipy.interpolate.CubicSpline`) of a table
    :math:`(s_k, F(s_k))` on :math:`[s_{\min}, s_{\max}]`, evaluated in torch so that automatic differentiation
    gives :math:`F'`, :math:`F''` (piecewise linear and continuous).

    It replaces the nested evaluation of the frozen network :math:`\Phi_{i+1}(\cdot, t_i)` (whose own forward
    pass evaluates :math:`\Phi_{i+2}`, and so on) by a table computed once: the cost of an iteration no longer
    grows with the number of intervals that follow. The spline interpolates the table exactly at the nodes.

    Args:
        nodes: Increasing float64 nodes, ``nodes[0] = s_min``, ``nodes[-1] = s_max``, uniformly spaced.
        values: :math:`F` at the nodes.

    Raises:
        ValueError: on non-uniform nodes; at evaluation, on a price outside :math:`[s_{\min}, s_{\max}]`.
    """

    def __init__(self, nodes, values) -> None:
        import numpy as np
        from scipy.interpolate import CubicSpline

        nodes = np.asarray(nodes, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        spacing = np.diff(nodes)
        if nodes.ndim != 1 or nodes.size < 4 or not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0.0):
            raise ValueError("the nodes of the continuation table must be uniformly spaced (at least 4).")
        self.nodes, self.values = nodes, values
        self.lower, self.upper, self.spacing = float(nodes[0]), float(nodes[-1]), float(spacing[0])
        spline = CubicSpline(nodes, values, bc_type="not-a-knot")
        # spline.c[k, j] multiplies (s - nodes[j])^(3 - k) on [nodes[j], nodes[j+1]].
        self.coefficients = torch.from_numpy(np.ascontiguousarray(spline.c.T))  # (n - 1, 4), float64

    def __call__(self, s: torch.Tensor) -> torch.Tensor:
        tolerance = 1e-6 * (self.upper - self.lower)
        if bool(((s < self.lower - tolerance) | (s > self.upper + tolerance)).any()):
            raise ValueError(f"the frozen continuation is tabulated on [{self.lower}, {self.upper}] only; got prices in "
                             f"[{float(s.min())}, {float(s.max())}].")
        index = torch.clamp(((s.detach().to(torch.float64) - self.lower) / self.spacing).floor().long(), 0,
                            self.coefficients.shape[0] - 1)
        coefficients = self.coefficients.to(s.dtype)[index]
        offset = s - (self.lower + index.to(s.dtype) * self.spacing)
        return ((coefficients[..., 0] * offset + coefficients[..., 1]) * offset + coefficients[..., 2]) * offset \
            + coefficients[..., 3]


# ---------------------------------------------------------------------------------------------------
# Trial solution of one interval
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TruncatedPriceRange:
    r"""Truncation :math:`[s_{\min}, s_{\max}]` of :math:`\Omega = (0, \infty)`, with the far-field data
    :math:`\psi(s_{\min}, t) = s_{\min}` and :math:`\psi(s_{\max}, t) = (1 + c_i)e^{-r(t_i - t)}`."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not 0.0 < self.lower < self.upper:
            raise ValueError(f"need 0 < s_min < s_max; got {self.lower}, {self.upper}.")

    @property
    def width(self) -> float:
        return self.upper - self.lower


def far_field_data(contract: AutocallContract, interval: int, time_to_date: torch.Tensor
                   ) -> tuple[torch.Tensor, Callable[[float], torch.Tensor]]:
    r"""Return :math:`\psi(s_{\max}, t) = (1 + c_i)e^{-r\tau}` and the map :math:`s_{\min} \mapsto s_{\min}` (as a tensor)."""
    upper = (1.0 + contract.coupon(interval)) * torch.exp(-contract.rate * time_to_date)
    return upper, lambda lower_price: torch.full_like(time_to_date, lower_price)


class AutocallIntervalTrialSolution(torch.nn.Module):
    r"""Trial solution :math:`\Phi_i` of one interval (module docstring).

    Modes: ``"enrichment"`` and ``"learned_profile"`` (hard constraints: exact traces on
    :math:`\Sigma_{t_i}` and on the two lateral faces) or ``"penalty"`` (:math:`\Phi_i = \Psi_i`).

    The continuation value :math:`F_i(s) = \Phi_{i+1}(s, t_i)` is passed as a plain callable, so that the frozen
    network of the next interval is not registered as a sub-module (its weights are neither trained nor saved
    with this interval). :math:`F_i(A)` and :math:`\kappa_i = \partial_s F_i(A)` are computed once at construction
    (float64 copy of the values).

    Args:
        contract: The contract.
        interval: :math:`i \in \{1, \dots, N\}`.
        mode: ``"enrichment"``, ``"learned_profile"`` or ``"penalty"``.
        price_range: Truncation :math:`[s_{\min}, s_{\max}]`.
        backbone: The network :math:`\Psi_i` (input: :math:`(s/A, t)`, output one column).
        delta0, delta1: Radii of the cutoffs, :math:`0 < \delta_0 < \delta_1`.
        continuation: :math:`F_i`, required for :math:`i < N` in every mode.
        similarity_profile: The learned profile (mode ``"learned_profile"`` only).

    Raises:
        ValueError: on inconsistent radii, truncation or arguments.
    """

    MODES = ("enrichment", "learned_profile", "penalty")

    def __init__(self, contract: AutocallContract, interval: int, mode: str, price_range: TruncatedPriceRange,
                 backbone: torch.nn.Module, delta0: float, delta1: float,
                 continuation: Callable[[torch.Tensor], torch.Tensor] | None = None,
                 similarity_profile: WholeLineSimilarityProfile | None = None) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}; got {mode!r}.")
        is_last = interval == contract.number_of_intervals
        if not is_last and continuation is None:
            raise ValueError(f"interval {interval} < N needs the continuation value F_i = Phi_(i+1)(., t_i).")
        if (mode == "learned_profile") != (similarity_profile is not None):
            raise ValueError("a similarity profile is required in mode 'learned_profile' and only there.")
        if not 0.0 < delta0 < delta1:
            raise ValueError(f"need 0 < delta0 < delta1; got {delta0}, {delta1}.")
        jumps = contract.jump_locations(interval)
        if not (price_range.lower + delta1 <= min(jumps) and max(jumps) + delta1 <= price_range.upper):
            raise ValueError(f"the cutoff supports must stay inside (s_min, s_max): need s_min + delta1 <= "
                             f"{min(jumps)} and {max(jumps)} + delta1 <= s_max; got s_min={price_range.lower}, "
                             f"s_max={price_range.upper}, delta1={delta1}.")
        if price_range.lower >= contract.protection_level:
            raise ValueError(f"need s_min < P = {contract.protection_level}; got {price_range.lower}.")
        if is_last and len(jumps) == 2 and 2.0 * delta1 > contract.recall_level - contract.protection_level:
            raise ValueError(f"at maturity the two cutoff supports must be disjoint: need 2 delta1 <= A - P = "
                             f"{contract.recall_level - contract.protection_level:g}; got delta1={delta1}.")
        self.contract = contract
        self.interval = interval
        self.mode = mode
        self.price_range = price_range
        self.backbone = backbone
        self.delta0, self.delta1 = delta0, delta1
        self.similarity_profile = similarity_profile
        self._continuation = continuation
        self.observation_date = contract.interval_end(interval)
        if is_last:
            self.continuation_at_recall_level = None
            self.continuation_slope_at_recall_level = None
            self.jumps = ((contract.recall_level, contract.coupon(interval)),
                          (contract.protection_level, 1.0 - contract.protection_level))
        else:
            dtype = torch.get_default_dtype()
            point = torch.tensor([contract.recall_level], dtype=dtype, requires_grad=True)
            with torch.enable_grad():
                value = continuation(point)
                (slope,) = torch.autograd.grad(value.sum(), point)
            self.continuation_at_recall_level = float(value.detach()[0])
            self.continuation_slope_at_recall_level = float(slope[0])
            self.jumps = ((contract.recall_level, 1.0 + contract.coupon(interval) - self.continuation_at_recall_level),)
        # h_i at the two lateral faces does not depend on t: computed once (the continuation is frozen).
        with torch.no_grad():
            faces = torch.tensor([price_range.lower, price_range.upper], dtype=torch.get_default_dtype())
            frozen_at_faces = self.frozen_part(faces)
        self.frozen_part_at_lower_face = float(frozen_at_faces[0])
        self.frozen_part_at_upper_face = float(frozen_at_faces[1])

    # -- pieces --------------------------------------------------------------------------------------------

    def time_to_date(self, t: torch.Tensor) -> torch.Tensor:
        return self.observation_date - t

    def distance_factor(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r""":math:`d_i = \tau(s - s_{\min})(s_{\max} - s)/(s_{\max} - s_{\min})` (hard modes); 1 in mode penalty."""
        if self.mode == "penalty":
            return torch.ones_like(s)
        return (self.time_to_date(t) * (s - self.price_range.lower) * (self.price_range.upper - s)
                / self.price_range.width)

    def profile(self, xi: torch.Tensor) -> torch.Tensor:
        if self.mode == "learned_profile":
            return self.similarity_profile(xi)
        return whole_line_error_function_profile(xi)

    def cutoff(self, s: torch.Tensor, t: torch.Tensor, jump_location: float) -> torch.Tensor:
        r""":math:`\chi_J = \eta(|s - J|)\,\eta(\tau)`."""
        return (smooth_cutoff(torch.abs(s - jump_location), self.delta0, self.delta1)
                * smooth_cutoff(self.time_to_date(t), self.delta0, self.delta1))

    def enrichment(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r""":math:`E_i = \sum_J \chi_J\Delta_J\Lambda(\xi_J)`; :math:`\Lambda` replaced by :math:`\mathbf 1_{s \ge J}` at :math:`\tau \le 0`."""
        tau = self.time_to_date(t)
        total = torch.zeros_like(s)
        for location, jump in self.jumps:
            positive, xi = similarity_variable(s, location, self.contract.volatility, tau)
            profile = torch.where(positive, self.profile(xi), (s >= location).to(s.dtype))
            total = total + self.cutoff(s, t, location) * jump * profile
        return total

    def exact_part(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r""":math:`U_i`, an exact Black--Scholes solution (:math:`\mathcal L^{BS}U_i = 0`), excluded from the residual."""
        tau = self.time_to_date(t)
        if self.interval == self.contract.number_of_intervals:
            return s - black_scholes_call(s, self.contract.protection_level, self.contract.rate,
                                          self.contract.volatility, tau)
        return -self.continuation_slope_at_recall_level * black_scholes_call(
            s, self.contract.recall_level, self.contract.rate, self.contract.volatility, tau)

    def frozen_part(self, s: torch.Tensor) -> torch.Tensor:
        r""":math:`h_i(s)`, frozen in time, :math:`C^1` in :math:`s`."""
        total = torch.zeros_like(s)
        for location, jump in self.jumps:
            total = total + (1.0 - smooth_cutoff(torch.abs(s - location), self.delta0, self.delta1)) * jump * (
                s >= location).to(s.dtype)
        if self.interval < self.contract.number_of_intervals:
            tangent = (self.continuation_at_recall_level
                       + self.continuation_slope_at_recall_level * (s - self.contract.recall_level))
            total = total + torch.where(s < self.contract.recall_level, self._continuation(s), tangent)
        return total

    def far_field_lift(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r""":math:`\ell_i`, linear in :math:`s`, so that :math:`U_i + E_i + h_i + \ell_i = \psi` on the lateral faces."""
        lower, upper = self.price_range.lower, self.price_range.upper
        tau = self.time_to_date(t)
        datum_upper, datum_lower = far_field_data(self.contract, self.interval, tau)
        s_lower, s_upper = torch.full_like(s, lower), torch.full_like(s, upper)
        defect_lower = datum_lower(lower) - (self.exact_part(s_lower, t) + self.enrichment(s_lower, t)
                                             + self.frozen_part_at_lower_face)
        defect_upper = datum_upper - (self.exact_part(s_upper, t) + self.enrichment(s_upper, t)
                                      + self.frozen_part_at_upper_face)
        return ((upper - s) * defect_lower + (s - lower) * defect_upper) / (upper - lower)

    def network(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r""":math:`\Psi_i(s/A, t)`."""
        return self.backbone(torch.stack([s / self.contract.recall_level, t], dim=-1)).squeeze(-1)

    # -- assembly ------------------------------------------------------------------------------------------

    def non_exact_part(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r""":math:`\Phi_i - U_i`: the part whose Black--Scholes residual is computed by automatic differentiation."""
        if self.mode == "penalty":
            return self.network(s, t)
        return (self.enrichment(s, t) + self.frozen_part(s) + self.far_field_lift(s, t)
                + self.distance_factor(s, t) * self.network(s, t))

    def forward(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r""":math:`\Phi_i(s, t)` for one-dimensional ``s``, ``t`` of equal length."""
        if self.mode == "penalty":
            return self.network(s, t)
        return self.exact_part(s, t) + self.non_exact_part(s, t)

    def terminal_datum(self, s: torch.Tensor) -> torch.Tensor:
        r""":math:`g_i(s)`, with :math:`V(\cdot, t_i^+)` replaced by :math:`F_i` for :math:`i < N` (no gradient)."""
        if self.interval == self.contract.number_of_intervals:
            return self.contract.maturity_payoff(s)
        with torch.no_grad():
            continuation = self._continuation(s)
        return torch.where(s >= self.contract.recall_level,
                           torch.full_like(s, 1.0 + self.contract.coupon(self.interval)), continuation)


def black_scholes_residual(trial_solution: AutocallIntervalTrialSolution, s: torch.Tensor, t: torch.Tensor
                           ) -> torch.Tensor:
    r""":math:`\mathcal L^{BS}(\Phi_i - U_i) = \mathcal L^{BS}\Phi_i` by automatic differentiation; :math:`U_i` is
    excluded since :math:`\mathcal L^{BS}U_i = 0` exactly (its autograd residual is a cancellation of terms of size
    :math:`\tau^{-1/2}` near the kink)."""
    s = s.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    value = trial_solution.non_exact_part(s, t)
    (d_s, d_t) = torch.autograd.grad(value.sum(), (s, t), create_graph=True)
    (d_ss,) = torch.autograd.grad(d_s.sum(), s, create_graph=True)
    contract = trial_solution.contract
    return d_t + 0.5 * contract.volatility**2 * s**2 * d_ss + contract.rate * s * d_s - contract.rate * value


# ---------------------------------------------------------------------------------------------------
# Collocation: uniform group plus one two-sided triangle per jump
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class JumpTriangleMixtureSampling:
    r"""Mixture of the uniform law on :math:`[s_{\min}, s_{\max}] \times \{\tau_{\min} \le \tau \le L\}` and,
    for each jump :math:`J`, the uniform law on the two-sided triangle
    :math:`\mathcal T_J = \{|s - J| + \tau \le \delta_T,\ \tau \ge \tau_{\min}\}` (area :math:`\delta'^2`,
    :math:`\delta' = \delta_T - \tau_{\min}`). With :math:`n_c = \operatorname{round}(p\,n)` points per jump,
    :math:`\bar p = n_c/n`, :math:`u` the uniform density and :math:`q = 1/\delta'^2`, the mixture density is
    :math:`m = (1 - k\bar p)u + \bar p\,q\sum_J\mathbf 1_{\mathcal T_J}` (:math:`k` jumps, disjoint triangles) and the
    weights :math:`w = u/m` make :math:`n^{-1}\sum w f` an unbiased estimator of the uniform mean of :math:`f`.

    Attributes:
        price_range: :math:`[s_{\min}, s_{\max}]`.
        observation_date: :math:`t_i`.
        interval_length: :math:`L = t_i - t_{i-1}`.
        smallest_time_to_date: :math:`\tau_{\min} > 0`.
        jump_locations: The jumps :math:`J`.
        triangle_size: :math:`\delta_T`.
        fraction_per_jump: :math:`p`, with :math:`k p < 1`.
    """

    price_range: TruncatedPriceRange
    observation_date: float
    interval_length: float
    smallest_time_to_date: float
    jump_locations: tuple[float, ...]
    triangle_size: float
    fraction_per_jump: float

    def __post_init__(self) -> None:
        if not 0.0 < self.smallest_time_to_date < self.triangle_size <= self.interval_length:
            raise ValueError(f"need 0 < tau_min < triangle_size <= interval length; got {self.smallest_time_to_date}, "
                             f"{self.triangle_size}, {self.interval_length}.")
        locations = sorted(self.jump_locations)
        if any(b - a < 2.0 * self.triangle_size for a, b in zip(locations[:-1], locations[1:])):
            raise ValueError("the triangles of two jumps overlap: need 2 triangle_size <= distance between jumps.")
        if locations[0] - self.triangle_size < self.price_range.lower or locations[-1] + self.triangle_size > \
                self.price_range.upper:
            raise ValueError("a triangle leaves the truncated price range.")
        if not 0.0 <= self.fraction_per_jump * len(self.jump_locations) < 1.0:
            raise ValueError(f"need 0 <= fraction_per_jump * number_of_jumps < 1; got {self.fraction_per_jump}.")

    def number_of_points_per_jump(self, number_of_points: int) -> int:
        return int(round(self.fraction_per_jump * number_of_points))

    def uniform_density(self) -> float:
        return 1.0 / (self.price_range.width * (self.interval_length - self.smallest_time_to_date))

    def triangle_density(self) -> float:
        return 1.0 / (self.triangle_size - self.smallest_time_to_date) ** 2

    def importance_weights(self, s: torch.Tensor, tau: torch.Tensor, effective_fraction: float) -> torch.Tensor:
        s, tau = s.to(torch.float64), tau.to(torch.float64)
        inside = torch.zeros_like(s, dtype=torch.bool)
        for location in self.jump_locations:
            inside |= (torch.abs(s - location) + tau <= self.triangle_size) & (tau >= self.smallest_time_to_date)
        base = 1.0 - len(self.jump_locations) * effective_fraction
        outside_weight = 1.0 / base
        inside_weight = 1.0 / (base + effective_fraction * self.triangle_density() / self.uniform_density())
        return torch.where(inside, torch.full_like(s, inside_weight), torch.full_like(s, outside_weight))

    def _draw_uniform(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.price_range.lower + self.price_range.width * torch.rand(count, generator=generator, dtype=torch.float64)
        tau = self.smallest_time_to_date + (self.interval_length - self.smallest_time_to_date) * torch.rand(
            count, generator=generator, dtype=torch.float64)
        return s, tau

    def _draw_triangle(self, location: float, count: int, generator: torch.Generator
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        """Uniform on the two-sided triangle of ``location``: a one-sided triangle and an independent sign."""
        first = torch.rand(count, generator=generator, dtype=torch.float64)
        second = torch.rand(count, generator=generator, dtype=torch.float64)
        sign = torch.where(torch.rand(count, generator=generator, dtype=torch.float64) < 0.5, -1.0, 1.0)
        reflect = first + second > 1.0
        first = torch.where(reflect, 1.0 - first, first)
        second = torch.where(reflect, 1.0 - second, second)
        reduced = self.triangle_size - self.smallest_time_to_date
        return location + sign * reduced * first, self.smallest_time_to_date + reduced * second

    def sample_mixture(self, number_of_points: int, generator: torch.Generator, dtype: torch.dtype
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """One batch (uniform group, then one group per jump); returns ``(s, t, weights, statistics)``, ``s`` and
        ``t`` in ``dtype``, ``weights`` in float64."""
        per_jump = self.number_of_points_per_jump(number_of_points)
        uniform_count = number_of_points - per_jump * len(self.jump_locations)
        groups_s, groups_tau = [], []
        s_uniform, tau_uniform = self._draw_uniform(uniform_count, generator)
        groups_s.append(s_uniform)
        groups_tau.append(tau_uniform)
        for location in self.jump_locations:
            s_jump, tau_jump = self._draw_triangle(location, per_jump, generator)
            groups_s.append(s_jump)
            groups_tau.append(tau_jump)
        s, tau = torch.cat(groups_s), torch.cat(groups_tau)
        date = torch.tensor(self.observation_date, dtype=dtype)
        number_of_redraws = 0
        for _ in range(OBSERVATION_DATE_ROUNDING_REDRAW_MAXIMUM_NUMBER_OF_PASSES):
            rounds_to_date = (self.observation_date - tau).to(dtype) >= date
            count = int(rounds_to_date.sum())
            if count == 0:
                break
            number_of_redraws += count
            # Redrawn uniformly: tau_min is so far above the time resolution that this branch is a guard only.
            s_new, tau_new = self._draw_uniform(count, generator)
            s[rounds_to_date], tau[rounds_to_date] = s_new, tau_new
        else:
            raise RuntimeError(f"tau_min is below the time resolution of {dtype} near t_i = {self.observation_date}.")
        effective_fraction = per_jump / number_of_points
        weights = self.importance_weights(s, tau, effective_fraction)
        statistics = {"number_of_uniform_points": uniform_count, "number_of_points_per_jump": per_jump,
                      "number_of_observation_date_rounding_redraws": number_of_redraws}
        return s.to(dtype), (self.observation_date - tau).to(dtype), weights, statistics


@dataclass(frozen=True)
class AutocallPenaltySampling:
    r"""Weighted samplers of the terminal face :math:`\Sigma_{t_i}` and of the two lateral faces (penalty baseline).

    Terminal face: mixture of the uniform law on :math:`[s_{\min}, s_{\max}]` (fraction :math:`1 - p`) and, for each
    jump :math:`J`, a law with :math:`|s - J|` log-uniform on :math:`[x_{\min}, \ell]` and an independent sign
    (fraction :math:`p/k`). Weights :math:`w = u/m`, :math:`u = 1/(s_{\max} - s_{\min})`,
    :math:`m = (1 - p)u + \sum_J (p/k)\,\mathbf 1_{x_{\min} \le |s-J| \le \ell}/(2|s - J|\ln(\ell/x_{\min}))`.
    Lateral faces: :math:`t` uniform on :math:`[t_{i-1}, t_i]`, weight 1.
    """

    price_range: TruncatedPriceRange
    interval_start: float
    observation_date: float
    jump_locations: tuple[float, ...]
    window: float
    smallest_distance: float
    log_uniform_fraction: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.smallest_distance < self.window:
            raise ValueError(f"need 0 < smallest_distance < window; got {self.smallest_distance}, {self.window}.")
        if not 0.0 < self.log_uniform_fraction < 1.0:
            raise ValueError(f"need 0 < log_uniform_fraction < 1; got {self.log_uniform_fraction}.")

    def terminal_weights(self, s: torch.Tensor, effective_fraction: float) -> torch.Tensor:
        s = s.to(torch.float64)
        uniform = 1.0 / self.price_range.width
        log_range = math.log(self.window / self.smallest_distance)
        density = torch.full_like(s, (1.0 - effective_fraction) * uniform)
        for location in self.jump_locations:
            distance = torch.abs(s - location)
            inside = (distance >= self.smallest_distance) & (distance <= self.window)
            safe = torch.where(inside, distance, torch.ones_like(distance))
            density = density + torch.where(
                inside, effective_fraction / len(self.jump_locations) / (2.0 * safe * log_range), torch.zeros_like(s))
        return uniform / density

    def sample(self, number_of_points: int, generator: torch.Generator, dtype: torch.dtype) -> dict:
        per_jump = int(round(self.log_uniform_fraction * number_of_points / len(self.jump_locations)))
        uniform_count = number_of_points - per_jump * len(self.jump_locations)
        parts = [self.price_range.lower + self.price_range.width
                 * torch.rand(uniform_count, generator=generator, dtype=torch.float64)]
        for location in self.jump_locations:
            exponent = torch.rand(per_jump, generator=generator, dtype=torch.float64)
            sign = torch.where(torch.rand(per_jump, generator=generator, dtype=torch.float64) < 0.5, -1.0, 1.0)
            parts.append(location + sign * self.smallest_distance * (self.window / self.smallest_distance) ** exponent)
        terminal_s = torch.cat(parts)
        effective_fraction = per_jump * len(self.jump_locations) / number_of_points
        lateral_t = self.interval_start + (self.observation_date - self.interval_start) * torch.rand(
            2 * number_of_points, generator=generator, dtype=torch.float64)
        return {"terminal_s": terminal_s.to(dtype),
                "terminal_weights": self.terminal_weights(terminal_s, effective_fraction),
                "lower_face_t": lateral_t[:number_of_points].to(dtype),
                "upper_face_t": lateral_t[number_of_points:].to(dtype)}


def penalty_terms(trial_solution: AutocallIntervalTrialSolution, batch: dict) -> dict:
    r"""Weighted mean squared violations of the terminal condition and of the two lateral far-field data."""
    lower, upper = trial_solution.price_range.lower, trial_solution.price_range.upper
    date = trial_solution.observation_date
    terminal_s = batch["terminal_s"]
    terminal_value = trial_solution(terminal_s, torch.full_like(terminal_s, date))
    terminal = torch.mean(batch["terminal_weights"].to(terminal_value.dtype)
                          * (terminal_value - trial_solution.terminal_datum(terminal_s)) ** 2)
    lower_t, upper_t = batch["lower_face_t"], batch["upper_face_t"]
    upper_datum, lower_datum = far_field_data(trial_solution.contract, trial_solution.interval, date - upper_t)
    lower_face = torch.mean((trial_solution(torch.full_like(lower_t, lower), lower_t) - lower_datum(lower)) ** 2)
    upper_face = torch.mean((trial_solution(torch.full_like(upper_t, upper), upper_t) - upper_datum) ** 2)
    return {"terminal": terminal, "lower_face": lower_face, "upper_face": upper_face}
