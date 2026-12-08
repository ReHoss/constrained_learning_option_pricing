r"""Reference prices of the autocall observed at discrete dates (test case 3), in float64.

Last interval :math:`Q_N` (closed form). The datum :math:`g_N = \min(s, P) + c_N\mathbf 1_{s \ge A} + (1 - P)\mathbf 1_{s \ge P}`
gives

.. math::

    V(s,t) = s - C(s;P,\tau) + c_N\,D(s;A,\tau) + (1 - P)\,D(s;P,\tau), \qquad \tau = T - t,

with :math:`C` the Black--Scholes call and :math:`D(s;K,\tau) = e^{-r\tau}N(d_2)` the cash-or-nothing digital.

Earlier intervals :math:`Q_i`, :math:`i < N` (exact Gaussian convolution in time, quadrature in space). With
:math:`m = \ln s + (r - \sigma^2/2)\tau` and :math:`\tau = t_i - t`,

.. math::

    V(s,t) = (1 + c_i)\,D(s;A,\tau) + e^{-r\tau}\int_{-\infty}^{z_A} F_{i+1}\big(e^{m + \sigma\sqrt\tau z}\big)\,\varphi(z)\,dz,
    \qquad z_A = \frac{\ln A - m}{\sigma\sqrt\tau},

where :math:`F_{i+1} = V(\cdot, t_i)` computed on :math:`Q_{i+1}` and :math:`\varphi` the standard normal density.
The integral is computed by Gauss--Legendre quadrature on :math:`[-z_{\mathrm{tail}}, \min(z_A, z_{\mathrm{tail}})]`
(:math:`z_{\mathrm{tail}} = 12`: the discarded Gaussian mass is :math:`2N(-12) = 3.6\cdot10^{-33}`, times
:math:`\sup|F| \le 1 + \max c_i`). :math:`F_{i+1}` is evaluated in closed form when :math:`i + 1 = N`, and
otherwise from a cubic spline (in :math:`x = \ln s`) of :math:`V(\cdot, t_{i+1})` tabulated on
:math:`[x_{\mathrm{low}}, \ln A + 0.5]`, where :math:`V(\cdot, t_{i+1}) \in C^\infty` (:math:`\tau > 0`).
Below :math:`x_{\mathrm{low}}` the asymptotic value :math:`F(s) = s` is used (the path stays below :math:`P` until
maturity with probability one up to a Gaussian tail, and :math:`e^{-r\tau}\mathbb E[S] = s`); the number of
quadrature nodes that use it is counted (:attr:`AutocallReferencePricer.number_of_asymptotic_evaluations`).

Independent check: :func:`monte_carlo_autocall_price` (exact simulation at the dates, statistical error only).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from learning_option_pricing.pricing.autocall import AutocallContract


TAIL_STANDARD_DEVIATIONS = 12.0


def black_scholes_call_numpy(s: np.ndarray, strike: float, rate: float, volatility: float, tau: float) -> np.ndarray:
    if tau <= 0.0:
        return np.maximum(s - strike, 0.0)
    deviation = volatility * math.sqrt(tau)
    d1 = (np.log(s / strike) + (rate + 0.5 * volatility**2) * tau) / deviation
    return s * ndtr(d1) - strike * math.exp(-rate * tau) * ndtr(d1 - deviation)


def cash_or_nothing_digital_numpy(s: np.ndarray, strike: float, rate: float, volatility: float, tau: float
                                  ) -> np.ndarray:
    if tau <= 0.0:
        return (s >= strike).astype(np.float64)
    deviation = volatility * math.sqrt(tau)
    d2 = (np.log(s / strike) + (rate - 0.5 * volatility**2) * tau) / deviation
    return math.exp(-rate * tau) * ndtr(d2)


class AutocallReferencePricer:
    """Reference price :math:`V` on every interval (module docstring).

    Args:
        contract: The contract.
        log_price_lower: :math:`x_{\\mathrm{low}}` of the spline tables.
        number_of_table_points: Points of each spline table.
        number_of_quadrature_nodes: Gauss--Legendre nodes per evaluation point.
    """

    def __init__(self, contract: AutocallContract, log_price_lower: float = math.log(1e-4),
                 number_of_table_points: int = 6001, number_of_quadrature_nodes: int = 256) -> None:
        self.contract = contract
        self.log_price_lower = log_price_lower
        self.log_price_upper = math.log(contract.recall_level) + 0.5
        self.number_of_table_points = number_of_table_points
        self.nodes, self.quadrature_weights = np.polynomial.legendre.leggauss(number_of_quadrature_nodes)
        self.number_of_asymptotic_evaluations = 0
        # tables[i] is the spline of x -> V(e^x, t_i) computed on Q_(i+1), for 1 <= i <= N - 2.
        self.tables: dict[int, CubicSpline] = {}
        grid = np.linspace(log_price_lower, self.log_price_upper, number_of_table_points)
        for date_index in range(contract.number_of_intervals - 2, 0, -1):
            next_interval = date_index + 1
            values = self.price_on_interval(next_interval, np.exp(grid), contract.interval_length(next_interval))
            self.tables[date_index] = CubicSpline(grid, values)

    # -- terminal data -----------------------------------------------------------------------------------

    def continuation_value(self, date_index: int, s: np.ndarray) -> np.ndarray:
        r""":math:`V(s, t_i)` computed on :math:`Q_{i+1}` (the value just after the observation at :math:`t_i`), for
        :math:`i = ` ``date_index`` :math:`< N`."""
        contract = self.contract
        if date_index == contract.number_of_intervals - 1:
            return self.price_on_interval(contract.number_of_intervals, s, contract.interval_length(date_index + 1))
        x = np.log(s)
        below = x < self.log_price_lower
        self.number_of_asymptotic_evaluations += int(below.sum())
        return np.where(below, s, self.tables[date_index](np.clip(x, self.log_price_lower, self.log_price_upper)))

    def terminal_datum(self, interval: int, s: np.ndarray) -> np.ndarray:
        r""":math:`g_i(s)` with the exact continuation value."""
        contract = self.contract
        if interval == contract.number_of_intervals:
            return np.where(s >= contract.recall_level, 1.0 + contract.coupons[-1],
                            np.where(s >= contract.protection_level, 1.0, s))
        return np.where(s >= contract.recall_level, 1.0 + contract.coupon(interval),
                        self.continuation_value(interval, s))

    # -- prices ------------------------------------------------------------------------------------------

    def price_on_interval(self, interval: int, s: np.ndarray, tau: float) -> np.ndarray:
        r""":math:`V(s, t_i - \tau)` on :math:`Q_i`, :math:`0 \le \tau \le t_i - t_{i-1}`; :math:`g_i` at :math:`\tau = 0`."""
        contract = self.contract
        s = np.asarray(s, dtype=np.float64)
        if tau < 0.0 or tau > contract.interval_length(interval) * (1.0 + 1e-12):
            raise ValueError(f"tau must lie in [0, {contract.interval_length(interval)}]; got {tau}.")
        if tau == 0.0:
            return self.terminal_datum(interval, s)
        r, sigma = contract.rate, contract.volatility
        if interval == contract.number_of_intervals:
            return (s - black_scholes_call_numpy(s, contract.protection_level, r, sigma, tau)
                    + contract.coupons[-1] * cash_or_nothing_digital_numpy(s, contract.recall_level, r, sigma, tau)
                    + (1.0 - contract.protection_level)
                    * cash_or_nothing_digital_numpy(s, contract.protection_level, r, sigma, tau))
        deviation = sigma * math.sqrt(tau)
        mean = np.log(s) + (r - 0.5 * sigma**2) * tau
        upper = np.minimum((math.log(contract.recall_level) - mean) / deviation, TAIL_STANDARD_DEVIATIONS)
        lower = -TAIL_STANDARD_DEVIATIONS
        half_width = np.maximum(upper - lower, 0.0)[:, None] / 2.0
        z = lower + half_width * (self.nodes[None, :] + 1.0)
        density = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
        continuation = self.continuation_value(interval, np.exp(mean[:, None] + deviation * z))
        integral = np.sum(self.quadrature_weights[None, :] * half_width * density * continuation, axis=1)
        return ((1.0 + contract.coupon(interval))
                * cash_or_nothing_digital_numpy(s, contract.recall_level, r, sigma, tau)
                + math.exp(-r * tau) * integral)

    def price_and_greeks_on_interval(self, interval: int, s: np.ndarray, tau: float
                                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""(:math:`V`, :math:`\partial_sV`, :math:`\partial_{ss}V`) at :math:`(s, t_i - \tau)`, :math:`\tau > 0`.

        With :math:`x = \ln s`, :math:`\partial_sV = V_x/s` and :math:`\partial_{ss}V = (V_{xx} - V_x)/s^2`.

        - :math:`Q_N`: closed form, :math:`\partial_s(s - C) = 1 - N(d_1)`, :math:`\partial_{ss}(s - C) = -\varphi(d_1)/(s\sigma\sqrt\tau)`,
          :math:`\partial_s D = e^{-r\tau}\varphi(d_2)/(s\sigma\sqrt\tau)`, :math:`\partial_{ss}D = -e^{-r\tau}\varphi(d_2)d_1/(s^2\sigma^2\tau)`.
        - :math:`Q_i`, :math:`i < N`: in the integral written in the absolute log-price :math:`y`, only the Gaussian kernel
          depends on :math:`x`; with :math:`y = m + \sigma\sqrt\tau z`, :math:`\partial_x` multiplies the integrand by
          :math:`z/(\sigma\sqrt\tau)` and :math:`\partial_{xx}` by :math:`(z^2 - 1)/(\sigma^2\tau)`, so no derivative of the
          continuation value is needed (same quadrature as the price).
        """
        contract = self.contract
        s = np.asarray(s, dtype=np.float64)
        if not 0.0 < tau <= contract.interval_length(interval) * (1.0 + 1e-6):
            raise ValueError(f"tau must lie in (0, {contract.interval_length(interval)}]; got {tau}.")
        r, sigma = contract.rate, contract.volatility
        deviation = sigma * math.sqrt(tau)
        discount = math.exp(-r * tau)

        def digital_with_greeks(strike: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            d1 = (np.log(s / strike) + (r + 0.5 * sigma**2) * tau) / deviation
            d2 = d1 - deviation
            density = np.exp(-0.5 * d2**2) / math.sqrt(2.0 * math.pi)
            return (discount * ndtr(d2), discount * density / (s * deviation),
                    -discount * density * d1 / (s**2 * deviation**2))

        if interval == contract.number_of_intervals:
            strike = contract.protection_level
            d1 = (np.log(s / strike) + (r + 0.5 * sigma**2) * tau) / deviation
            value = s - black_scholes_call_numpy(s, strike, r, sigma, tau)
            delta = 1.0 - ndtr(d1)
            gamma = -np.exp(-0.5 * d1**2) / math.sqrt(2.0 * math.pi) / (s * deviation)
            for strike_of_digital, weight in ((contract.recall_level, contract.coupons[-1]),
                                              (contract.protection_level, 1.0 - contract.protection_level)):
                d_value, d_delta, d_gamma = digital_with_greeks(strike_of_digital)
                value, delta, gamma = value + weight * d_value, delta + weight * d_delta, gamma + weight * d_gamma
            return value, delta, gamma
        mean = np.log(s) + (r - 0.5 * sigma**2) * tau
        upper = np.minimum((math.log(contract.recall_level) - mean) / deviation, TAIL_STANDARD_DEVIATIONS)
        lower = -TAIL_STANDARD_DEVIATIONS
        half_width = np.maximum(upper - lower, 0.0)[:, None] / 2.0
        z = lower + half_width * (self.nodes[None, :] + 1.0)
        weighted = (self.quadrature_weights[None, :] * half_width * np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
                    * self.continuation_value(interval, np.exp(mean[:, None] + deviation * z)))
        integral = discount * np.sum(weighted, axis=1)
        integral_x = discount * np.sum(weighted * z, axis=1) / deviation
        integral_xx = discount * np.sum(weighted * (z**2 - 1.0), axis=1) / deviation**2
        d_value, d_delta, d_gamma = digital_with_greeks(contract.recall_level)
        coupon = 1.0 + contract.coupon(interval)
        return (coupon * d_value + integral, coupon * d_delta + integral_x / s,
                coupon * d_gamma + (integral_xx - integral_x) / s**2)

    def price(self, s: np.ndarray, t: float) -> np.ndarray:
        r""":math:`V(s, t)` for :math:`0 \le t < T`, on the interval with :math:`t_{i-1} \le t < t_i`."""
        for interval in range(1, self.contract.number_of_intervals + 1):
            if self.contract.interval_start(interval) <= t < self.contract.interval_end(interval):
                return self.price_on_interval(interval, s, self.contract.interval_end(interval) - t)
        raise ValueError(f"t must lie in [0, T); got {t}.")


def monte_carlo_autocall_price(contract: AutocallContract, s0: float, number_of_paths: int,
                               generator: np.random.Generator) -> tuple[float, float]:
    r"""(mean, standard error) of the discounted payoff at :math:`t = 0`, by exact simulation of :math:`S_{t_i}`."""
    log_price = np.full(number_of_paths, math.log(s0))
    alive = np.ones(number_of_paths, dtype=bool)
    discounted_payoff = np.zeros(number_of_paths)
    previous = 0.0
    r, sigma = contract.rate, contract.volatility
    for interval in range(1, contract.number_of_intervals + 1):
        date = contract.interval_end(interval)
        step = date - previous
        log_price += (r - 0.5 * sigma**2) * step + sigma * math.sqrt(step) * generator.standard_normal(number_of_paths)
        price = np.exp(log_price)
        discount = math.exp(-r * date)
        if interval < contract.number_of_intervals:
            recalled = alive & (price >= contract.recall_level)
            discounted_payoff[recalled] = discount * (1.0 + contract.coupon(interval))
            alive &= ~recalled
        else:
            payoff = np.where(price >= contract.recall_level, 1.0 + contract.coupons[-1],
                              np.where(price >= contract.protection_level, 1.0, price))
            discounted_payoff[alive] = discount * payoff[alive]
        previous = date
    return float(discounted_payoff.mean()), float(discounted_payoff.std(ddof=1) / math.sqrt(number_of_paths))
