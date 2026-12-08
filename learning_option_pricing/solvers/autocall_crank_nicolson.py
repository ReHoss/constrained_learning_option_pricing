r"""Crank--Nicolson solver with Rannacher start-up for the autocall observed at discrete dates (test case 3).

Independent of :mod:`learning_option_pricing.pricing.autocall_reference`: it shares only the contract. It
solves the cascade on a uniform grid in :math:`x = \ln s`, from :math:`Q_N` to :math:`Q_1`, the datum of
:math:`Q_i` at :math:`t_i` being built from its own solution on :math:`Q_{i+1}`.

In :math:`(x, \tau)`, :math:`\tau = t_i - t`: :math:`\partial_\tau V = a\,\partial_{xx}V + b\,\partial_xV - rV` with
:math:`a = \sigma^2/2`, :math:`b = r - \sigma^2/2`, discretised by second-order central differences. Grid:
:math:`\Delta x = |\ln P|/M`, so that :math:`\ln P` and :math:`\ln A = 0` (for :math:`A = 1`; in general
:math:`\ln A` must be a multiple of :math:`\Delta x`) are nodes; :math:`x \in [x_{\mathrm{low}}, x_{\mathrm{high}}]`
(default :math:`[-5, 3]`, rounded outwards to nodes). Lateral Dirichlet data: :math:`V = s` at
:math:`x_{\mathrm{low}}`, :math:`V = (1 + c_i)e^{-r\tau}` at :math:`x_{\mathrm{high}}`.

Time: :math:`K` steps of size :math:`k = (t_i - t_{i-1})/K` per interval; the first two steps are replaced by
four implicit Euler steps of size :math:`k/2` (Rannacher start-up, Giles and Carter 2006, *J. Comput. Finance*
9(4)), after every date, because every datum is discontinuous. At a node where the datum jumps, the datum is the
mean of its two one-sided limits.

Greeks: :math:`\partial_sV = V_x/s`, :math:`\partial_{ss}V = (V_{xx} - V_x)/s^2`, central differences on the grid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from learning_option_pricing.pricing.autocall import AutocallContract


@dataclass
class CrankNicolsonAutocallSolution:
    """Grid solution: ``values[i]`` has shape ``(len(output_steps), len(x))``, at ``tau = step * time_step[i]``."""

    x: np.ndarray
    output_steps: tuple[int, ...]
    time_step: dict
    values: dict

    def time_to_date(self, interval: int) -> np.ndarray:
        return np.asarray(self.output_steps, dtype=np.float64) * self.time_step[interval]

    def greeks(self, interval: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(s, V, dV/ds, d2V/ds2) on the interior nodes, one row per output level."""
        values = self.values[interval]
        spacing = self.x[1] - self.x[0]
        v_x = (values[:, 2:] - values[:, :-2]) / (2.0 * spacing)
        v_xx = (values[:, 2:] - 2.0 * values[:, 1:-1] + values[:, :-2]) / spacing**2
        s = np.exp(self.x[1:-1])
        return s, values[:, 1:-1], v_x / s, (v_xx - v_x) / s**2


def solve_autocall_crank_nicolson(contract: AutocallContract, cells_between_protection_and_recall: int,
                                  steps_per_interval: int, output_steps: tuple[int, ...],
                                  log_price_low: float = -5.0, log_price_high: float = 3.0
                                  ) -> CrankNicolsonAutocallSolution:
    """Solve the cascade; return the solution at ``tau = step * k`` for every ``step`` in ``output_steps`` on each
    interval (``2 <= step <= steps_per_interval``: the steps before 2 are the implicit Euler start-up).

    Raises:
        ValueError: if ``ln A`` is not a node, or on invalid steps.
    """
    if any(not 2 <= step <= steps_per_interval for step in output_steps):
        raise ValueError(f"output steps must lie in [2, {steps_per_interval}]; got {output_steps}.")
    log_protection, log_recall = math.log(contract.protection_level), math.log(contract.recall_level)
    spacing = (log_recall - log_protection) / cells_between_protection_and_recall
    if abs(log_recall / spacing - round(log_recall / spacing)) > 1e-9:
        raise ValueError("ln A must be a multiple of the grid spacing |ln P - ln A| / M.")
    low = log_protection - math.ceil((log_protection - log_price_low) / spacing) * spacing
    high = log_recall + math.ceil((log_price_high - log_recall) / spacing) * spacing
    x = low + spacing * np.arange(int(round((high - low) / spacing)) + 1)
    s = np.exp(x)
    index_protection = int(round((log_protection - low) / spacing))
    index_recall = int(round((log_recall - low) / spacing))
    a, b, r = 0.5 * contract.volatility**2, contract.rate - 0.5 * contract.volatility**2, contract.rate
    lower_coefficient = a / spacing**2 - b / (2.0 * spacing)
    diagonal_coefficient = -2.0 * a / spacing**2 - r
    upper_coefficient = a / spacing**2 + b / (2.0 * spacing)
    interior = x.size - 2

    def step(values: np.ndarray, tau_new: float, k: float, theta: float, coupon_factor: float) -> np.ndarray:
        """One theta-step from tau_new - k to tau_new; boundary values are Dirichlet data."""
        old = values
        operator_old = (lower_coefficient * old[:-2] + diagonal_coefficient * old[1:-1] + upper_coefficient * old[2:])
        new_low, new_high = s[0], coupon_factor * math.exp(-r * tau_new)
        rhs = old[1:-1] + (1.0 - theta) * k * operator_old
        rhs[0] += theta * k * lower_coefficient * new_low
        rhs[-1] += theta * k * upper_coefficient * new_high
        banded = np.zeros((3, interior))
        banded[0, 1:] = -theta * k * upper_coefficient
        banded[1, :] = 1.0 - theta * k * diagonal_coefficient
        banded[2, :-1] = -theta * k * lower_coefficient
        new = np.empty_like(values)
        new[1:-1] = solve_banded((1, 1), banded, rhs)
        new[0], new[-1] = new_low, new_high
        return new

    values_by_interval, time_step_by_interval = {}, {}
    continuation = None
    for interval in range(contract.number_of_intervals, 0, -1):
        coupon = contract.coupon(interval)
        if interval == contract.number_of_intervals:
            datum = np.where(s >= contract.recall_level, 1.0 + coupon,
                             np.where(s >= contract.protection_level, 1.0, s))
            datum[index_protection] = 0.5 * (contract.protection_level + 1.0)
            datum[index_recall] = 0.5 * (1.0 + 1.0 + coupon)
        else:
            datum = np.where(s >= contract.recall_level, 1.0 + coupon, continuation)
            datum[index_recall] = 0.5 * (continuation[index_recall] + 1.0 + coupon)
        datum[0], datum[-1] = s[0], 1.0 + coupon
        k = contract.interval_length(interval) / steps_per_interval
        values, tau = datum, 0.0
        for _ in range(4):  # Rannacher: two steps of size k replaced by four implicit Euler steps of size k / 2
            tau += 0.5 * k
            values = step(values, tau, 0.5 * k, 1.0, 1.0 + coupon)
        stored = {}
        if 2 in output_steps:
            stored[2] = values.copy()
        for index in range(3, steps_per_interval + 1):
            tau = index * k
            values = step(values, tau, k, 0.5, 1.0 + coupon)
            if index in output_steps:
                stored[index] = values.copy()
        values_by_interval[interval] = np.stack([stored[m] for m in output_steps])
        time_step_by_interval[interval] = k
        continuation = values
    return CrankNicolsonAutocallSolution(x=x, output_steps=tuple(output_steps), time_step=time_step_by_interval,
                                         values=values_by_interval)
