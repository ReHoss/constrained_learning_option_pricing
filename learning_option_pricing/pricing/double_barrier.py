r"""Double knock-out put (test case 2 of the master note): the estimator with two enriched corners,
the collocation sampler with two :math:`\ell^1` corner triangles, and the boundary samplers of the
penalty baseline P.

Contract. Put payoff :math:`g(s) = (K-s)^+` on the corridor :math:`\Omega = (B_d, B_u)` with
:math:`0 < B_d < B_u < K`, maturity :math:`T`, time to maturity :math:`\tau = T - t`. Then
:math:`g(s) = K - s` on :math:`[B_d, B_u]` and both corners :math:`(B_d, T)` and :math:`(B_u, T)`
are conflicting, with jumps :math:`\Delta_d = K - B_d` and :math:`\Delta_u = K - B_u`.

Estimator of mode E (:class:`DoubleBarrierCornerEnrichedExtension` and
:func:`double_barrier_composite_distance`):

.. math::

    \Phi = E_d + E_u + h + d\,\Psi, \qquad
    d(s,t) = \frac{\tau\,(s-B_d)(B_u-s)}{B_u-B_d},

.. math::

    E_i(s,t) = \chi_i(s,t)\,\Delta_i\,\operatorname{erf}(\xi_i), \qquad
    \xi_d = \frac{\ln(s/B_d)}{\sigma\sqrt{2\tau}}, \qquad
    \xi_u = \frac{\ln(B_u/s)}{\sigma\sqrt{2\tau}},

.. math::

    \chi_i(s,t) = 1 - \zeta\!\left(\frac{r_i - \delta_0}{\delta_1 - \delta_0}\right), \qquad
    r_d = (s - B_d) + \tau, \qquad r_u = (B_u - s) + \tau,

(:math:`\zeta` the :math:`C^\infty` smooth step of
:func:`learning_option_pricing.pricing.barrier._smoothstep01`, so :math:`\chi_i = 1` for
:math:`r_i \le \delta_0` and :math:`\chi_i = 0` for :math:`r_i \ge \delta_1`), and

.. math::

    h(s,t) = \pi(s,t) - \chi_d(s,T)\,\pi(B_d,t) - \chi_u(s,T)\,\pi(B_u,t),

with :math:`\pi(\cdot,t) = e^{\tau\nu_c\partial_{xx}}(K - e^{(\cdot)})^+` at :math:`x = \ln s`,
:math:`\nu_c = \sigma^2/2` (the closed-form split profile
:class:`~learning_option_pricing.pde.real_line_extension_fields.PutPayoffGaussianSemigroupExtensionField`).

Traces, for every :math:`\Psi`, when :math:`\delta_1 \le B_u - B_d`:

- lower face :math:`s = B_d`: :math:`d = 0`, :math:`\xi_d = 0` so :math:`E_d = 0`, :math:`r_u \ge B_u - B_d \ge \delta_1`
  so :math:`E_u = 0`, :math:`\chi_d(B_d,T) = 1` and :math:`\chi_u(B_d,T) = 0` so :math:`h = 0`;
- upper face :math:`s = B_u`: symmetric;
- lid :math:`t = T`, :math:`B_d < s < B_u`: :math:`d = 0`, :math:`\operatorname{erf}(\xi_i) = 1`, and
  :math:`\pi(B_i, T) = \Delta_i`, so :math:`\Phi = \chi_d\Delta_d + \chi_u\Delta_u + g - \chi_d\Delta_d - \chi_u\Delta_u = g`.

At :math:`\tau = 0` the similarity variable is not defined; the profile takes its limit there,
:math:`\operatorname{erf}(+\infty) = 1` for a log-distance :math:`> 0` and :math:`0` on the face. This
convention is used only to evaluate the lid trace: training draws :math:`\tau \ge \tau_{\min} > 0`.

Collocation (:class:`TwoCornerTriangleSampling`). Mixture with fixed group sizes, as the
importance sampling of the two-asset correlated corner (test case 4): a uniform group on
:math:`\Omega_{\tau_{\min}} = (B_d, B_u) \times \{\tau_{\min} \le \tau \le T\}` and one group uniform
on each :math:`\ell^1` corner triangle :math:`\mathcal T_i = \{x_i \ge 0,\ \tau \ge \tau_{\min},\ x_i + \tau \le \delta_T\}`
(:math:`x_d = s - B_d`, :math:`x_u = B_u - s`), with importance weights :math:`w = u/m` so that the
weighted mean of the squared residual is an unbiased estimator of its uniform-measure mean on
:math:`\Omega_{\tau_{\min}}`.

Penalty baseline P (:class:`DoubleBarrierBoundaryPenaltySampling`): :math:`\Phi = \Psi`; the lid and the
two faces are sampled by the uniform / log-uniform mixture
:class:`~learning_option_pricing.pricing.boundary_penalty.LogUniformMixtureOnInterval` in the distance
to the nearest corner.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from learning_option_pricing.pde.real_line_extension_fields import (
    PutPayoffGaussianSemigroupExtensionField,
)
from learning_option_pricing.pricing.barrier import _smoothstep01
from learning_option_pricing.pricing.boundary_penalty import LogUniformMixtureOnInterval


#: Guard on the redraw loop that removes draws whose time rounds to the maturity in the training dtype.
MATURITY_ROUNDING_REDRAW_MAXIMUM_NUMBER_OF_PASSES = 100


@dataclass(frozen=True)
class DoubleBarrierContract:
    r"""Double knock-out put with both corners conflicting: :math:`0 < B_d < B_u < K`.

    Attributes:
        strike: Strike :math:`K`.
        lower_barrier: Lower knock-out barrier :math:`B_d`.
        upper_barrier: Upper knock-out barrier :math:`B_u`.
        rate: Risk-free rate :math:`r`.
        volatility: Volatility :math:`\sigma > 0`.
        maturity: Maturity :math:`T > 0`.
    """

    strike: float
    lower_barrier: float
    upper_barrier: float
    rate: float
    volatility: float
    maturity: float

    def __post_init__(self) -> None:
        if not 0.0 < self.lower_barrier < self.upper_barrier < self.strike:
            raise ValueError(
                f"both corners conflict only when 0 < B_d < B_u < K; got B_d={self.lower_barrier}, "
                f"B_u={self.upper_barrier}, K={self.strike}."
            )
        if self.volatility <= 0.0 or self.maturity <= 0.0:
            raise ValueError(f"need sigma > 0 and T > 0; got {self.volatility}, {self.maturity}.")

    @property
    def lower_jump(self) -> float:
        r""":math:`\Delta_d = K - B_d`, the jump at the lower corner."""
        return self.strike - self.lower_barrier

    @property
    def upper_jump(self) -> float:
        r""":math:`\Delta_u = K - B_u`, the jump at the upper corner."""
        return self.strike - self.upper_barrier

    @property
    def corridor_width(self) -> float:
        r""":math:`B_u - B_d`."""
        return self.upper_barrier - self.lower_barrier


def _broadcast(s: torch.Tensor, t: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
    """``s`` and ``t`` broadcast against each other, ``t`` cast to the dtype and device of ``s``."""
    t_tensor = torch.as_tensor(t, dtype=s.dtype, device=s.device)
    return torch.broadcast_tensors(s, t_tensor)


def double_barrier_composite_distance(
    s: torch.Tensor, t: torch.Tensor, contract: DoubleBarrierContract,
) -> torch.Tensor:
    r""":math:`d(s,t) = (T-t)(s-B_d)(B_u-s)/(B_u-B_d)`, zero on the lid and on both faces."""
    s, t = _broadcast(s, t)
    return ((contract.maturity - t) * (s - contract.lower_barrier) * (contract.upper_barrier - s)
            / contract.corridor_width)


def l1_space_time_corner_cutoff(distance_to_corner: torch.Tensor, delta0: float, delta1: float) -> torch.Tensor:
    r""":math:`\chi = 1 - \zeta((r - \delta_0)/(\delta_1 - \delta_0))` at the :math:`\ell^1` distance
    :math:`r` to a corner: :math:`1` for :math:`r \le \delta_0`, :math:`0` for :math:`r \ge \delta_1`, :math:`C^\infty`."""
    return 1.0 - _smoothstep01((distance_to_corner - delta0) / (delta1 - delta0))


def error_function_of_the_similarity_variable(
    log_distance_to_barrier: torch.Tensor, time_to_maturity: torch.Tensor, volatility: float,
) -> torch.Tensor:
    r""":math:`\operatorname{erf}(\xi)`, :math:`\xi = \ell/(\sigma\sqrt{2\tau})`, :math:`\ell` the log-distance to the barrier.

    At :math:`\tau \le 0` the limit is returned: :math:`1` for :math:`\ell > 0`, :math:`0` for :math:`\ell \le 0`.
    The time to maturity is replaced by one in the discarded branch (safe masking), so that neither
    the value nor the gradient of the selected branch is affected by a division by zero.
    """
    positive_time = time_to_maturity > 0.0
    safe_time_to_maturity = torch.where(positive_time, time_to_maturity, torch.ones_like(time_to_maturity))
    similarity_variable = log_distance_to_barrier / (volatility * torch.sqrt(2.0 * safe_time_to_maturity))
    limit_at_maturity = (log_distance_to_barrier > 0.0).to(log_distance_to_barrier.dtype)
    return torch.where(positive_time, torch.erf(similarity_variable), limit_at_maturity)


class DoubleBarrierCornerEnrichedExtension:
    r"""The data part :math:`g_2 = E_d + E_u + h` of the mode-E estimator (module docstring).

    Callable on ``(s, t)`` of any broadcastable shapes; every operation is a closed form in torch, so
    that the interior residual of :math:`\Phi = g_2 + d\Psi` is obtained by autograd on :math:`\Phi`.

    Args:
        contract: The contract.
        delta0: Inner radius :math:`\delta_0 > 0` of the :math:`\ell^1` space-time cutoffs.
        delta1: Outer radius, :math:`\delta_0 < \delta_1 \le B_u - B_d` (the bound makes each cutoff
            vanish on the opposite face, which the traces require).

    Raises:
        ValueError: If the radii do not satisfy ``0 < delta0 < delta1 <= B_u - B_d``.
    """

    def __init__(self, contract: DoubleBarrierContract, delta0: float, delta1: float) -> None:
        if not 0.0 < delta0 < delta1 <= contract.corridor_width:
            raise ValueError(
                f"need 0 < delta0 < delta1 <= B_u - B_d = {contract.corridor_width:g}; got delta0={delta0}, "
                f"delta1={delta1}."
            )
        self.contract = contract
        self.delta0 = delta0
        self.delta1 = delta1
        # Split profile with the contract's own volatility as comparison volatility (closed form, no quadrature).
        self.split_field = PutPayoffGaussianSemigroupExtensionField(
            K=contract.strike, terminal_time=contract.maturity, comparison_volatility=contract.volatility,
            name="double_barrier_split_semigroup_closed_form",
        )

    # -- pieces ---------------------------------------------------------------------------------

    def terminal_profile(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`\pi(s,t)`, the closed-form split profile, equal to :math:`(K-s)^+` at :math:`t = T`."""
        s, t = _broadcast(s, t)
        return self.split_field.field(torch.log(s), t).reshape(s.shape)

    def lower_cutoff(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`\chi_d(s,t)`, at :math:`r_d = (s - B_d) + (T - t)`."""
        s, t = _broadcast(s, t)
        return l1_space_time_corner_cutoff(
            (s - self.contract.lower_barrier) + (self.contract.maturity - t), self.delta0, self.delta1)

    def upper_cutoff(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`\chi_u(s,t)`, at :math:`r_u = (B_u - s) + (T - t)`."""
        s, t = _broadcast(s, t)
        return l1_space_time_corner_cutoff(
            (self.contract.upper_barrier - s) + (self.contract.maturity - t), self.delta0, self.delta1)

    def lower_enrichment(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`E_d = \chi_d(s,t)\,\Delta_d\,\operatorname{erf}(\xi_d)`."""
        s, t = _broadcast(s, t)
        profile = error_function_of_the_similarity_variable(
            torch.log(s / self.contract.lower_barrier), self.contract.maturity - t, self.contract.volatility)
        return self.lower_cutoff(s, t) * self.contract.lower_jump * profile

    def upper_enrichment(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`E_u = \chi_u(s,t)\,\Delta_u\,\operatorname{erf}(\xi_u)`."""
        s, t = _broadcast(s, t)
        profile = error_function_of_the_similarity_variable(
            torch.log(self.contract.upper_barrier / s), self.contract.maturity - t, self.contract.volatility)
        return self.upper_cutoff(s, t) * self.contract.upper_jump * profile

    def regular_part(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`h = \pi(s,t) - \chi_d(s,T)\,\pi(B_d,t) - \chi_u(s,T)\,\pi(B_u,t)`."""
        s, t = _broadcast(s, t)
        maturity = torch.full_like(s, self.contract.maturity)
        profile_at_lower_barrier = self.terminal_profile(torch.full_like(s, self.contract.lower_barrier), t)
        profile_at_upper_barrier = self.terminal_profile(torch.full_like(s, self.contract.upper_barrier), t)
        return (self.terminal_profile(s, t)
                - self.lower_cutoff(s, maturity) * profile_at_lower_barrier
                - self.upper_cutoff(s, maturity) * profile_at_upper_barrier)

    def singular_part(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`E_d + E_u`."""
        return self.lower_enrichment(s, t) + self.upper_enrichment(s, t)

    def __call__(self, s: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        r""":math:`g_2 = E_d + E_u + h`."""
        return self.singular_part(s, t) + self.regular_part(s, t)


# ---------------------------------------------------------------------------------------------------
# Collocation: uniform group plus one uniform group on each l1 corner triangle
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TwoCornerTriangleSampling:
    r"""Mixture of the uniform law on :math:`\Omega_{\tau_{\min}}` and the uniform laws on the two
    :math:`\ell^1` corner triangles (module docstring).

    With :math:`n` points per batch, :math:`n_c = \operatorname{round}(p\,n)` points are drawn on each
    triangle and :math:`n - 2n_c` uniformly. With :math:`\bar p = n_c/n`,
    :math:`u = 1/((B_u - B_d)(T - \tau_{\min}))`, :math:`q = 2/(\delta_T - \tau_{\min})^2` on a triangle
    and :math:`m = (1 - 2\bar p)\,u + \bar p\,q\,(\mathbf 1_{\mathcal T_d} + \mathbf 1_{\mathcal T_u})`, the
    weights :math:`w = u/m` take two values: :math:`1/(1 - 2\bar p)` outside the triangles and
    :math:`1/((1 - 2\bar p) + \bar p\,q/u)` inside. The triangles are disjoint when
    :math:`2\delta_T \le B_u - B_d` (they may share one point). Because the group sizes are fixed, the
    expectation of :math:`n^{-1}\sum_i w(x_i) f(x_i)` is :math:`\int m\,w\,f = \int u\,f`.

    Triangle draw: :math:`U, V` independent uniform on :math:`[0,1)`, replaced by :math:`(1-U, 1-V)`
    when :math:`U + V > 1` (unit-Jacobian reflection), then :math:`x = \delta' U`,
    :math:`\tau = \tau_{\min} + \delta' V`, :math:`\delta' = \delta_T - \tau_{\min}`.

    Coordinates and weights are computed in float64; the returned ``s`` and ``t = T - tau`` are then
    rounded to the training dtype. A draw whose rounded time equals :math:`T` is redrawn (counted in
    the statistics); at :math:`\tau_{\min} = 10^{-6}` in float32 with :math:`T = 1` it never happens,
    since the float32 spacing below 1 is :math:`6.0\cdot10^{-8}`.

    Attributes:
        lower_barrier: :math:`B_d`.
        upper_barrier: :math:`B_u`.
        maturity: :math:`T`.
        smallest_time_to_maturity: :math:`\tau_{\min} > 0`.
        triangle_size: :math:`\delta_T`, with :math:`\tau_{\min} < \delta_T`,
            :math:`2\delta_T \le B_u - B_d` and :math:`\delta_T \le T`.
        corner_fraction_per_corner: :math:`p`, with :math:`0 \le p` and :math:`2p < 1`.
    """

    lower_barrier: float
    upper_barrier: float
    maturity: float
    smallest_time_to_maturity: float
    triangle_size: float
    corner_fraction_per_corner: float

    def __post_init__(self) -> None:
        width = self.upper_barrier - self.lower_barrier
        if not 0.0 < self.smallest_time_to_maturity < self.triangle_size:
            raise ValueError(f"need 0 < tau_min < triangle_size; got {self.smallest_time_to_maturity}, "
                             f"{self.triangle_size}.")
        if 2.0 * self.triangle_size > width or self.triangle_size > self.maturity:
            raise ValueError(f"need 2 triangle_size <= B_u - B_d = {width:g} and triangle_size <= T; got "
                             f"{self.triangle_size}.")
        if not 0.0 <= self.corner_fraction_per_corner < 0.5:
            raise ValueError(f"need 0 <= corner_fraction_per_corner < 1/2; got {self.corner_fraction_per_corner}.")

    def number_of_points_per_corner(self, number_of_points: int) -> int:
        return int(round(self.corner_fraction_per_corner * number_of_points))

    def effective_fraction_per_corner(self, number_of_points: int) -> float:
        return self.number_of_points_per_corner(number_of_points) / number_of_points

    def uniform_density(self) -> float:
        return 1.0 / ((self.upper_barrier - self.lower_barrier) * (self.maturity - self.smallest_time_to_maturity))

    def triangle_area(self) -> float:
        return 0.5 * (self.triangle_size - self.smallest_time_to_maturity) ** 2

    def weight_inside_a_triangle(self, effective_fraction_per_corner: float) -> float:
        return 1.0 / ((1.0 - 2.0 * effective_fraction_per_corner)
                      + effective_fraction_per_corner / (self.triangle_area() * self.uniform_density()))

    def importance_weights(self, s: torch.Tensor, tau: torch.Tensor, effective_fraction_per_corner: float) -> torch.Tensor:
        r""":math:`w = u/m` at float64 coordinates ``(s, tau)``."""
        s = s.to(torch.float64)
        tau = tau.to(torch.float64)
        inside_lower = (s - self.lower_barrier) + tau <= self.triangle_size
        inside_upper = (self.upper_barrier - s) + tau <= self.triangle_size
        inside_a_triangle = (inside_lower | inside_upper) & (tau >= self.smallest_time_to_maturity)
        outside_weight = 1.0 / (1.0 - 2.0 * effective_fraction_per_corner)
        inside_weight = self.weight_inside_a_triangle(effective_fraction_per_corner)
        return torch.where(inside_a_triangle, torch.full_like(s, inside_weight), torch.full_like(s, outside_weight))

    def _draw_uniform(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.lower_barrier + (self.upper_barrier - self.lower_barrier) * torch.rand(
            count, generator=generator, dtype=torch.float64)
        tau = self.smallest_time_to_maturity + (self.maturity - self.smallest_time_to_maturity) * torch.rand(
            count, generator=generator, dtype=torch.float64)
        return s, tau

    def _draw_triangle(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """``(x, tau)`` uniform on ``{x >= 0, tau >= tau_min, x + tau <= triangle_size}``."""
        first = torch.rand(count, generator=generator, dtype=torch.float64)
        second = torch.rand(count, generator=generator, dtype=torch.float64)
        reflect = first + second > 1.0
        first = torch.where(reflect, 1.0 - first, first)
        second = torch.where(reflect, 1.0 - second, second)
        reduced_size = self.triangle_size - self.smallest_time_to_maturity
        return reduced_size * first, self.smallest_time_to_maturity + reduced_size * second

    def sample_mixture(self, number_of_points: int, generator: torch.Generator, dtype: torch.dtype
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """One batch: uniform group, then lower-corner triangle, then upper-corner triangle, all from ``generator``.

        Returns:
            ``(s, t, weights, statistics)``: ``s`` and ``t`` in ``dtype``, ``weights`` in float64, all of shape
            ``(number_of_points,)``; ``statistics`` counts the points of each group and the redraws.
        """
        number_per_corner = self.number_of_points_per_corner(number_of_points)
        number_uniform = number_of_points - 2 * number_per_corner
        s_uniform, tau_uniform = self._draw_uniform(number_uniform, generator)
        x_lower, tau_lower = self._draw_triangle(number_per_corner, generator)
        x_upper, tau_upper = self._draw_triangle(number_per_corner, generator)
        s = torch.cat([s_uniform, self.lower_barrier + x_lower, self.upper_barrier - x_upper])
        tau = torch.cat([tau_uniform, tau_lower, tau_upper])
        group = torch.cat([torch.zeros(number_uniform, dtype=torch.long),
                           torch.ones(number_per_corner, dtype=torch.long),
                           torch.full((number_per_corner,), 2, dtype=torch.long)])
        number_of_redraws = 0
        for _ in range(MATURITY_ROUNDING_REDRAW_MAXIMUM_NUMBER_OF_PASSES):
            rounds_to_maturity = (self.maturity - tau).to(dtype) >= torch.tensor(self.maturity, dtype=dtype)
            count = int(rounds_to_maturity.sum())
            if count == 0:
                break
            number_of_redraws += count
            for group_index in (0, 1, 2):
                selected = rounds_to_maturity & (group == group_index)
                selected_count = int(selected.sum())
                if selected_count == 0:
                    continue
                if group_index == 0:
                    s[selected], tau[selected] = self._draw_uniform(selected_count, generator)
                else:
                    x_new, tau_new = self._draw_triangle(selected_count, generator)
                    s[selected] = (self.lower_barrier + x_new if group_index == 1 else self.upper_barrier - x_new)
                    tau[selected] = tau_new
        else:
            raise RuntimeError("the maturity-rounding redraw did not converge; tau_min is below the time resolution "
                               f"of {dtype} near T = {self.maturity}.")
        weights = self.importance_weights(s, tau, self.effective_fraction_per_corner(number_of_points))
        statistics = {"number_of_uniform_points": number_uniform, "number_of_points_per_corner": number_per_corner,
                      "number_of_maturity_rounding_redraws": number_of_redraws}
        return s.to(dtype), (self.maturity - tau).to(dtype), weights, statistics


# ---------------------------------------------------------------------------------------------------
# Penalty baseline P: weighted samplers of the lid and of the two faces
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DoubleBarrierBoundaryPenaltySampling:
    r"""Weighted samplers of the lid :math:`\{t = T\}` and of the faces :math:`\{s = B_d\}`, :math:`\{s = B_u\}`.

    Lid: each half is parametrised by the distance :math:`x \in (0, (B_u - B_d)/2)` to its corner,
    :math:`s = B_d + x` (lower half) or :math:`s = B_u - x` (upper half), :math:`x` from a
    :class:`LogUniformMixtureOnInterval`; the two halves have equal numbers of points, so the weighted
    mean over the whole lid is an unbiased estimator of the normalised lid integral. Faces:
    :math:`t = T - \tau`, :math:`\tau` from a mixture of length :math:`T`.

    Attributes:
        lower_barrier: :math:`B_d`.
        upper_barrier: :math:`B_u`.
        maturity: :math:`T`.
        smallest_distance_to_corner_on_the_lid: Lower end of the log-uniform law on the lid.
        smallest_time_to_maturity_on_the_faces: Lower end of the log-uniform law on the faces.
        log_uniform_fraction: Fraction of log-uniform points in each mixture, in :math:`(0, 1)`.
    """

    lower_barrier: float
    upper_barrier: float
    maturity: float
    smallest_distance_to_corner_on_the_lid: float = 1e-6
    smallest_time_to_maturity_on_the_faces: float = 1e-6
    log_uniform_fraction: float = 0.5

    @property
    def lid_half_law(self) -> LogUniformMixtureOnInterval:
        return LogUniformMixtureOnInterval(0.5 * (self.upper_barrier - self.lower_barrier),
                                           self.smallest_distance_to_corner_on_the_lid, self.log_uniform_fraction)

    @property
    def face_law(self) -> LogUniformMixtureOnInterval:
        return LogUniformMixtureOnInterval(self.maturity, self.smallest_time_to_maturity_on_the_faces,
                                           self.log_uniform_fraction)

    def __post_init__(self) -> None:
        if not 0.0 < self.lower_barrier < self.upper_barrier:
            raise ValueError(f"need 0 < B_d < B_u; got {self.lower_barrier}, {self.upper_barrier}.")
        _ = self.lid_half_law, self.face_law  # validates the two mixtures

    def sample(self, number_of_points_per_face: int, generator: torch.Generator, dtype: torch.dtype) -> dict:
        """Lid (lower half, then upper half), lower face, upper face, in this order, from ``generator``.

        Returns:
            ``{"lid_s", "lid_weights", "lower_face_t", "lower_face_weights", "upper_face_t",
            "upper_face_weights"}``; coordinates in ``dtype``, weights in float64.
        """
        if number_of_points_per_face < 2 or number_of_points_per_face % 2 != 0:
            raise ValueError(f"the lid is split into two equal halves: need an even number of points per face >= 2; "
                             f"got {number_of_points_per_face}.")
        half = number_of_points_per_face // 2
        x_lower, weights_lower = self.lid_half_law.sample(half, generator)
        x_upper, weights_upper = self.lid_half_law.sample(half, generator)
        tau_lower_face, weights_lower_face = self.face_law.sample(number_of_points_per_face, generator)
        tau_upper_face, weights_upper_face = self.face_law.sample(number_of_points_per_face, generator)
        return {
            "lid_s": torch.cat([self.lower_barrier + x_lower, self.upper_barrier - x_upper]).to(dtype),
            "lid_weights": torch.cat([weights_lower, weights_upper]),
            "lower_face_t": (self.maturity - tau_lower_face).to(dtype),
            "lower_face_weights": weights_lower_face,
            "upper_face_t": (self.maturity - tau_upper_face).to(dtype),
            "upper_face_weights": weights_upper_face,
        }


def double_barrier_boundary_constraint_violations(model: torch.nn.Module, contract: DoubleBarrierContract,
                                                  smallest_distance: float = 1e-6, points_per_scale: int = 2001,
                                                  corner_window: float = 0.1) -> dict:
    r"""Sup-norm violations of the lid and face conditions of the double knock-out put on deterministic grids,
    in the dtype of the model parameters (the two-barrier analogue of
    :func:`learning_option_pricing.pricing.boundary_penalty.boundary_constraint_violations`).

    Grids, as in the one-barrier function: each half of the lid, :math:`s = B_d + x` and :math:`s = B_u - x`, takes
    the union of a geometric grid of the distance :math:`x` to its corner on :math:`[x_{\min}, (B_u-B_d)/2]` and a
    uniform grid of :math:`(0, (B_u-B_d)/2]`; each face takes the same union for the time to maturity
    :math:`\tau = T - t` on :math:`[x_{\min}, T]` and :math:`(0, T]`; :math:`x_{\min}` = ``smallest_distance``. The
    corners (:math:`x = 0` or :math:`\tau = 0`), where the lid and face data disagree, are excluded. Points whose
    value rounded to the model dtype equals a barrier (lid) or the maturity (faces) are excluded too, and counted.

    Returns:
        ``lid_max_abs_violation`` :math:`\max|\Phi(s,T)-(K-s)^+|`, ``lower_face_max_abs_violation``
        :math:`\max|\Phi(B_d,t)|`, ``upper_face_max_abs_violation`` :math:`\max|\Phi(B_u,t)|`, each also restricted
        to the points at distance (lid) or time to maturity (faces) larger than ``corner_window``
        (``..._outside_corner``), the location of each maximum, the numbers of points and of excluded points.
    """
    def distances(length: float) -> torch.Tensor:
        geometric = torch.logspace(math.log10(smallest_distance), math.log10(length), points_per_scale,
                                   dtype=torch.float64)
        uniform = torch.linspace(0.0, length, points_per_scale, dtype=torch.float64)[1:]
        return torch.sort(torch.cat([geometric, uniform])).values

    parameter = next(model.parameters())
    dtype, device = parameter.dtype, parameter.device
    half_width = 0.5 * contract.corridor_width
    lid_distance = distances(half_width)
    lid_s = torch.cat([contract.lower_barrier + lid_distance, contract.upper_barrier - lid_distance]).to(dtype)
    lid_distance = torch.cat([lid_distance, lid_distance])
    face_tau = distances(contract.maturity)
    face_t = (contract.maturity - face_tau).to(dtype)
    lower_barrier, upper_barrier, maturity = (torch.tensor(x, dtype=dtype) for x in
                                              (contract.lower_barrier, contract.upper_barrier, contract.maturity))
    lid_kept = (lid_s != lower_barrier) & (lid_s != upper_barrier)
    face_kept = face_t != maturity
    lid_s, lid_distance = lid_s[lid_kept], lid_distance[lid_kept]
    face_t, face_tau = face_t[face_kept], face_tau[face_kept]
    with torch.no_grad():
        lid_values = model(torch.stack([lid_s, torch.full_like(lid_s, contract.maturity)], dim=1).to(device))
        lower_values = model(torch.stack([torch.full_like(face_t, contract.lower_barrier), face_t], dim=1).to(device))
        upper_values = model(torch.stack([torch.full_like(face_t, contract.upper_barrier), face_t], dim=1).to(device))
    lid_s64 = lid_s.double()
    lid_error = (lid_values.squeeze(-1).double().cpu() - torch.clamp(contract.strike - lid_s64, min=0.0)).abs()
    lower_error = lower_values.squeeze(-1).double().cpu().abs()
    upper_error = upper_values.squeeze(-1).double().cpu().abs()

    def maximum(error: torch.Tensor, location: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[float, float]:
        if mask is not None:
            error, location = error[mask], location[mask]
        index = int(torch.argmax(error))
        return float(error[index]), float(location[index])

    record = {}
    for name, error, location, distance, location_name in (
            ("lid", lid_error, lid_s64, lid_distance, "price"),
            ("lower_face", lower_error, face_tau, face_tau, "time_to_maturity"),
            ("upper_face", upper_error, face_tau, face_tau, "time_to_maturity")):
        value, where = maximum(error, location)
        value_outside, where_outside = maximum(error, location, distance > corner_window)
        record[f"{name}_max_abs_violation"] = value
        record[f"{name}_max_abs_violation_{location_name}"] = where
        record[f"{name}_max_abs_violation_outside_corner"] = value_outside
        record[f"{name}_max_abs_violation_outside_corner_{location_name}"] = where_outside
    record["boundary_violation_grid"] = {
        "smallest_distance": smallest_distance, "points_per_scale": points_per_scale, "corner_window": corner_window,
        "lid_points": int(lid_kept.sum()), "lid_points_excluded_by_rounding": int((~lid_kept).sum()),
        "face_points": int(face_kept.sum()), "face_points_excluded_by_rounding": int((~face_kept).sum()),
        "dtype": str(dtype)}
    return record
