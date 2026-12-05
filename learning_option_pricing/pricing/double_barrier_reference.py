# ---------------------------------------------------------------------------
# Provenance (English header added on copy; everything below the closing rule
# of this header is a verbatim, unmodified copy of the source file).
#
# Source:  ~/appendixD/cas_test_2_double_barriere/code/double_barrier_reference.py
#          (preparation document "Cas test 2 : double barrière",
#          cas_test_2_double_barriere.tex, outside this repository).
# SHA-256 of the source file at copy time (2026-12-05):
#          2d8ebdde5d1563254e12950a72065ceeafa229349ceed3b676476c92874c4d79
# Validated there by code/validate.py (image series against an independent
# eigenfunction series, Crank-Nicolson, and the Hull down-and-out put in the
# limit U -> infinity); the checks kept in this repository are in
# test/pricing/test_double_barrier.py.
# The source docstrings are in French and are kept unchanged so that the copy
# stays byte-identical to the validated file below this header.
# Used by experiments/python_scripts/exp_barrier_option/double_knock_out_put.py
# as the reference price (dko_put, numpy, float64, n_max = 8).
# ---------------------------------------------------------------------------
"""Cas test 2 -- double barriere (put double knock-out), fonctions de reference.

Chaque fonction renvoie a une equation du document `cas_test_2_double_barriere.pdf`
(numero entre crochets). Notations du document :

    B < U            barrieres basse et haute, Omega = (B, U)
    tau = T - t      temps a maturite
    y   = ln(s/B)    log-distance a la barriere basse
    y_U = ln(U/s)    log-distance a la barriere haute
    ell = ln(U/B)    largeur logarithmique du corridor
    mu_pm = r -+ sigma^2/2 ... attention : mu_minus = r - sigma^2/2, mu_plus = r + sigma^2/2

Backend : numpy par defaut. Les fonctions n'utilisent que xp.exp, xp.log, xp.sqrt,
xp.where et une fonction de repartition normale `ndtr` ; pour torch, passer
xp=torch, ndtr=torch.special.ndtr (portage non teste ici : torch absent de la machine
de verification).

Convention tau > 0 strictement : a tau = 0 les formules divisent par sigma*sqrt(tau) ;
les appelants doivent tirer tau >= tau_min > 0 (comme pour V_DOD dans le pilote).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr as _scipy_ndtr
from scipy.special import erf as _scipy_erf


# ---------------------------------------------------------------------------
# utilitaires
# ---------------------------------------------------------------------------
def _ndtr_diff(x_hi, x_lo, xp=np, ndtr=_scipy_ndtr):
    """N(x_hi) - N(x_lo) sans cancellation dans la queue droite."""
    right = x_lo > 0
    return xp.where(right, ndtr(-x_lo) - ndtr(-x_hi), ndtr(x_hi) - ndtr(x_lo))


def smooth_step(x, xp=np):
    """zeta(x) = f(x)/(f(x)+f(1-x)), f(x) = exp(-1/x) 1{x>0} : 0 pour x<=0, 1 pour x>=1, C^infty."""
    def f(z):
        zp = xp.where(z > 0, z, 1.0)
        return xp.where(z > 0, xp.exp(-1.0 / zp), 0.0)
    a, b = f(x), f(1.0 - x)
    return a / (a + b)


# ---------------------------------------------------------------------------
# [Lemme 1] masse de survie gaussienne tuee sur (0, ell)
# ---------------------------------------------------------------------------
def survival_mass(s, tau, *, B, U, sigma, drift, c, n_max=8, xp=np, ndtr=_scipy_ndtr):
    """frak P_m(s, tau; c) = P( Y reste dans (0, ell) sur [0, tau] et Y_tau in (0, c) ),
    Y_0 = ln(s/B), dY = m dtau + sigma dW, m = drift, 0 < c <= ell.   [eq. (lemme 1)]

    Serie d'images tronquee a |n| <= n_max."""
    ell = math.log(U / B)
    y = xp.log(s / B)
    sq = sigma * xp.sqrt(tau)
    a = drift / sigma**2
    m_tau = drift * tau
    total = 0.0
    for n in range(-n_max, n_max + 1):
        sh = 2.0 * n * ell
        direct = math.exp(-2.0 * a * n * ell) * _ndtr_diff(
            (c - y + sh - m_tau) / sq, (-y + sh - m_tau) / sq, xp, ndtr)
        image = xp.exp(-2.0 * a * (y + n * ell)) * _ndtr_diff(
            (c + y + sh - m_tau) / sq, (y + sh - m_tau) / sq, xp, ndtr)
        total = total + direct - image
    return total


def tail_bound(tau, *, B, U, sigma, drift, n_max):
    """[Prop. troncature] majorant de |frak P - frak P^{(n_max)}|."""
    ell = math.log(U / B)
    a = abs(drift) / sigma**2
    var = sigma**2 * tau
    D = 2.0 * n_max * ell
    phi = math.exp(-D**2 / (2 * var)) / math.sqrt(2 * math.pi * var)
    return 4.0 * ell * math.exp(a * ell) * phi / (1.0 - math.exp(-2.0 * ell * D / var))


# ---------------------------------------------------------------------------
# [Cor. 1] prix exacts
# ---------------------------------------------------------------------------
def dko_put(s, tau, *, K, B, U, r, sigma, n_max=8, xp=np, ndtr=_scipy_ndtr):
    """V_DKO : put double knock-out, payoff (K-s)^+ sur (B, U)."""
    if K <= B:
        return 0.0 * s
    c = math.log(min(K, U) / B)
    kw = dict(B=B, U=U, sigma=sigma, c=c, n_max=n_max, xp=xp, ndtr=ndtr)
    p_minus = survival_mass(s, tau, drift=r - 0.5 * sigma**2, **kw)
    p_plus = survival_mass(s, tau, drift=r + 0.5 * sigma**2, **kw)
    return K * xp.exp(-r * tau) * p_minus - s * p_plus


def dko_digital(s, tau, *, B, U, r, sigma, n_max=8, xp=np, ndtr=_scipy_ndtr):
    """V_DKOD : digital double knock-out, payoff 1 sur (B, U)."""
    ell = math.log(U / B)
    return xp.exp(-r * tau) * survival_mass(
        s, tau, B=B, U=U, sigma=sigma, drift=r - 0.5 * sigma**2, c=ell,
        n_max=n_max, xp=xp, ndtr=ndtr)


def do_digital(s, tau, *, B, r, sigma, xp=np, ndtr=_scipy_ndtr):
    """V_DOD, equation (15) de la note : payoff 1{s>B}, knock-out en B."""
    sq = sigma * xp.sqrt(tau)
    mu = r - 0.5 * sigma**2
    d1 = (xp.log(s / B) + mu * tau) / sq
    d2 = (xp.log(B / s) + mu * tau) / sq          # d_-(B^2/s, t)
    return xp.exp(-r * tau) * (ndtr(d1) - (s / B) ** (1 - 2 * r / sigma**2) * ndtr(d2))


def uo_digital(s, tau, *, U, r, sigma, xp=np, ndtr=_scipy_ndtr):
    """V_UOD : payoff 1{s<U}, knock-out en U (image miroir de (15))."""
    sq = sigma * xp.sqrt(tau)
    mu = r - 0.5 * sigma**2
    e1 = (xp.log(U / s) - mu * tau) / sq
    e2 = (xp.log(s / U) - mu * tau) / sq
    return xp.exp(-r * tau) * (ndtr(e1) - (s / U) ** (1 - 2 * r / sigma**2) * ndtr(e2))


def european_put(s, tau, *, K, r, sigma, xp=np, ndtr=_scipy_ndtr):
    """V^e : put europeen de Black--Scholes (profil terminal pi du mode BS)."""
    sq = sigma * xp.sqrt(tau)
    dp = (xp.log(s / K) + (r + 0.5 * sigma**2) * tau) / sq
    dm = dp - sq
    return K * xp.exp(-r * tau) * ndtr(-dm) - s * ndtr(-dp)


# ---------------------------------------------------------------------------
# geometrie de l'ansatz
# ---------------------------------------------------------------------------
def composite_distance(s, tau, *, B, U):
    """d_{partial_p Q} = (T-t)(s-B)(U-s)/(U-B)."""
    return tau * (s - B) * (U - s) / (U - B)


def cutoff_lower(s, *, B, delta0, delta1, xp=np):
    """chi_B(s) = 1 - zeta((s-B-delta0)/(delta1-delta0))."""
    return 1.0 - smooth_step((s - B - delta0) / (delta1 - delta0), xp)


def cutoff_upper(s, *, U, delta0, delta1, xp=np):
    """chi_U(s) = 1 - zeta((U-s-delta0)/(delta1-delta0))."""
    return 1.0 - smooth_step((U - s - delta0) / (delta1 - delta0), xp)


def similarity_lower(s, tau, *, B, sigma, xp=np):
    return xp.log(s / B) / (sigma * xp.sqrt(2.0 * tau))


def similarity_upper(s, tau, *, U, sigma, xp=np):
    return xp.log(U / s) / (sigma * xp.sqrt(2.0 * tau))
