"""Integración con el mercado de apuestas.

El cierre de Pinnacle/Betfair es el baseline a vencer y, a la vez, integra "todos
los factores" (alineaciones, lesiones, clima, motivación). Procedimiento:
  1. Quitar el margen (de-vig): multiplicativo (base) o Shin (corrige sesgo
     favorito-longshot).
  2. Mezclar con el modelo por log-opinion pooling (media geométrica ponderada).
  3. Reescalar la matriz de marcadores para que respete el 1X2 mezclado.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

from .decision import outcome_probs


def implied_multiplicative(odds):
    """Probabilidades implícitas quitando el margen por normalización simple."""
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum()


def implied_shin(odds):
    """De-vig por el método de Shin (resuelve z tal que Σp = 1)."""
    o = np.asarray(odds, dtype=float)
    inv = 1.0 / o
    Pi = inv.sum()
    c = inv ** 2 / Pi

    def total(z):
        p = (np.sqrt(z * z + 4 * (1 - z) * c) - z) / (2 * (1 - z))
        return p.sum() - 1.0

    try:
        z = brentq(total, 1e-9, 0.5)
        p = (np.sqrt(z * z + 4 * (1 - z) * c) - z) / (2 * (1 - z))
        return p / p.sum()
    except Exception:
        return implied_multiplicative(odds)


def total_mu_from_over(p_over, line):
    """Goles totales esperados (μ) implícitos por el mercado de Over/Under.

    Resuelve μ tal que P(Poisson(μ) ≥ ceil(line)) = p_over. Para line=2.5 → P(total≥3).
    """
    from scipy.stats import poisson
    from scipy.optimize import brentq
    k = int(line) + 1
    try:
        return brentq(lambda mu: (1.0 - poisson.cdf(k - 1, mu)) - p_over, 0.1, 9.0)
    except Exception:                                  # noqa: BLE001
        return None


def margin_mu_from_handicap(point_home, p_cover_home, total_mu):
    """Margen esperado (goles local − visita) implícito por el hándicap asiático.

    El hándicap home `point_home` (p.ej. −2.5) y la prob. de cubrir `p_cover_home` (ya
    sin margen) fijan el umbral y la confianza. Aprox. normal de la diferencia de goles con
    σ≈√(goles totales): P(D > umbral) = p_cover  →  μ = umbral + σ·Φ⁻¹(p_cover)."""
    from scipy.stats import norm
    try:
        thr = -float(point_home)                       # margen que el local debe superar para cubrir
        sigma = max(0.5, float(total_mu)) ** 0.5
        p = min(0.99, max(0.01, float(p_cover_home)))
        return float(thr + sigma * norm.ppf(p))
    except Exception:                                  # noqa: BLE001
        return None


def log_pool(p_model, p_market, w_model=0.30, eps=1e-6):
    """Log-opinion pooling: media geométrica ponderada de dos distribuciones."""
    pm = np.clip(np.asarray(p_model, float), eps, 1.0)
    pk = np.clip(np.asarray(p_market, float), eps, 1.0)
    z = w_model * np.log(pm) + (1.0 - w_model) * np.log(pk)
    p = np.exp(z)
    return p / p.sum()


def apply_market_to_matrix(M, target_1x2):
    """Reescala la matriz para que su 1X2 coincida con `target_1x2` = (pH, pD, pA)."""
    n = M.shape[0] - 1
    idx = np.arange(n + 1)
    d = idx[:, None] - idx[None, :]
    pH, pD, pA = outcome_probs(M)
    tH, tD, tA = target_1x2
    M2 = M.astype(float).copy()
    if pH > 0:
        M2[d > 0] *= tH / pH
    if pD > 0:
        M2[d == 0] *= tD / pD
    if pA > 0:
        M2[d < 0] *= tA / pA
    return M2 / M2.sum()
