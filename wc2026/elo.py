"""Ratings Elo para selecciones (metodología World Football Elo).

- K base por importancia del partido (Mundial > continental > eliminatoria > amistoso).
- Factor G por margen de goles (premia goleadas, con rendimiento decreciente).
- Ventaja de localía de 100 pts (salvo sede neutral).
- Se procesa cronológicamente y se guarda el Elo PRE-partido de cada equipo,
  de modo que el modelo de goles use features sin fuga de información (leakage).

Calcular el Elo nosotros mismos (en vez de scrapear) da control total, lo hace
reproducible (parte de la rúbrica) y permite recalcular en vivo con cada resultado.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

K_BY_TIER = {"friendly": 20.0, "other": 30.0, "qualifier": 40.0,
             "continental": 50.0, "world_cup": 60.0}
HOME_ADV = 100.0
BASE = 1500.0


def _goal_factor(gd: int) -> float:
    """Índice G de margen de goles (World Football Elo)."""
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def compute_elo(df: pd.DataFrame):
    """Procesa los partidos en orden y devuelve (df enriquecido, ratings finales).

    El df de salida añade `elo_home_pre` / `elo_away_pre` (rating antes del partido).
    """
    ratings: dict[str, float] = {}
    eh = np.empty(len(df))
    ea = np.empty(len(df))
    for i, row in enumerate(df.itertuples(index=False)):
        h, a = row.home_team, row.away_team
        rh = ratings.get(h, BASE)
        ra = ratings.get(a, BASE)
        eh[i], ea[i] = rh, ra
        ha = 0.0 if row.neutral else HOME_ADV
        we = 1.0 / (1.0 + 10 ** (-(rh + ha - ra) / 400.0))   # expectativa local
        gd = row.home_score - row.away_score
        w = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)     # resultado local
        k = K_BY_TIER.get(row.tier, 30.0) * _goal_factor(gd)
        delta = k * (w - we)
        ratings[h] = rh + delta
        ratings[a] = ra - delta
    out = df.copy()
    out["elo_home_pre"] = eh
    out["elo_away_pre"] = ea
    return out, ratings


def ranking(ratings: dict, top: int = 20) -> pd.DataFrame:
    """Tabla de los mejores equipos por Elo actual (sanity-check)."""
    s = pd.Series(ratings).sort_values(ascending=False)
    return s.head(top).round(1).rename_axis("equipo").reset_index(name="elo")
