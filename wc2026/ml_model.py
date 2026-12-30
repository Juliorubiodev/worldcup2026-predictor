"""Modelo de goles por gradient boosting (Fase D - miembro ML del ensamble).

HistGradientBoostingRegressor con pérdida Poisson sobre features de diferencia
(Elo, localía, importancia del partido). Captura no-linealidades que el GLM lineal
no ve. Árboles poco profundos + regularización para no sobreajustar con datos escasos.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .model import dixon_coles_matrix, RHO, LAMBDA_CLIP, W_BY_TIER

TIER_CODE = {"friendly": 0, "other": 1, "qualifier": 2, "continental": 3, "world_cup": 4}
HALF_LIFE_DAYS = 1095.0


class MLModel:
    def __init__(self, reg, rho=RHO):
        self.reg = reg
        self.rho = rho

    def lambdas(self, elo_home, elo_away, home_field=0.0, tier_code=4):
        rd = (elo_home - elo_away) / 100.0
        Xh = np.array([[rd, home_field, tier_code]])
        Xa = np.array([[-rd, 0.0, tier_code]])
        lh = float(self.reg.predict(Xh)[0])
        la = float(self.reg.predict(Xa)[0])
        lo, hi = LAMBDA_CLIP
        return float(np.clip(lh, lo, hi)), float(np.clip(la, lo, hi))

    def score_matrix(self, lh, la, maxg=10):
        return dixon_coles_matrix(lh, la, self.rho, maxg)

    def matrix(self, elo_home, elo_away, home_field=0.0, maxg=10):
        return self.score_matrix(*self.lambdas(elo_home, elo_away, home_field), maxg=maxg)

    def matrix_for(self, home, away, elo_home, elo_away, home_field=0.0, maxg=10):
        return self.matrix(elo_home, elo_away, home_field, maxg)

    def lambdas_for(self, home, away, elo_home, elo_away, home_field=0.0):
        return self.lambdas(elo_home, elo_away, home_field)


def fit_ml_model(df_elo, today, min_year=2010):
    d = df_elo[df_elo["date"].dt.year >= min_year].copy()
    age = (pd.Timestamp(today) - d["date"]).dt.days.clip(lower=0)
    w = (0.5 ** (age / HALF_LIFE_DAYS)).to_numpy() * d["tier"].map(W_BY_TIER).fillna(0.7).to_numpy()
    rd = (d["elo_home_pre"] - d["elo_away_pre"]).to_numpy() / 100.0
    home_flag = np.where(d["neutral"].to_numpy(), 0.0, 1.0)
    tier = d["tier"].map(TIER_CODE).fillna(1).to_numpy()

    y = np.concatenate([d["home_score"].to_numpy(), d["away_score"].to_numpy()])
    RD = np.concatenate([rd, -rd])
    HOME = np.concatenate([home_flag, np.zeros(len(d))])
    TIER = np.concatenate([tier, tier])
    X = np.column_stack([RD, HOME, TIER])
    W = np.concatenate([w, w])

    reg = HistGradientBoostingRegressor(
        loss="poisson", max_depth=3, learning_rate=0.05, max_iter=400,
        l2_regularization=1.0, min_samples_leaf=80, random_state=0)
    reg.fit(X, y, sample_weight=W)
    return MLModel(reg)
