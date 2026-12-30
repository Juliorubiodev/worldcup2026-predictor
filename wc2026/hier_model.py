"""Modelo bayesiano jerárquico de goles (Fase D - miembro bayesiano del ensamble).

Poisson con efectos de ATAQUE y DEFENSA por selección y regularización L2 (sklearn
PoissonRegressor con alpha). La penalización L2 equivale a un prior Gaussiano sobre los
efectos de equipo → PARTIAL POOLING: los equipos con pocos partidos se encogen hacia la
media (el MAP de un modelo Bayes jerárquico tipo Baio-Blangiardo, sin MCMC/PyMC).

    log λ_local    = μ + att[local]  + def[visita] + γ·localía
    log λ_visitante= μ + att[visita] + def[local]
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import PoissonRegressor

from .model import dixon_coles_matrix, RHO, LAMBDA_CLIP, W_BY_TIER

HALF_LIFE_DAYS = 1095.0


class HierModel:
    def __init__(self, mu, gamma, att, dfn, rho=RHO):
        self.mu, self.gamma = mu, gamma
        self.att, self.dfn = att, dfn        # dicts team -> efecto
        self.rho = rho

    def lambdas_by_name(self, home, away, home_field=0.0):
        ah, dh = self.att.get(home, 0.0), self.dfn.get(home, 0.0)
        aa, da = self.att.get(away, 0.0), self.dfn.get(away, 0.0)
        lh = np.exp(self.mu + ah + da + self.gamma * home_field)
        la = np.exp(self.mu + aa + dh)
        lo, hi = LAMBDA_CLIP
        return float(np.clip(lh, lo, hi)), float(np.clip(la, lo, hi))

    def matrix_by_name(self, home, away, home_field=0.0, maxg=10):
        return dixon_coles_matrix(*self.lambdas_by_name(home, away, home_field), self.rho, maxg)

    # Protocolo común para el ensamble (este modelo usa NOMBRES, ignora los Elos)
    def matrix_for(self, home, away, elo_home, elo_away, home_field=0.0, maxg=10):
        return self.matrix_by_name(home, away, home_field, maxg)

    def lambdas_for(self, home, away, elo_home, elo_away, home_field=0.0):
        return self.lambdas_by_name(home, away, home_field)


def fit_hier_model(df_elo, today, min_year=2014, alpha=2.0):
    """Ajusta el modelo jerárquico con datos recientes (ventana corta = planteles actuales)."""
    d = df_elo[df_elo["date"].dt.year >= min_year].copy()
    teams = sorted(set(d["home_team"]) | set(d["away_team"]))
    tidx = {t: i for i, t in enumerate(teams)}
    nt = len(teams)
    age = (pd.Timestamp(today) - d["date"]).dt.days.clip(lower=0)
    w = (0.5 ** (age / HALF_LIFE_DAYS)).to_numpy() * d["tier"].map(W_BY_TIER).fillna(0.7).to_numpy()

    # Diseño disperso: [ATT(nt) | DEF(nt) | HOME], dos filas por partido
    m = len(d)
    rows, cols, vals = [], [], []

    def add(r, team_att, team_def, home):
        rows.extend([r, r]); cols.extend([tidx[team_att], nt + tidx[team_def]]); vals.extend([1.0, 1.0])
        if home:
            rows.append(r); cols.append(2 * nt); vals.append(1.0)

    h = d["home_team"].to_numpy(); a = d["away_team"].to_numpy()
    neutral = d["neutral"].to_numpy()
    for i in range(m):                      # fila local
        add(i, h[i], a[i], not neutral[i])
    for i in range(m):                      # fila visitante
        add(m + i, a[i], h[i], False)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * m, 2 * nt + 1))
    y = np.concatenate([d["home_score"].to_numpy(), d["away_score"].to_numpy()])
    W = np.concatenate([w, w])

    reg = PoissonRegressor(alpha=alpha, fit_intercept=True, max_iter=500)
    reg.fit(X, y, sample_weight=W)

    coef = reg.coef_
    att = {t: float(coef[tidx[t]]) for t in teams}
    dfn = {t: float(coef[nt + tidx[t]]) for t in teams}
    return HierModel(reg.intercept_, float(coef[2 * nt]), att, dfn)
