"""Modelo de goles Dixon-Coles con medias ancladas a Elo.

Con selecciones (3-10 partidos por equipo) estimar ataque/defensa individuales es
ruido. En su lugar parametrizamos las medias de goles por la DIFERENCIA de Elo, con
pocos coeficientes globales informados por todo el historial:

    λ_local    = exp(b0 + b_rd · (Elo_L - Elo_V)/100 + b_home · localía)
    λ_visitante= exp(b0 + b_rd · (Elo_V - Elo_L)/100)

Ajuste por regresión de Poisson ponderada (recencia × importancia). Sobre la matriz
producto se aplica la corrección Dixon-Coles τ en los marcadores bajos (los más
frecuentes y los que más emergen como respuesta óptima del argmax) y se renormaliza.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import poisson

W_BY_TIER = {"friendly": 0.4, "other": 0.7, "qualifier": 1.0,
             "continental": 1.2, "world_cup": 1.4}
HALF_LIFE_DAYS = 1095.0      # vida media ~3 años para el decaimiento temporal
RHO = -0.13                  # parámetro Dixon-Coles (aumenta empates de pocos goles)
LAMBDA_CLIP = (0.05, 6.0)


def dixon_coles_matrix(lh, la, rho=RHO, maxg=10):
    """Matriz P[h, a] = Poisson(lh) x Poisson(la) con corrección Dixon-Coles τ."""
    h = poisson.pmf(np.arange(maxg + 1), lh)
    a = poisson.pmf(np.arange(maxg + 1), la)
    M = np.outer(h, a)
    M[0, 0] *= 1.0 - lh * la * rho
    M[0, 1] *= 1.0 + lh * rho
    M[1, 0] *= 1.0 + la * rho
    M[1, 1] *= 1.0 - rho
    M = np.clip(M, 1e-15, None)
    return M / M.sum()


class GoalModel:
    def __init__(self, b0, b_rd, b_home, rho=RHO):
        self.b0, self.b_rd, self.b_home, self.rho = b0, b_rd, b_home, rho

    def lambdas(self, elo_home, elo_away, home_field=0.0):
        rd = (elo_home - elo_away) / 100.0
        lh = np.exp(self.b0 + self.b_rd * rd + self.b_home * home_field)
        la = np.exp(self.b0 + self.b_rd * (-rd))
        lo, hi = LAMBDA_CLIP
        return float(np.clip(lh, lo, hi)), float(np.clip(la, lo, hi))

    def score_matrix(self, lh, la, maxg=10):
        """Matriz P[h, a] con corrección Dixon-Coles τ y renormalización."""
        return dixon_coles_matrix(lh, la, self.rho, maxg)

    def matrix(self, elo_home, elo_away, home_field=0.0, maxg=10):
        """Interfaz unificada: matriz de marcadores a partir de Elos."""
        return self.score_matrix(*self.lambdas(elo_home, elo_away, home_field), maxg=maxg)

    # Protocolo común para el ensamble (acepta nombres + Elos; este modelo usa Elos)
    def matrix_for(self, home, away, elo_home, elo_away, home_field=0.0, maxg=10):
        return self.matrix(elo_home, elo_away, home_field, maxg)

    def lambdas_for(self, home, away, elo_home, elo_away, home_field=0.0):
        return self.lambdas(elo_home, elo_away, home_field)


def fit_goal_model(df_elo: pd.DataFrame, today, min_year: int = 2010):
    """Ajusta el modelo de goles Poisson ponderado sobre el historial reciente."""
    d = df_elo[df_elo["date"].dt.year >= min_year].copy()
    age = (pd.Timestamp(today) - d["date"]).dt.days.clip(lower=0)
    w_decay = 0.5 ** (age / HALF_LIFE_DAYS)
    w_imp = d["tier"].map(W_BY_TIER).fillna(0.7).to_numpy()
    w = w_decay.to_numpy() * w_imp

    rd = (d["elo_home_pre"] - d["elo_away_pre"]).to_numpy() / 100.0
    home_flag = np.where(d["neutral"].to_numpy(), 0.0, 1.0)

    # Formato largo: cada partido -> 2 filas (perspectiva de cada equipo atacante)
    y = np.concatenate([d["home_score"].to_numpy(), d["away_score"].to_numpy()])
    RD = np.concatenate([rd, -rd])
    HOME = np.concatenate([home_flag, np.zeros(len(d))])
    W = np.concatenate([w, w])
    X = np.column_stack([np.ones(len(y)), RD, HOME])

    res = sm.GLM(y, X, family=sm.families.Poisson(), freq_weights=W).fit()
    b0, b_rd, b_home = res.params
    return GoalModel(b0, b_rd, b_home), res
