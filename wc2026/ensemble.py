"""Ensamble de modelos (Fase D).

Combina las matrices de marcadores de varios modelos (Dixon-Coles anclado a Elo,
ML gradient boosting, bayesiano jerárquico) por pool lineal. El promedio reduce
varianza; ningún modelo único domina. Se empieza equiponderado (difícil de batir con
pocos datos) y se puede pasar a pesos por backtest.
"""
from __future__ import annotations
import numpy as np


class EnsembleModel:
    def __init__(self, members, weights=None, names=None):
        self.members = members
        self.weights = weights if weights is not None else [1.0 / len(members)] * len(members)
        self.names = names or [type(m).__name__ for m in members]

    def matrix_for(self, home, away, elo_home, elo_away, home_field=0.0, maxg=10):
        M = None
        for w, m in zip(self.weights, self.members):
            Mi = m.matrix_for(home, away, elo_home, elo_away, home_field, maxg)
            M = w * Mi if M is None else M + w * Mi
        return M / M.sum()

    def lambdas_for(self, home, away, elo_home, elo_away, home_field=0.0):
        ls = [m.lambdas_for(home, away, elo_home, elo_away, home_field) for m in self.members]
        return (float(np.average([l[0] for l in ls], weights=self.weights)),
                float(np.average([l[1] for l in ls], weights=self.weights)))
