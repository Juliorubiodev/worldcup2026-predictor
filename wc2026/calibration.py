"""Calibración de probabilidades (Fase A).

El argmax E[puntos] solo es óptimo si las probabilidades están bien calibradas. Probamos
dos métodos sobre predicciones OUT-OF-SAMPLE y elegimos automáticamente el que mejore el
log-loss (o NINGUNO si el modelo ya está bien calibrado — resultado científico válido):
  - Temperature scaling: p_i ∝ p_i^(1/T)  (1 parámetro, robusto).
  - Isotónica one-vs-rest  (flexible, puede sobreajustar con pocos datos).
"""
from __future__ import annotations
import os
import pickle

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from .data import DATA_DIR
from .decision import outcome_probs

CAL_PATH = os.path.join(DATA_DIR, "calibrator.pkl")


class IdentityCalibrator:
    kind = "none"

    def apply(self, probs):
        return np.asarray(probs, float)


class TemperatureCalibrator:
    kind = "temperature"

    def __init__(self, T):
        self.T = float(T)

    def apply(self, probs):
        q = np.clip(np.asarray(probs, float), 1e-12, 1) ** (1.0 / self.T)
        return q / q.sum()


class IsotonicCalibrator:
    kind = "isotonic"

    def __init__(self, iso):
        self.iso = iso

    def apply(self, probs):
        out = np.array([self.iso[k].predict([probs[k]])[0] for k in range(3)])
        out = np.clip(out, 1e-6, None)
        return out / out.sum()


def save(cal, path=CAL_PATH):
    with open(path, "wb") as f:
        pickle.dump(cal, f)


def load(path=CAL_PATH):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# Compatibilidad: el pipeline llama Calibrator.load()
class Calibrator:
    load = staticmethod(load)


def collect_predictions(model, test):
    P = np.zeros((len(test), 3))
    Y = np.zeros(len(test), int)
    for i, r in enumerate(test.itertuples(index=False)):
        hf = 0.0 if r.neutral else 1.0
        M = model.score_matrix(*model.lambdas(r.elo_home_pre, r.elo_away_pre, hf))
        P[i] = outcome_probs(M)
        Y[i] = 0 if r.home_score > r.away_score else (1 if r.home_score == r.away_score else 2)
    return P, Y


def fit_temperature(P, Y):
    def nll(T):
        q = np.clip(P, 1e-12, 1) ** (1.0 / T)
        q = q / q.sum(axis=1, keepdims=True)
        return -np.mean(np.log(q[np.arange(len(Y)), Y]))
    r = minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded")
    return TemperatureCalibrator(r.x)


def fit_isotonic(P, Y):
    iso = []
    for k in range(3):
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        ir.fit(P[:, k], (Y == k).astype(float))
        iso.append(ir)
    return IsotonicCalibrator(iso)


def brier(P, Y):
    O = np.zeros_like(P)
    O[np.arange(len(Y)), Y] = 1
    return float(np.mean(np.sum((P - O) ** 2, axis=1)))


def logloss(P, Y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(Y)), Y], 1e-12, 1))))


def apply_to_array(cal, P):
    return np.vstack([cal.apply(P[i]) for i in range(len(P))])
