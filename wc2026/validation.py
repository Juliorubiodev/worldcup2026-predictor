"""Validación: backtest walk-forward, comparación de modelos y calibración.

Consolida la lógica de análisis (antes en backtest.py / backtest_models.py /
calibrate.py). La invoca el CLI `wc.py`.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .data import load_results
from .elo import compute_elo
from .model import fit_goal_model
from .ml_model import fit_ml_model
from .hier_model import fit_hier_model
from .ensemble import EnsembleModel
from .decision import g, best_prediction, top_scorelines, outcome_probs
from . import calibration as C

CUTOFF, END = "2022-01-01", "2026-01-01"


def _rps(pH, pD, pA, rh, ra):
    probs = np.array([pH, pD, pA])
    o = 0 if rh > ra else (1 if rh == ra else 2)
    obs = np.zeros(3); obs[o] = 1
    return float(np.sum((np.cumsum(probs) - np.cumsum(obs)) ** 2) / 2.0)


def walk_forward(cutoff=CUTOFF, end=END):
    """Backtest honesto: capa de decisión (argmax) vs. moda."""
    df = load_results()
    df_elo, _ = compute_elo(df)
    train = df_elo[df_elo["date"] < cutoff]
    print(f"Entrenando con {len(train):,} partidos anteriores a {cutoff}...")
    model, _ = fit_goal_model(train, pd.Timestamp(cutoff))
    test = df_elo[(df_elo["date"] >= cutoff) & (df_elo["date"] < end)].copy()

    def ev(t, label):
        argmax = moda = exact = ok = 0
        rs = 0.0
        n = len(t)
        for r in t.itertuples(index=False):
            hf = 0.0 if r.neutral else 1.0
            M = model.matrix_for(r.home_team, r.away_team, r.elo_home_pre, r.elo_away_pre, hf)
            (ph, pa), _ = best_prediction(M)
            (mh, ma), _ = top_scorelines(M, 1)[0]
            argmax += g(r.home_score, r.away_score, ph, pa)
            moda += g(r.home_score, r.away_score, mh, ma)
            exact += int(ph == r.home_score and pa == r.away_score)
            ok += int(np.sign(ph - pa) == np.sign(r.home_score - r.away_score))
            rs += _rps(*outcome_probs(M), r.home_score, r.away_score)
        print(f"\n{label} (n={n:,})")
        print(f"  ARGMAX E[pts]: {argmax/n:.3f}   MODA: {moda/n:.3f}   "
              f"(capa de decisión +{(argmax-moda)/n:.3f}, +{100*(argmax-moda)/moda:.1f}%)")
        print(f"  Marcador exacto: {100*exact/n:.1f}%   1X2: {100*ok/n:.1f}%   RPS: {rs/n:.4f}")

    ev(test, "TODOS")
    ev(test[test["tier"] != "friendly"], "COMPETITIVOS (~como el Mundial)")


def compare_models(cutoff=CUTOFF, end=END):
    """Compara Dixon-Coles vs ML vs Bayesiano vs Ensambles (backtest competitivo)."""
    df = load_results()
    df_elo, _ = compute_elo(df)
    train = df_elo[df_elo["date"] < cutoff]
    comp = df_elo[(df_elo["date"] >= cutoff) & (df_elo["date"] < end)]
    comp = comp[comp["tier"] != "friendly"]
    print(f"Entrenando 3 modelos con {len(train):,} partidos...")
    dc, _ = fit_goal_model(train, pd.Timestamp(cutoff))
    ml = fit_ml_model(train, pd.Timestamp(cutoff))
    hi = fit_hier_model(train, pd.Timestamp(cutoff))
    models = [(dc, "Dixon-Coles"), (ml, "ML"), (hi, "Bayesiano"),
              (EnsembleModel([dc, ml, hi]), "Ens DC+ML+Bay"),
              (EnsembleModel([dc, ml]), "Ens DC+ML")]
    print(f"\nBacktest competitivo (n={len(comp):,}):")
    print(f"{'modelo':<16}{'pts/part':>9}{'exacto':>9}{'1X2':>8}{'RPS':>9}")
    print("-" * 51)
    for m, name in models:
        pts = ex = ok = 0
        rs = 0.0
        n = len(comp)
        for r in comp.itertuples(index=False):
            hf = 0.0 if r.neutral else 1.0
            M = m.matrix_for(r.home_team, r.away_team, r.elo_home_pre, r.elo_away_pre, hf)
            (ph, pa), _ = best_prediction(M)
            pts += g(r.home_score, r.away_score, ph, pa)
            ex += int(ph == r.home_score and pa == r.away_score)
            ok += int(np.sign(ph - pa) == np.sign(r.home_score - r.away_score))
            rs += _rps(*outcome_probs(M), r.home_score, r.away_score)
        print(f"{name:<16}{pts/n:>9.3f}{100*ex/n:>8.1f}%{100*ok/n:>7.1f}%{rs/n:>9.4f}")


def run_calibration():
    """Ajusta/evalúa/selecciona la calibración y la guarda si mejora."""
    df = load_results()
    df_elo, _ = compute_elo(df)
    model, _ = fit_goal_model(df_elo[df_elo["date"] < "2022-01-01"], pd.Timestamp("2022-01-01"))
    fit = df_elo[(df_elo["date"] >= "2022-01-01") & (df_elo["date"] < "2024-01-01")]
    evl = df_elo[(df_elo["date"] >= "2024-01-01") & (df_elo["date"] < "2026-01-01")]
    Pf, Yf = C.collect_predictions(model, fit)
    Pe, Ye = C.collect_predictions(model, evl)
    cands = {"sin calibrar": C.IdentityCalibrator(),
             "temperature": C.fit_temperature(Pf, Yf),
             "isotonica": C.fit_isotonic(Pf, Yf)}
    print(f"{'método':<14}{'Brier':>9}{'LogLoss':>10}")
    print("-" * 33)
    scores = {}
    for name, cal in cands.items():
        Pc = C.apply_to_array(cal, Pe)
        scores[name] = C.logloss(Pc, Ye)
        extra = f"  (T={cal.T:.3f})" if name == "temperature" else ""
        print(f"{name:<14}{C.brier(Pc, Ye):>9.4f}{scores[name]:>10.4f}{extra}")
    best = min(scores, key=scores.get)
    print(f"\nMejor: {best}")
    import os
    if best == "sin calibrar":
        if os.path.exists(C.CAL_PATH):
            os.remove(C.CAL_PATH)
        print("Modelo ya bien calibrado -> sin calibración.")
    else:
        Pall = pd.concat([fit, evl])
        P, Y = C.collect_predictions(model, Pall)
        C.save(C.fit_temperature(P, Y) if best == "temperature" else C.fit_isotonic(P, Y))
        print(f"Calibrador '{best}' guardado.")
