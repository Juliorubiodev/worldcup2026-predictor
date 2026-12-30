"""Carga y cacheo del dataset maestro de partidos internacionales.

Fuente: martj42/international_results (todos los internacionales desde 1872:
eliminatorias de las 6 confederaciones, Copa América, Eurocopa, AFCON, Gold Cup,
Copa Asiática, Nations League y amistosos). Un solo CSV cubre toda la amplitud
de datos que necesitamos; la señal se extrae por ponderación (recencia +
importancia), no por fuerza bruta de volumen.
"""
from __future__ import annotations
import os
import time
import pandas as pd
import requests

_PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_PKG)
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
CACHE = os.path.join(DATA_DIR, "results.csv")


def classify_tier(tournament: str) -> str:
    """Clasifica el partido por importancia (impacta K del Elo y el peso del modelo)."""
    t = str(tournament).lower()
    if "friendly" in t:
        return "friendly"
    if "world cup" in t and "qual" in t:
        return "qualifier"
    if "world cup" in t:
        return "world_cup"
    if "qual" in t:
        return "qualifier"
    continental = ["euro", "copa am", "gold cup", "asian cup", "cup of nations",
                   "nations league", "confederations", "concacaf championship"]
    if any(c in t for c in continental):
        return "continental"
    return "other"


def merge_live_results(df: pd.DataFrame, live_df) -> pd.DataFrame:
    """Inyecta resultados YA jugados (de ESPN, al día) que el dataset martj42 aún no trae, para que el
    Elo y el modelo de goles APRENDAN de ellos al instante — sin esperar el ~1 día de lag del dataset.

    Pensado sobre todo para ELIMINATORIAS, donde una ronda termina y la siguiente es al día siguiente
    (martj42 no alcanza). Clave por (fecha, par de equipos) en CUALQUIER orientación: si el partido ya
    está (en el dataset o ya añadido), NO se duplica. Guarda anti-fantasma: solo añade un partido si
    AMBOS equipos YA son conocidos por el modelo (evita crear un equipo nuevo a 1500 por un nombre sin
    reconciliar). `live_df`: DataFrame con date/home_team/away_team/home_score/away_score(/neutral)."""
    if live_df is None or len(live_df) == 0:
        return df
    known = set(df["home_team"]) | set(df["away_team"])
    seen = set()
    for d, h, a in zip(df["date"], df["home_team"], df["away_team"]):
        seen.add(((d.date() if hasattr(d, "date") else d), frozenset((h, a))))
    rows = []
    for r in live_df.itertuples(index=False):
        if pd.isna(r.home_score) or pd.isna(r.away_score):
            continue
        if r.home_team not in known or r.away_team not in known:   # nombre sin reconciliar -> NO crear fantasma
            continue
        key = ((r.date.date() if hasattr(r.date, "date") else r.date), frozenset((r.home_team, r.away_team)))
        if key in seen:                                            # ya está (dataset o intra-live), en cualquier orientación
            continue
        seen.add(key)
        rows.append({"date": pd.Timestamp(r.date), "home_team": r.home_team, "away_team": r.away_team,
                     "home_score": int(r.home_score), "away_score": int(r.away_score),
                     "tournament": getattr(r, "tournament", "FIFA World Cup"),
                     "city": getattr(r, "city", None), "country": getattr(r, "country", None),
                     "neutral": bool(getattr(r, "neutral", True))})
    if not rows:
        return df
    add = pd.DataFrame(rows)
    add["tier"] = add["tournament"].map(classify_tier)
    return pd.concat([df, add], ignore_index=True).sort_values("date").reset_index(drop=True)


def load_results(force: bool = False, max_age_hours: float | None = None) -> pd.DataFrame:
    """Descarga (con caché local) y limpia el dataset maestro.

    `max_age_hours`: si el caché es más viejo que esto, re-descarga (auto-refresco para
    incorporar resultados nuevos a medida que avanza el torneo). Si la descarga falla
    pero hay caché, sigue con el caché (degradación elegante).
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    need = force or not os.path.exists(CACHE)
    if not need and max_age_hours is not None and os.path.exists(CACHE):
        age_h = (time.time() - os.path.getmtime(CACHE)) / 3600.0
        need = age_h > max_age_hours
    if need:
        try:
            r = requests.get(RESULTS_URL, timeout=90, headers={"User-Agent": "wc2026/0.1"})
            r.raise_for_status()
            with open(CACHE, "wb") as f:
                f.write(r.content)
        except Exception as e:                       # noqa: BLE001
            if not os.path.exists(CACHE):
                raise
            print(f"[aviso] no se pudo refrescar el dataset ({type(e).__name__}); uso caché local.")
    df = pd.read_csv(CACHE, parse_dates=["date"])
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    if df["neutral"].dtype == object:
        df["neutral"] = (df["neutral"].astype(str).str.upper()
                         .map({"TRUE": True, "FALSE": False}).fillna(False))
    df["neutral"] = df["neutral"].astype(bool)
    df["tier"] = df["tournament"].map(classify_tier)
    df = df.sort_values("date").reset_index(drop=True)
    return df
