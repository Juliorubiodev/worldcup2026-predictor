"""Pronósticos REALES del usuario (lo que coloca en Polla Ya) + partidos que no cuentan.

Se guardan en data/mis_pronosticos.json. Independiente de las predicciones del modelo:
el modelo RECOMIENDA, pero estos son los marcadores que el usuario realmente jugó, y
con ellos se calculan SUS puntos.
"""
from __future__ import annotations
import json
import os
import threading

from .data import DATA_DIR

PATH = os.path.join(DATA_DIR, "mis_pronosticos.json")
MANUAL = os.path.join(DATA_DIR, "resultados_manuales.json")
_lock = threading.Lock()


def load_results_manual():
    """Resultados reales conocidos que el dataset (martj42) aún no registró. {key: [h, a]}."""
    if os.path.exists(MANUAL):
        try:
            with open(MANUAL, encoding="utf-8") as f:
                return json.load(f)
        except Exception:                              # noqa: BLE001
            pass
    return {}


def load():
    if os.path.exists(PATH):
        try:
            with open(PATH, encoding="utf-8") as f:
                d = json.load(f)
                d.setdefault("pred", {})
                d.setdefault("excl", [])
                return d
        except Exception:                              # noqa: BLE001
            pass
    return {"pred": {}, "excl": []}


def _save(d):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=0)


def set_pick(key, ph, pa):
    with _lock:
        d = load()
        d["pred"][key] = {"ph": int(ph), "pa": int(pa)}
        _save(d)


def set_picks(items):
    """Fija varios pronósticos de una sola escritura. `items` = {key: (ph, pa)}."""
    with _lock:
        d = load()
        for key, (ph, pa) in items.items():
            d["pred"][key] = {"ph": int(ph), "pa": int(pa)}
        _save(d)


RIVALS = os.path.join(DATA_DIR, "rivals.json")


def load_rivals():
    """Lista de rivales de la polla: [{name, points}]. (La posición del usuario sale de sus puntos.)"""
    if os.path.exists(RIVALS):
        try:
            with open(RIVALS, encoding="utf-8") as f:
                r = json.load(f)
                return r if isinstance(r, list) else []
        except Exception:                              # noqa: BLE001
            pass
    return []


def save_rivals(rivals):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(RIVALS, "w", encoding="utf-8") as f:
        json.dump(rivals, f, ensure_ascii=False)


def clear_pick(key):
    with _lock:
        d = load()
        d["pred"].pop(key, None)
        _save(d)


def toggle_excl(key):
    with _lock:
        d = load()
        if key in d["excl"]:
            d["excl"].remove(key)
        else:
            d["excl"].append(key)
        _save(d)
