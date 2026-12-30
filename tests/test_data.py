"""Tests de la capa de datos — fusión de resultados en vivo (aprendizaje sin lag).

`merge_live_results` inyecta resultados YA jugados (de ESPN) que el dataset martj42 aún no
trae, para que el modelo (Elo + goles) aprenda de las ELIMINATORIAS al instante.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wc2026.data import merge_live_results  # noqa: E402


def _base():
    return pd.DataFrame([
        {"date": pd.Timestamp("2026-06-27"), "home_team": "Algeria", "away_team": "Austria",
         "home_score": 3, "away_score": 3, "tournament": "FIFA World Cup", "neutral": True, "tier": "world_cup"},
        {"date": pd.Timestamp("2026-06-20"), "home_team": "Canada", "away_team": "Qatar",
         "home_score": 2, "away_score": 0, "tournament": "FIFA World Cup", "neutral": False, "tier": "world_cup"},
        {"date": pd.Timestamp("2026-06-15"), "home_team": "South Africa", "away_team": "Mexico",
         "home_score": 1, "away_score": 2, "tournament": "FIFA World Cup", "neutral": False, "tier": "world_cup"},
    ])


def _live(rows):
    return pd.DataFrame(rows)


def test_merge_anade_resultado_nuevo():
    """Un cruce KO ya jugado que el dataset no trae se AÑADE (y queda con tier world_cup)."""
    base = _base()
    out = merge_live_results(base, _live([
        {"date": pd.Timestamp("2026-06-28"), "home_team": "South Africa", "away_team": "Canada",
         "home_score": 1, "away_score": 3, "tournament": "FIFA World Cup", "neutral": True}]))
    add = out[(out["home_team"] == "South Africa") & (out["away_team"] == "Canada")]
    assert len(out) == len(base) + 1 and len(add) == 1
    assert add.iloc[0]["tier"] == "world_cup"          # importancia máxima -> el modelo lo pondera fuerte


def test_merge_no_duplica_lo_que_ya_esta():
    """Si el partido ya está en el dataset (en CUALQUIER orientación), no se duplica."""
    base = _base()
    # mismo Argelia-Austria, orientación invertida -> no debe añadirse
    out = merge_live_results(base, _live([
        {"date": pd.Timestamp("2026-06-27"), "home_team": "Austria", "away_team": "Algeria",
         "home_score": 3, "away_score": 3, "tournament": "FIFA World Cup", "neutral": True}]))
    assert len(out) == len(base)


def test_merge_guarda_anti_fantasma():
    """Un resultado con un equipo que el modelo NO conoce se ignora (no crea un equipo a 1500)."""
    base = _base()
    out = merge_live_results(base, _live([
        {"date": pd.Timestamp("2026-06-28"), "home_team": "Wakanda", "away_team": "Canada",
         "home_score": 5, "away_score": 0, "tournament": "FIFA World Cup", "neutral": True}]))
    assert len(out) == len(base) and "Wakanda" not in set(out["home_team"])


def test_merge_ignora_sin_marcador():
    """Partidos sin marcador (programados) no entran al entrenamiento."""
    base = _base()
    out = merge_live_results(base, _live([
        {"date": pd.Timestamp("2026-06-29"), "home_team": "Canada", "away_team": "South Africa",
         "home_score": None, "away_score": None, "tournament": "FIFA World Cup", "neutral": True}]))
    assert len(out) == len(base)


def test_merge_intra_lote_no_duplica():
    """Dos veces el mismo partido en el MISMO lote en vivo -> se añade una sola vez."""
    base = _base()
    dup = {"date": pd.Timestamp("2026-06-28"), "home_team": "South Africa", "away_team": "Canada",
           "home_score": 1, "away_score": 3, "tournament": "FIFA World Cup", "neutral": True}
    out = merge_live_results(base, _live([dup, dict(dup)]))
    assert len(out) == len(base) + 1


def test_merge_sin_live_no_cambia_nada():
    base = _base()
    assert len(merge_live_results(base, None)) == len(base)
    assert len(merge_live_results(base, pd.DataFrame())) == len(base)


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} tests OK")
    return passed == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run() else 1)
