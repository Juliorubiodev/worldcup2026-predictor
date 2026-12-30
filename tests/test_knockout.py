"""Tests del cuadro de eliminatorias (build_bracket).

Cubre el bug REAL: cuando una llave alimentadora ya se jugó, ESPN reemplaza
"Round of 32 N Winner" por el equipo real, y antes (a) la llave quedaba HUÉRFANA y se iba al
fondo del cuadro, y (b) el octavo con ambos lados resueltos se reclasificaba como 16avo. La ronda
ahora viene del slug oficial de ESPN; el orden se recupera por equipo.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wc2026.knockout import build_bracket  # noqa: E402


def _pred(home, away):
    return {"p_pasa_local": 0.6, "marcador": "1-0", "p_home": 0.5, "p_draw": 0.2, "p_away": 0.3}


def _events(r32_1_state="post", r32_1_score=(0, 1)):
    """Mini-cuadro de 8 equipos: 4 R32 -> 2 R16 -> Final. El R32 num1 (Aland-Bru) ya jugado y
    ESPN YA resolvió el R16 num1 home al ganador real (Bru). `round` viene del slug (como fetch_bracket)."""
    hs, as_ = (r32_1_score if r32_1_state == "post" else (None, None))
    return [
        {"home": "Aland", "away": "Bru", "date": "2026-06-28T18:00Z", "id": 1, "round": "R32",
         "state": r32_1_state, "home_score": hs, "away_score": as_},
        {"home": "Cru", "away": "Dor", "date": "2026-06-29T18:00Z", "id": 2, "round": "R32",
         "state": "pre", "home_score": None, "away_score": None},
        {"home": "Esa", "away": "Fes", "date": "2026-06-29T20:00Z", "id": 3, "round": "R32",
         "state": "pre", "home_score": None, "away_score": None},
        {"home": "Gor", "away": "Hol", "date": "2026-06-30T18:00Z", "id": 4, "round": "R32",
         "state": "pre", "home_score": None, "away_score": None},
        # R16 num1: ESPN resolvió el home al ganador real (Bru); el away sigue como referencia
        {"home": "Bru", "away": "Round of 32 3 Winner", "date": "2026-07-01T18:00Z", "id": 5,
         "round": "R16", "state": "pre", "home_score": None, "away_score": None},
        {"home": "Round of 32 2 Winner", "away": "Round of 32 4 Winner", "date": "2026-07-01T20:00Z",
         "id": 6, "round": "R16", "state": "pre", "home_score": None, "away_score": None},
        {"home": "Round of 16 1 Winner", "away": "Round of 16 2 Winner", "date": "2026-07-05T18:00Z",
         "id": 7, "round": "F", "state": "pre", "home_score": None, "away_score": None},
    ]


def test_jugado_no_queda_huerfano_al_fondo():
    """El 16avo ya jugado (Aland-Bru) debe quedar ARRIBA (alimenta el octavo num1), no al fondo."""
    br = build_bracket(_events(), _pred, {})
    r32 = next(r for r in br["rounds"] if r["key"] == "R32")["matches"]
    names = [(m["home"], m["away"]) for m in r32]
    assert names[0] == ("Aland", "Bru"), names          # primero, no último (antes del fix: último)
    assert len(r32) == 4


def test_octavo_con_lados_resueltos_sigue_siendo_octavo():
    """El octavo cuyo home YA es un equipo real no se reclasifica como 16avo (ronda por slug)."""
    br = build_bracket(_events(), _pred, {})
    keys = [r["key"] for r in br["rounds"]]
    r16 = next(r for r in br["rounds"] if r["key"] == "R16")["matches"]
    r32 = next(r for r in br["rounds"] if r["key"] == "R32")["matches"]
    assert len(r16) == 2 and len(r32) == 4              # 4 16avos + 2 octavos (no 5 y 1)
    assert "R16" in keys


def test_ganador_real_manda_sobre_el_predicho():
    """En un partido jugado, el ganador del cuadro es el REAL aunque el modelo predijera lo contrario."""
    # pred favorece SIEMPRE al local; el R32 num1 lo ganó el visitante (Bru) 0-1
    br = build_bracket(_events(r32_1_score=(0, 1)), lambda h, a: {"p_pasa_local": 0.95}, {})
    r32 = next(r for r in br["rounds"] if r["key"] == "R32")["matches"]
    jugado = next(m for m in r32 if m["home"] == "Aland")
    assert jugado["winner"] == "Bru"                    # real (visitante), no el local favorito del pred


def test_octavo_hereda_al_ganador_real():
    """El octavo num1 muestra al ganador real del 16avo jugado (Bru), propagado correctamente."""
    br = build_bracket(_events(), _pred, {})
    r16 = next(r for r in br["rounds"] if r["key"] == "R16")["matches"]
    o1 = r16[0]
    assert o1["home"] == "Bru"                          # ganador real de Aland-Bru


def test_numera_por_id_no_por_fecha():
    """Los 16avos se numeran por ID oficial de ESPN, NO por fecha: el #3 puede jugarse ANTES que el #2.
    Con orden por fecha, el octavo (que referencia 'R32 3') tomaba el equipo equivocado."""
    ev = [
        {"home": "A", "away": "B", "date": "2026-06-28T18:00Z", "id": 100, "round": "R32", "state": "pre", "home_score": None, "away_score": None},
        {"home": "C", "away": "D", "date": "2026-06-30T18:00Z", "id": 101, "round": "R32", "state": "pre", "home_score": None, "away_score": None},  # #2 pero fecha posterior
        {"home": "E", "away": "F", "date": "2026-06-29T18:00Z", "id": 102, "round": "R32", "state": "pre", "home_score": None, "away_score": None},  # #3 fecha anterior
        {"home": "G", "away": "H", "date": "2026-06-29T20:00Z", "id": 103, "round": "R32", "state": "pre", "home_score": None, "away_score": None},
        {"home": "Round of 32 1 Winner", "away": "Round of 32 3 Winner", "date": "2026-07-04", "id": 200, "round": "R16", "state": "pre", "home_score": None, "away_score": None},
        {"home": "Round of 32 2 Winner", "away": "Round of 32 4 Winner", "date": "2026-07-04", "id": 201, "round": "R16", "state": "pre", "home_score": None, "away_score": None},
        {"home": "Round of 16 1 Winner", "away": "Round of 16 2 Winner", "date": "2026-07-08", "id": 300, "round": "F", "state": "pre", "home_score": None, "away_score": None},
    ]
    br = build_bracket(ev, lambda h, a: {"p_pasa_local": 0.9}, {})   # el local siempre gana
    order = [m["home"] for m in next(r for r in br["rounds"] if r["key"] == "R32")["matches"]]
    o1 = next(r for r in br["rounds"] if r["key"] == "R16")["matches"][0]
    assert (o1["home"], o1["away"]) == ("A", "E"), (o1["home"], o1["away"])   # R32 1 vs R32 3 = A vs E (por id, no fecha)
    assert order == ["A", "E", "C", "G"], order                     # orden de bracket: pares adyacentes alimentan cada octavo


def test_ganador_por_penales_desde_ronda_siguiente():
    """Un 16avo empatado a 120' (penales): el ganador del cuadro = el que ESPN puso en el octavo,
    NO el predicho por el modelo (que no sabe el resultado de los penales)."""
    ev = [
        {"home": "A", "away": "B", "date": "2026-06-28", "id": 100, "round": "R32", "state": "post", "home_score": 1, "away_score": 1},
        {"home": "C", "away": "D", "date": "2026-06-29", "id": 101, "round": "R32", "state": "pre", "home_score": None, "away_score": None},
        {"home": "B", "away": "Round of 32 2 Winner", "date": "2026-07-04", "id": 200, "round": "R16", "state": "pre", "home_score": None, "away_score": None},
    ]
    br = build_bracket(ev, lambda h, a: {"p_pasa_local": 0.9}, {})   # pred favorece al local (A)
    r32 = next(r for r in br["rounds"] if r["key"] == "R32")["matches"]
    ab = next(m for m in r32 if m["home"] == "A")
    assert ab["winner"] == "B", ab["winner"]                        # B avanzó por penales -> corregido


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
