"""Prueba del ajuste automático por alineación (wc2026.lineups).

Verifica: detección de ausencias (por nombre/id, sin falsos por subcadena), magnitudes por
rol, regla de apilado, topes, factor de régimen f (anti doble-conteo) y los abortos de XI basura.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wc2026 import lineups as L


def xi(*names):
    """Construye un XI de 11 con los nombres dados + relleno (incluye 1 portero para que el
    chequeo de plausibilidad lo acepte)."""
    players = [{"id": "", "name": n, "pos": "F"} for n in names]
    players.append({"id": "", "name": "Keeper", "pos": "G"})
    players += [{"id": "", "name": f"Filler {i}", "pos": "M"} for i in range(11 - len(players))]
    return players[:11]


def approx(a, b, tol=0.011):      # los multiplicadores se redondean a 2-3 decimales
    return abs(a - b) < tol


def main():
    # --- find_absences: presente por nombre (con acentos) vs ausente ---
    key = [{"name": "Kylian Mbappe", "role": "attacker", "weight": 1.0}]
    assert L.find_absences(xi("Kylian Mbappé", "Other"), key) == [], "debe reconocerlo (sin acentos)"
    assert len(L.find_absences(xi("Someone", "Other"), key)) == 1, "ausente -> 1"
    # no por subcadena (evita colisiones 'Silva')
    key_silva = [{"name": "Bernardo Silva", "role": "creator", "weight": 0.6}]
    assert len(L.find_absences(xi("Thiago Silva", "X"), key_silva)) == 1, "Thiago Silva NO es Bernardo Silva"
    # match por id
    key_id = [{"name": "X", "id": "42", "role": "attacker", "weight": 1.0}]
    assert L.find_absences([{"id": "42", "name": "Distinto"}] + xi()[:10], key_id) == []
    print("OK 1: find_absences (nombre sin acentos, id, sin subcadena)")

    def A(role, w, f=1.0):                 # ayuda: una ausencia con su f efectivo
        return {"role": role, "weight": w, "f": f}

    # --- _team_adjustment: delantero crítico fuera, f=1 -> ataque -12% ---
    a = L._team_adjustment([A("attacker", 1.0)])
    assert approx(a["attack"], 0.88), a
    assert approx(a["concede"], 1.0), a
    # defensa crítico fuera -> concede +7%
    d = L._team_adjustment([A("defender", 1.0)])
    assert approx(d["concede"], 1.07), d
    # portero NO tier-1 -> ignorado (ruido)
    g = L._team_adjustment([A("keeper", 0.6)])
    assert g == {"attack": 1.0, "concede": 1.0}, g
    print("OK 2: magnitudes por rol + portero suplente ignorado")

    # --- factor f escala (mercado fresco) ---
    af = L._team_adjustment([A("attacker", 1.0, f=0.30)])
    assert approx(af["attack"], 1 - 0.12 * 0.30), af   # 0.964
    print("OK 3: f escala el ajuste (anti doble-conteo)")

    # --- regla de apilado: 2 ausencias, la 2ª NO tier-1 -> solo cuenta la 1ª ---
    s = L._team_adjustment([A("attacker", 1.0), A("creator", 0.6)])
    assert approx(s["attack"], 0.88), f"la 2a (0.6) no debe contar: {s}"
    # 2 ausencias tier-1 -> ambas
    s2 = L._team_adjustment([A("attacker", 1.0), A("creator", 1.0)])
    assert approx(s2["attack"], 0.88 * 0.92), s2
    print("OK 4: apilado (2ª solo si tier-1)")

    # --- topes duros: muchas ausencias no pasan del piso 0.80 ---
    cap = L._team_adjustment([A("attacker", 1.0)] * 3)
    assert cap["attack"] >= 0.80, cap
    print("OK 5: tope de ataque 0.80")

    # --- _regime_f: sin mercado=1.0, fresco=0.30, viejo=1.0, fail-safe ---
    assert L._regime_f(False, None, None)[0] == 1.0
    assert L._regime_f(True, 1000.0, 1000.0 + 1800)[0] == 0.30   # cuota bajada 30min antes del KO (post-XI)
    assert L._regime_f(True, 1000.0, 1000.0 + 7200)[0] == 1.0    # cuota 2h antes (no vio el XI)
    assert L._regime_f(True, None, 1000.0)[0] == 0.30            # sin timestamp -> fail-safe conservador
    print("OK 6: regimen f (sin mercado / fresco / viejo / fail-safe)")

    # --- auto_adjustments end-to-end + abortos ---
    km = {"France": [{"name": "Kylian Mbappe", "role": "attacker", "weight": 1.0}]}
    m = {"key": "2026-06-25|France|Norway", "home": "France", "away": "Norway",
         "xi_home": xi("Someone"), "xi_away": xi("Haaland"),     # Francia SIN Mbappé
         "has_market": False, "fetched_at": None, "kickoff_epoch": 1.0}
    adj, audit = L.auto_adjustments([m], km)
    # Mbappé NUNCA fue visto de titular -> entrada NO validada -> f se capa a F_FRESH (0.30) aunque sea sin-mercado
    assert approx(adj["France"]["attack"], 1 - 0.12 * 0.30), adj   # 0.964, NO 0.88
    assert audit[m["key"]]["home_out"][0]["validated"] is False
    assert "Norway" not in adj
    assert audit[m["key"]]["regime"] == "sin mercado"
    # aborto: XI incompleta (<11)
    m_bad = dict(m, xi_home=[{"name": "X"}])
    adj2, _ = L.auto_adjustments([m_bad], km)
    assert adj2 == {}, "XI <11 -> no tocar"
    print("OK 7: auto_adjustments end-to-end (entrada no validada capada) + aborto por XI incompleta")

    # --- COMPUERTA DE CONFIANZA: visto de titular >=2 veces -> validado -> efecto pleno cuando se ausenta ---
    kmv = {"France": [{"name": "Kylian Mbappe", "role": "attacker", "weight": 1.0}]}
    stv = {}
    for i in range(L.VALIDATE_STARTS):     # 2 partidos con Mbappé DE TITULAR
        mv = {"key": f"seen{i}", "home": "France", "away": "Norway",
              "xi_home": xi("Kylian Mbappe"), "xi_away": xi("Y"),
              "has_market": False, "fetched_at": None, "kickoff_epoch": 1.0}
        L.auto_adjustments([mv], kmv, stv)
    # ahora se ausenta en un partido SIN mercado -> validado -> efecto pleno 0.88
    mabs = {"key": "abs", "home": "France", "away": "Norway",
            "xi_home": xi("Someone"), "xi_away": xi("Y"),
            "has_market": False, "fetched_at": None, "kickoff_epoch": 1.0}
    adjv, audv = L.auto_adjustments([mabs], kmv, stv)
    assert approx(adjv["France"]["attack"], 0.88), f"validado -> efecto pleno: {adjv}"
    assert audv["abs"]["home_out"][0]["validated"] is True
    print("OK 7b: compuerta de confianza (validado tras 2 titularidades -> efecto pleno)")

    # --- racha: una entrada rancia (ausente muchos partidos seguidos) se auto-deshabilita ---
    km1 = {"France": [{"name": "Kylian Mbappe", "role": "attacker", "weight": 1.0}]}
    streaks = {}
    for i in range(L.STREAK_DISABLE):       # ausente STREAK_DISABLE partidos -> aún cuenta
        mm = {"key": f"m{i}", "home": "France", "away": "Norway",
              "xi_home": xi("X"), "xi_away": xi("Y"), "has_market": False,
              "fetched_at": None, "kickoff_epoch": 1.0}
        adjN, _ = L.auto_adjustments([mm], km1, streaks)
    assert "France" in adjN, "dentro del umbral, sigue penalizando"
    mm2 = {"key": "mLast", "home": "France", "away": "Norway",
           "xi_home": xi("X"), "xi_away": xi("Y"), "has_market": False,
           "fetched_at": None, "kickoff_epoch": 1.0}
    adjOff, _ = L.auto_adjustments([mm2], km1, streaks)
    assert "France" not in adjOff, "pasado el umbral = entrada rancia -> no penalizar"
    print("OK 8: racha de ausencias auto-deshabilita una entrada rancia")

    # --- XI sin portero = basura -> no se toca ---
    no_gk = [{"id": "", "name": n, "pos": "F"} for n in ["A", "B", "C", "D", "E", "F2", "G2", "H", "I", "J", "K"]]
    m_gk = {"key": "k", "home": "France", "away": "Norway", "xi_home": no_gk, "xi_away": xi("Y"),
            "has_market": False, "fetched_at": None, "kickoff_epoch": 1.0}
    adjG, _ = L.auto_adjustments([m_gk], km1, {})
    assert adjG == {}, "XI sin portero -> XI basura, no penalizar"
    print("OK 9: XI sin portero se rechaza")

    # --- garbage: TODAS las estrellas (>=2) fuera a la vez -> no se toca ---
    km3 = {"Spain": [{"name": "A1", "role": "attacker", "weight": 1.0},
                     {"name": "A2", "role": "creator", "weight": 1.0}]}
    m_all = {"key": "x", "home": "Spain", "away": "Norway", "xi_home": xi("nadie"), "xi_away": xi("Y"),
             "has_market": False, "fetched_at": None, "kickoff_epoch": 1.0}
    adjA, _ = L.auto_adjustments([m_all], km3, {})
    assert "Spain" not in adjA, "todas las estrellas fuera = XI dudosa -> no penalizar"
    print("OK 10: garbage XI (todas las estrellas fuera) se rechaza")

    # --- entrada malformada en el whitelist NO crashea ---
    bad = {"France": "esto deberia ser una lista", "Brazil": [{"name": "Vinicius Junior", "role": "attacker", "weight": 1.0}]}
    mb = {"key": "b", "home": "France", "away": "Brazil", "xi_home": xi("A"), "xi_away": xi("nadie"),
          "has_market": False, "fetched_at": None, "kickoff_epoch": 1.0}
    adjB, _ = L.auto_adjustments([mb], bad, {})    # no debe lanzar; Francia (string) se ignora, Brasil penaliza
    assert "France" not in adjB and "Brazil" in adjB
    print("OK 11: entrada malformada del whitelist no crashea")

    print("\nTODAS LAS PRUEBAS DE ALINEACIÓN PASARON")


if __name__ == "__main__":
    main()
