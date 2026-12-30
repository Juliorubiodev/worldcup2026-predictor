"""Lógica de generación de pronósticos (compartida por el CLI).

Reúne fixture + cuotas + alineaciones y produce filas de pronóstico. La usa `wc.py`.
"""
from __future__ import annotations

import time

import pandas as pd

from .data import CACHE
from . import odds as odds_mod
from . import lineups as lineup_mod
from .monte_carlo import derive_groups
from .decision import g

GROUP_STAGE_END = "2026-06-27"      # último día de fase de grupos; después = eliminatorias
LAST_CREDITS = None                 # créditos restantes de The Odds API (último fetch)


def load_wc_fixtures(year=2026):
    """Partidos del Mundial `year` (jugados y por jugar).

    OJO: martj42 añade fixtures PLACEHOLDER sin equipos cuando el cruce aún no se define
    (p.ej. 3er puesto y final apenas arrancan las eliminatorias) -> home/away_team = NaN.
    Se filtran: una fila sin equipos tumbaba TODO el compute con
    "AttributeError: 'float' object has no attribute 'lower'" (4 jul 2026)."""
    df = pd.read_csv(CACHE, parse_dates=["date"])
    df = df[(df["tournament"] == "FIFA World Cup") &
            (df["date"].dt.year == year)]
    return df[df["home_team"].notna() & df["away_team"].notna()].copy()


def build_odds_lookup(pipe, verbose=True, include_totals=False, regions="eu,uk", bookmakers=None):
    """Consenso de mercado indexado por par de equipos canónico (o {} si no hay key).

    `include_totals=True` añade Over/Under + spreads para anclar los goles totales esperados
    (clava el marcador exacto, sobre todo en goleadas). `regions` controla las casas: "eu"
    o "eu,uk" (consenso más amplio). Costo = mercados × regiones (3 mercados con totales).
    `bookmakers` (coma-separado) manda sobre `regions`: hasta 10 casas = costo de 1 región.
    """
    key = odds_mod.get_api_key()
    if not key:
        if verbose:
            print("Sin API key de cuotas -> solo-modelo. "
                  "(key en ODDS_API_KEY o data/odds_api_key.txt para mezclar mercado.)")
        return {}
    try:
        events, sport, remaining = odds_mod.fetch_consensus(
            key, regions=regions, include_totals=include_totals, bookmakers=bookmakers)
    except Exception as e:                            # noqa: BLE001
        if verbose:
            print(f"[!] No se pudieron bajar cuotas ({type(e).__name__}); sigo solo-modelo.")
        return {}
    global LAST_CREDITS
    if remaining is not None:
        LAST_CREDITS = remaining
    fetched_at = time.time()                          # cuándo bajamos esta línea (para el gate de frescura)
    lookup = {}
    for ev in events:
        cH, cA = pipe.resolve(ev["home"]), pipe.resolve(ev["away"])
        if cH and cA:
            lookup[frozenset((cH, cA))] = {"home": cH, "probs": ev["market_probs"],
                                           "kickoff": ev.get("commence_time"),
                                           "total_mu": ev.get("total_mu"),
                                           "margin_mu": ev.get("margin_mu"),
                                           "n_books": ev.get("n_books"),
                                           "fetched_at": fetched_at}
    if verbose:
        print(f"Cuotas: {len(events)} eventos, {len(lookup)} emparejados. "
              f"Créditos restantes: {remaining}")
    return lookup


def market_for(pipe, lookup, home, away):
    """(pL, pE, pV) del mercado orientado al partido, o None."""
    cH, cA = pipe.resolve(home), pipe.resolve(away)
    entry = lookup.get(frozenset((cH, cA))) if cH and cA else None
    if not entry:
        return None
    pH, pD, pA = entry["probs"]
    return (pH, pD, pA) if entry["home"] == cH else (pA, pD, pH)


def current_standings(fixtures):
    """Tabla de posiciones actual por grupo, a partir de los partidos ya jugados."""
    groups = derive_groups(fixtures)
    played = fixtures[fixtures["home_score"].notna()]
    out = {}
    for g, teams in groups.items():
        rec = {t: {"equipo": t, "pj": 0, "pts": 0, "gf": 0, "gc": 0, "dg": 0} for t in teams}
        for r in played.itertuples(index=False):
            if r.home_team in rec and r.away_team in rec:
                hg, ag = int(r.home_score), int(r.away_score)
                for t, gfor, gag in [(r.home_team, hg, ag), (r.away_team, ag, hg)]:
                    rec[t]["pj"] += 1
                    rec[t]["gf"] += gfor
                    rec[t]["gc"] += gag
                    rec[t]["dg"] += gfor - gag
                    rec[t]["pts"] += 3 if gfor > gag else (1 if gfor == gag else 0)
        out[g] = sorted(rec.values(), key=lambda x: (x["pts"], x["dg"], x["gf"]), reverse=True)
    return out


def predict_fixtures(pipe, fixtures, lookup=None, adjustments=None, team_group=None,
                     started_keys=None, aggressive=False):
    """Devuelve una lista de filas de pronóstico para un DataFrame de partidos.

    `started_keys` (opcional): conjunto de keys `fecha|local|visitante` de partidos ya
    arrancados, calculado por el servidor con todas sus señales (incl. ESPN). Si se pasa,
    es la fuente de verdad de "ya arrancó"; si no, se deriva aquí de resultado/kickoff
    (suficiente para el CLI, que no tiene ESPN).
    `aggressive=True` (perfil SWING para el resto del torneo): TODOS los partidos por venir van
    a la moda (marcador exacto) en vez de 1-2 swings/día — máxima varianza dirigida por el modelo."""
    lookup = lookup or {}
    adjustments = adjustments or {}
    tg = team_group or {}
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for r in fixtures.itertuples(index=False):
        hf = 0.0 if r.neutral else 1.0
        mp = market_for(pipe, lookup, r.home_team, r.away_team)
        hc, ac = pipe.resolve(r.home_team), pipe.resolve(r.away_team)
        ko_entry = lookup.get(frozenset((hc, ac))) if (hc and ac) else None
        kickoff = ko_entry.get("kickoff") if ko_entry else None
        total_mu = ko_entry.get("total_mu") if ko_entry else None
        margin_mu = ko_entry.get("margin_mu") if ko_entry else None
        if margin_mu is not None and ko_entry.get("home") != hc:    # orientar el margen al local del fixture
            margin_mu = -margin_mu
        # No anclar totales/hándicap a un partido ya arrancado: el mercado que llega tarde
        # (o ya liquidado) movería el marcador de algo que no se debe re-predecir. La capa
        # de congelado (wc2026.freeze) fija la predicción de cierre; esto la mantiene estable.
        if started_keys is not None:
            started = f"{r.date.date()}|{r.home_team}|{r.away_team}" in started_keys
        else:
            started = not pd.isna(r.home_score)
            if not started and kickoff:
                try:
                    started = pd.Timestamp(kickoff) <= now
                except (ValueError, TypeError):
                    pass
        if started:
            total_mu = margin_mu = None
        mult = lineup_mod.multipliers(hc, ac, adjustments)
        used_lineup = mult != (1.0, 1.0)
        fecha = str(r.date.date())
        fase = "eliminatorias" if fecha > GROUP_STAGE_END else "grupos"
        p = pipe.predict(r.home_team, r.away_team, home_field=hf, market_probs=mp,
                         lambda_mult=(mult if used_lineup else None), total_mu=total_mu,
                         margin_mu=margin_mu, allow_draw=(fase != "eliminatorias"),
                         knockout=(fase == "eliminatorias"))
        grupo = tg.get(hc) or tg.get(r.home_team) or ""
        if "error" in p:
            rows.append({"fecha": fecha, "fase": fase, "grupo": grupo, "kickoff": kickoff,
                         "local": r.home_team, "visitante": r.away_team, "error": p["error"]})
            continue
        ph, pa = p["pred"]
        finished = not pd.isna(r.home_score)
        row = {
            "fecha": fecha, "fase": fase, "grupo": grupo, "kickoff": kickoff,
            "local": r.home_team, "visitante": r.away_team,
            "pred_local": ph, "pred_visitante": pa,
            "p_local": p["p_home"], "p_empate": p["p_draw"], "p_visita": p["p_away"],
            "EP": p["EP"], "alt": p.get("alt"), "mercado": p["blended_market"], "alineacion": used_lineup,
            "n_books": (ko_entry.get("n_books") if ko_entry else None),
            "p_model": p["p_model"], "p_market": p["p_market"],
            "lambda_local": p["lambda_home"], "lambda_visita": p["lambda_away"],
            "elo_local": p["elo_home"], "elo_visita": p["elo_away"],
            "top5": [{"m": f"{i}-{j}", "p": round(pr, 3)} for (i, j), pr in p["top5"]],
            # política robusta + swing (perfil híbrido)
            "is_draw": p.get("is_draw", False), "swing": bool(p.get("swing")), "p_zero": p.get("p_zero"),
            "robust": f"{p['robust'][0]}-{p['robust'][1]}" if "robust" in p else None,
            "mode": f"{p['mode'][0]}-{p['mode'][1]}" if "mode" in p else None,
            "mode_prob": p.get("mode_prob"), "argmax_ep": p.get("argmax_ep"),
            "_upcoming": not finished and not started,
            "_mode_pair": tuple(p["mode"]) if "mode" in p else (ph, pa),
            "_robust_pair": tuple(p["robust"]) if "robust" in p else (ph, pa),
            "_mode_ep": p.get("mode_ep"),
        }
        if finished:                               # partido ya jugado -> resultado real + puntos
            rl, rv = int(r.home_score), int(r.away_score)
            row["real_local"], row["real_visita"] = rl, rv
            row["puntos"] = g(rl, rv, ph, pa)
        rows.append(row)

    # --- perfil "MODO GANAR": swings DIRIGIDOS A DIFERENCIARSE del consenso, escalados por fase ---
    # Para ganar desde atrás lo que mueve el ranking es divergir del líder, no el marcador más
    # predecible (= el que también juega la manada). Se prioriza el partido donde la MODA del modelo
    # diverge del pick obvio (favorito gana / 1-1), ponderado por convicción (mode_prob). El nº de
    # swings por día CRECE conforme quedan menos partidos (gradual: EP ahora, varianza al final).
    SWING_MIN_PROB = 0.12
    upcoming = [r for r in rows if r.get("_upcoming") and "error" not in r
                and r.get("fase") != "eliminatorias"]   # KO ya trae su pick (knockout_prediction)
    remaining = len(upcoming)
    n_swings = 1 if remaining > 40 else (2 if remaining > 15 else 3)

    def _swing_score(r):
        fav = 1 if r["p_local"] > r["p_visita"] else -1       # favorito por probabilidad combinada
        m = r["_mode_pair"]; ms = (m[0] > m[1]) - (m[0] < m[1])
        if ms != 0 and ms != fav:   div = 1.0                 # el modelo llama un UPSET -> máxima divergencia
        elif m[0] != m[1]:          div = 0.5                 # decisivo no-obvio
        else:                       div = 0.2                 # empate/consenso (poca divergencia)
        return (r.get("mode_prob") or 0) * div

    by_day = {}
    for r in upcoming:
        if not r.get("is_draw") and (r.get("mode_prob") or 0) >= SWING_MIN_PROB:
            by_day.setdefault(r["fecha"], []).append(r)
    for day_rows in by_day.values():
        cap = len(day_rows) if aggressive else n_swings    # aggressive: TODOS a la moda (perfil swing)
        for sw in sorted(day_rows, key=_swing_score, reverse=True)[:cap]:
            sw["swing"] = True
            sw["pred_local"], sw["pred_visitante"] = sw["_mode_pair"]
            if sw.get("_mode_ep") is not None:
                sw["EP"] = sw["_mode_ep"]
    for row in rows:                               # limpiar helpers internos
        for k in ("_upcoming", "_mode_pair", "_robust_pair", "_mode_ep"):
            row.pop(k, None)
    return rows
