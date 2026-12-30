"""Integración con la API oculta de ESPN (gratis, sin key) para el Mundial 2026.

Resuelve TRES cosas que la API de cuotas y el dataset no dan:
  1. Resultados FINALES al instante (más rápido que martj42) -> arregla el lag.
  2. Marcadores EN VIVO + reloj del partido.
  3. Alineaciones confirmadas (XI titular) ~60-75 min antes del pitazo.

Endpoint no documentado; puede cambiar. Degradación elegante: si falla, el sistema sigue
con el dataset. Liga: soccer/fifa.world.
"""
from __future__ import annotations
import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world"
_H = {"User-Agent": "Mozilla/5.0"}

# Nombres ESPN -> nombres del dataset (martj42). El resto se resuelve por pipeline.resolve.
ESPN_ALIASES = {
    "Czechia": "Czech Republic",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Türkiye": "Turkey",
    "Cabo Verde": "Cape Verde",
    "Côte d'Ivoire": "Ivory Coast",
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "Congo DR": "DR Congo",          # ESPN nombra "Congo DR"; el dataset usa "DR Congo"
}


def _score(c):
    s = c.get("score")
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def fetch_scoreboard(dates):
    """`dates`: lista de 'YYYYMMDD'. Devuelve eventos con marcador, estado y reloj."""
    out = []
    for d in dates:
        try:
            r = requests.get(f"{BASE}/scoreboard", params={"dates": d}, headers=_H, timeout=20)
            r.raise_for_status()
            for e in r.json().get("events", []):
                comp = e["competitions"][0]
                cs = comp["competitors"]
                h = next(c for c in cs if c["homeAway"] == "home")
                a = next(c for c in cs if c["homeAway"] == "away")
                st = e["status"]["type"]
                out.append({
                    "id": e["id"],
                    "date": e.get("date"),
                    "home": ESPN_ALIASES.get(h["team"]["displayName"], h["team"]["displayName"]),
                    "away": ESPN_ALIASES.get(a["team"]["displayName"], a["team"]["displayName"]),
                    "home_score": _score(h),
                    "away_score": _score(a),
                    "state": st.get("state"),                # pre | in | post
                    "detail": st.get("shortDetail") or st.get("detail"),
                    "clock": e["status"].get("displayClock"),
                })
        except Exception:                                    # noqa: BLE001
            continue
    return out


# Ronda DIRECTA por el slug oficial de ESPN (season.slug). Es ROBUSTO: no depende del texto de
# los slots, que ESPN reemplaza por el equipo real cuando la llave alimentadora ya se jugó.
_SLUG_ROUND = {
    "round-of-32": ("R32", "Dieciseisavos", 1),
    "round-of-16": ("R16", "Octavos", 2),
    "quarterfinals": ("QF", "Cuartos", 3),
    "semifinals": ("SF", "Semifinales", 4),
    "3rd-place-match": ("3P", "Tercer puesto", 5),
    "final": ("F", "Final", 6),
}


def _ko_round(home, away):
    """RESPALDO (cuando falta el slug): clasifica la ronda por el texto de los slots de ESPN.
    Devuelve (clave, nombre, orden). Una ronda se identifica por a quién referencia: la Final
    junta ganadores de Semifinal, los Cuartos juntan ganadores de Octavos ('Round of 16'), etc.
    OJO: esto se rompe cuando ESPN ya resolvió AMBOS lados a equipos reales — por eso se prefiere
    el slug oficial (`_SLUG_ROUND`)."""
    s = f"{home} | {away}"
    if "Semifinal" in s and "Loser" in s:   return "3P", "Tercer puesto", 5
    if "Semifinal" in s:                     return "F", "Final", 6
    if "Quarterfinal" in s:                  return "SF", "Semifinales", 4
    if "Round of 16" in s:                   return "QF", "Cuartos", 3
    if "Round of 32" in s:                   return "R16", "Octavos", 2
    return "R32", "Dieciseisavos", 1


def fetch_bracket(dates):
    """Eventos de fase ELIMINATORIA de ESPN (bracket oficial), con la ronda clasificada. ESPN ya trae
    la estructura oficial y va rellenando los equipos según se definen los grupos (placeholders tipo
    'Group A Winner' / 'Third Place Group ...' hasta que se resuelven). `dates`: lista 'YYYYMMDD'.
    Devuelve [{round, round_name, order, date, id, home, away, home_score, away_score, state}].

    BLINDAJE (bug "Argentina x2", jul 2026): el mismo evento puede venir en DOS páginas de fecha
    adyacentes (partidos de madrugada UTC), y un evento con slug NO-eliminatorio caía al respaldo
    `_ko_round`, cuyo default es R32. Cualquiera de los dos contamina la lista y CORRE la numeración
    posicional de `knockout.build_bracket` -> proyecta equipos equivocados en los cruces. Por eso:
    se DEDUPLICA por id de evento y se DESCARTA todo evento cuyo slug exista pero no sea de
    eliminatoria (el respaldo textual queda solo para eventos SIN slug)."""
    out = []
    seen_ids = set()                                     # dedup entre páginas de fecha adyacentes
    for d in dates:
        try:
            r = requests.get(f"{BASE}/scoreboard", params={"dates": d}, headers=_H, timeout=20)
            r.raise_for_status()
            for e in r.json().get("events", []):
                if e.get("id") in seen_ids:               # ya visto en otra página -> no duplicar
                    continue
                comp = e["competitions"][0]
                cs = comp["competitors"]
                h = next(c for c in cs if c["homeAway"] == "home")
                a = next(c for c in cs if c["homeAway"] == "away")
                hn = ESPN_ALIASES.get(h["team"]["displayName"], h["team"]["displayName"])
                an = ESPN_ALIASES.get(a["team"]["displayName"], a["team"]["displayName"])
                slug = (e.get("season") or {}).get("slug")
                if slug in _SLUG_ROUND:                       # ronda OFICIAL por slug (robusto)
                    rk, rname, order = _SLUG_ROUND[slug]
                elif slug:                                     # slug presente pero NO de eliminatoria
                    continue                                   # (p.ej. fase de grupos) -> fuera
                else:                                          # respaldo: por el texto de los slots
                    rk, rname, order = _ko_round(hn, an)
                seen_ids.add(e.get("id"))
                out.append({
                    "round": rk, "round_name": rname, "order": order, "slug": slug,
                    "date": e.get("date"), "id": e["id"], "home": hn, "away": an,
                    "home_score": _score(h), "away_score": _score(a),
                    "state": e["status"]["type"].get("state"),
                })
        except Exception:                                    # noqa: BLE001
            continue
    return out


def fetch_lineup(event_id, timeout=20):
    """XI titular CONFIRMADO vía /summary?event=id.

    Devuelve {'home':[{id,name,pos}...], 'away':[...]} con los 11 titulares de cada lado,
    o None. `pos` es la abreviatura de posición (G/D/M/F) cuando ESPN la trae. Mismo GET
    gratis que ya usábamos; solo enriquecemos cada jugador con id+posición para el ajuste
    automático por alineación (wc2026.lineups.auto_adjustments)."""
    try:
        r = requests.get(f"{BASE}/summary", params={"event": event_id}, headers=_H, timeout=timeout)
        r.raise_for_status()
        out = {}
        for ros in r.json().get("rosters", []):
            side = ros.get("homeAway")
            xi = []
            for p in ros.get("roster", []):
                if not p.get("starter"):
                    continue
                ath = p.get("athlete", {})
                pos = (p.get("position") or ath.get("position") or {}).get("abbreviation")
                xi.append({"id": str(ath.get("id") or ""), "name": ath.get("displayName") or "",
                           "pos": pos})
            if side and xi:
                out[side] = xi
        return out or None
    except Exception:                                        # noqa: BLE001
        return None
