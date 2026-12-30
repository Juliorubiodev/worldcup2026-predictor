"""Ajuste por alineación confirmada (Fase B - loop en vivo T-10).

A T-10 del pitazo ya hay XI confirmado. Si falta un titular clave, ajustamos las medias
de goles (λ) del partido. El ajuste se expresa por equipo:

    adjustments[equipo] = {"attack": m_a, "concede": m_c}
        m_a < 1  -> el equipo ATACA menos (falta delantero/creador clave)
        m_c > 1  -> el equipo CONCEDE más (falta central/portero clave)

Efecto:  λ_local  *= attack[local]  * concede[visita]
         λ_visita *= attack[visita] * concede[local]

Las alineaciones se ingresan en data/lineup_adjustments.json (manual ahora). El fetch
automático desde API-Football se deja como función enchufable (requiere su API key).
"""
from __future__ import annotations
import json
import os
import unicodedata

from .data import DATA_DIR

ADJ_PATH = os.path.join(DATA_DIR, "lineup_adjustments.json")
KEY_PATH = os.path.join(DATA_DIR, "key_players.json")
STREAK_PATH = os.path.join(DATA_DIR, "lineup_absence_streaks.json")

# --- Parámetros del ajuste automático (FIJOS por evidencia; NO re-tunear con <100 partidos) ---
# Magnitud cruda por rol y peso w (1.0 crítico / 0.6 importante): mult = 1 ± delta*w.
RAW = {"attacker": 0.12, "creator": 0.08, "defender": 0.07, "keeper": 0.04}
ATTACK_FLOOR, CONCEDE_CEIL = 0.80, 1.18     # topes duros (≈ techo de 8-15% de swing de la evidencia)
MIN_XI = 11                                  # un XI titular tiene 11; menos = XI truncada/basura
MAX_KEY_ABS = 3                              # >=3 jugadores clave fuera de un equipo = XI dudosa -> no tocar
STREAK_DISABLE = 6                           # si un "clave" lleva 6+ partidos seguidos fuera, es entrada rancia (no convocado)
VALIDATE_STARTS = 2                          # una entrada solo es "validada" tras verla de TITULAR en >=2 XI reales
# Factor de régimen f (resuelve el doble-conteo del mercado): mult_aplicado = 1 + (mult_crudo-1)*f.
F_NO_MARKET, F_STALE, F_FRESH = 1.0, 1.0, 0.30
LINEUP_RELEASE_BEFORE_KO = 3600              # el XI confirmado sale ~T-60; si la cuota se bajó después, ya lo vio


def load_adjustments():
    if not os.path.exists(ADJ_PATH):
        return {}
    with open(ADJ_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_key_players():
    """Lista blanca curada de jugadores clave: {equipo: [{name, id?, role, weight}]}.
    Indexada por equipo (nombre del dataset). Vacío si no existe o está mal formado.
    Se filtra a entradas válidas (valor = lista) para que un error de edición no rompa nada."""
    if not os.path.exists(KEY_PATH):
        return {}
    try:
        with open(KEY_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {team: v for team, v in data.items()
            if not team.startswith("_") and isinstance(v, list)}     # ignora _README y entradas raras


def load_streaks():
    try:
        with open(STREAK_PATH, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_streaks(streaks):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = STREAK_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(streaks, f, ensure_ascii=False)
    os.replace(tmp, STREAK_PATH)


def _norm(s):
    """minúsculas, sin acentos, sin espacios extra (para comparar nombres de forma exacta)."""
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())


def multipliers(home, away, adj):
    """(mult_λ_local, mult_λ_visita) a partir de los ajustes por equipo."""
    def g(team, key):
        return float(adj.get(team, {}).get(key, 1.0))
    mh = g(home, "attack") * g(away, "concede")
    ma = g(away, "attack") * g(home, "concede")
    return mh, ma


def _present(kp, ids, names):
    kid, kname = str(kp.get("id") or ""), _norm(kp.get("name"))
    return bool((kid and kid in ids) or (kname and kname in names))


def find_absences(xi, key_list):
    """Jugadores de la lista blanca que NO están en el XI titular confirmado.
    `xi` = lista de {id, name, pos}; `key_list` = clave del equipo. Match por id exacto o,
    si no, por nombre normalizado EXACTO (nunca por subcadena -> evita colisiones 'Silva')."""
    ids = {str(p.get("id")) for p in xi if p.get("id")}
    names = {_norm(p.get("name")) for p in xi}
    return [kp for kp in key_list if isinstance(kp, dict) and not _present(kp, ids, names)]


def _xi_plausible(xi):
    """Rechaza un XI con posiciones pero SIN portero (señal de XI 'probable'/equivocada de ESPN)."""
    known = [str(p.get("pos") or "").upper() for p in xi if p.get("pos")]
    if len(known) >= 8 and not any(x.startswith("G") for x in known):
        return False
    return True


def _team_adjustment(absences):
    """{attack, concede} de UN equipo dadas sus ausencias clave. Cada ausencia trae su PROPIO
    factor `f` efectivo (régimen de mercado + compuerta de validación), así una entrada aún no
    validada pesa poco aunque el partido sea sin-mercado/viejo.

    Regla de apilado: cuenta la ausencia más importante a peso completo; las demás solo si son
    tier-1 (weight 1.0) — la plantilla absorbe al hombre marginal. Portero solo si es tier-1."""
    eff = []
    for a in absences:
        role, w = a.get("role"), float(a.get("weight", 0.6))
        if role == "keeper" and w < 1.0:        # portero suplente ≈ ruido: ignorar
            continue
        if role not in RAW:
            continue
        eff.append((RAW[role] * w, role, w, float(a.get("f", 1.0))))
    if not eff:
        return {"attack": 1.0, "concede": 1.0}
    eff.sort(reverse=True, key=lambda x: x[0])    # la más impactante primero
    attack = concede = 1.0
    for i, (_, role, w, f) in enumerate(eff):
        if i > 0 and w < 1.0:                      # 2ª+ ausencia: solo si es tier-1
            continue
        delta = RAW[role] * w * f                  # f escala el tamaño de la desviación (anti doble-conteo + validación)
        if role in ("attacker", "creator"):
            attack *= (1 - delta)
        else:                                     # defender / keeper -> el equipo concede más
            concede *= (1 + delta)
    attack = max(ATTACK_FLOOR, min(1.0, attack))   # topes duros
    concede = min(CONCEDE_CEIL, max(1.0, concede))
    return {"attack": round(attack, 3), "concede": round(concede, 3)}


def _regime_f(has_market, fetched_at, kickoff_epoch):
    """Factor f y etiqueta de régimen. Resuelve el doble-conteo: f=1 donde NO hay mercado fresco
    (eliminatorias, ventana T-60→último pull), f pequeño donde el cierre ya precificó la baja."""
    if not has_market:
        return F_NO_MARKET, "sin mercado"
    if fetched_at is None or kickoff_epoch is None:     # sin timestamp fiable -> fail-safe: tratar como fresco
        return F_FRESH, "mercado (conservador)"
    if fetched_at >= kickoff_epoch - LINEUP_RELEASE_BEFORE_KO:
        return F_FRESH, "mercado fresco (ya lo precificó)"
    return F_STALE, "mercado viejo (no vio el XI)"


def _team_absences(team, xi, key_list, streaks, match_key):
    """Ausencias clave A PENALIZAR de un equipo, actualizando la racha de ausencias por jugador.
    Descarta: entradas rancias (ausente STREAK_DISABLE+ partidos seguidos = jugador no convocado,
    error de la lista) y XI basura (todas las estrellas, ≥2, fuera a la vez, o ≥3 ausencias)."""
    key_list = [kp for kp in key_list if isinstance(kp, dict)]
    if not key_list:
        return []
    ids = {str(p.get("id")) for p in xi if p.get("id")}
    names = {_norm(p.get("name")) for p in xi}
    absent = []
    for kp in key_list:
        sk = f"{team}|{_norm(kp.get('name'))}"
        rec = streaks.get(sk)
        if not isinstance(rec, dict):                     # migra formato viejo [n,last] o inicializa
            rec = {"absent": rec[0], "last": rec[1], "seen": 0, "seen_last": None} \
                if isinstance(rec, list) and len(rec) >= 2 else \
                {"absent": 0, "last": None, "seen": 0, "seen_last": None}
        if _present(kp, ids, names):                      # VISTO de titular -> avanza la validación
            rec["absent"], rec["last"] = 0, None
            if rec.get("seen_last") != match_key:         # cuenta por PARTIDO, no por cómputo
                rec["seen"] = rec.get("seen", 0) + 1
                rec["seen_last"] = match_key
        else:                                             # ausente
            if rec.get("last") != match_key:
                rec["absent"] = rec.get("absent", 0) + 1
                rec["last"] = match_key
            validated = rec.get("seen", 0) >= VALIDATE_STARTS
            absent.append({**kp, "streak": rec["absent"], "validated": validated})
        streaks[sk] = rec
    if (len(absent) == len(key_list) and len(key_list) >= 2) or len(absent) >= MAX_KEY_ABS:
        return []                                          # XI basura: demasiadas estrellas fuera
    return [kp for kp in absent if kp["streak"] <= STREAK_DISABLE]   # ignora entradas rancias


def auto_adjustments(matches, key_map, streaks=None):
    """Ajustes automáticos por alineación. `matches` = lista de dicts ya resueltos por el servidor:
        {key, home, away, xi_home:[{id,name,pos}], xi_away:[...], has_market, fetched_at, kickoff_epoch}
    `streaks` = dict de rachas de ausencia (se muta in-place; el servidor lo carga y lo guarda).
    Devuelve (adj, audit): adj={equipo:{attack,concede}} para multipliers(); audit={key:{...}} para la UI.
    Función PURA (sin red): el servidor baja los XI de ESPN y se los pasa aquí."""
    streaks = streaks if streaks is not None else {}
    adj, audit = {}, {}
    for m in matches:
        xh, xa = m.get("xi_home") or [], m.get("xi_away") or []
        if len(xh) < MIN_XI or len(xa) < MIN_XI:          # XI incompleta -> XI dudosa, no tocar
            continue
        if not _xi_plausible(xh) or not _xi_plausible(xa):   # XI sin portero -> basura
            continue
        abs_h = _team_absences(m["home"], xh, key_map.get(m["home"], []), streaks, m["key"])
        abs_a = _team_absences(m["away"], xa, key_map.get(m["away"], []), streaks, m["key"])
        if not abs_h and not abs_a:
            continue
        f, regime = _regime_f(m.get("has_market"), m.get("fetched_at"), m.get("kickoff_epoch"))
        # COMPUERTA DE CONFIANZA: una entrada aún no validada (no vista de titular >=2 veces) nunca
        # pega a plena potencia, aunque el partido sea sin-mercado/viejo (tapa el hueco de F_STALE=1.0).
        for a in abs_h + abs_a:
            a["f"] = f if a.get("validated") else min(f, F_FRESH)
        ah, aa = _team_adjustment(abs_h), _team_adjustment(abs_a)
        if ah != {"attack": 1.0, "concede": 1.0}:
            adj[m["home"]] = ah
        if aa != {"attack": 1.0, "concede": 1.0}:
            adj[m["away"]] = aa
        if (abs_h and ah != {"attack": 1.0, "concede": 1.0}) or (abs_a and aa != {"attack": 1.0, "concede": 1.0}):
            def _out(lst):
                return [{"name": a.get("name"), "streak": a.get("streak"),
                         "validated": bool(a.get("validated"))} for a in lst]
            audit[m["key"]] = {
                "home_out": _out(abs_h), "away_out": _out(abs_a),
                "regime": regime, "f": round(f, 2), "mult_home": ah, "mult_away": aa}
    return adj, audit


def fetch_lineups_apifootball(api_key, fixture_id):
    """ENCHUFABLE: alineaciones confirmadas vía API-Football (requiere API key propia).

    Devuelve el XI por equipo para que tú (o una heurística sobre valor de plantilla
    Transfermarkt) derives los multiplicadores. No se usa por defecto.
    """
    import requests
    r = requests.get(
        "https://v3.football.api-sports.io/fixtures/lineups",
        headers={"x-apisports-key": api_key},
        params={"fixture": fixture_id}, timeout=30)
    r.raise_for_status()
    return r.json().get("response", [])
