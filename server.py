"""Servidor web del sistema de predicción (el ÚNICO proceso a correr en la VPS).

Seguridad:
  - LOGIN obligatorio en todas las rutas y la API (sesión firmada).
  - Contraseña NUNCA en código: se lee de WC_PASSWORD (o data/credentials.txt) y se
    guarda solo su hash en memoria (PBKDF2). Comparación en tiempo constante.
  - Rate-limiting anti fuerza-bruta en el login (10 intentos / 15 min por IP).
  - Cookies HttpOnly + SameSite (+ Secure si WC_HTTPS=1), límite de tamaño de petición.
  - Cabeceras de seguridad (anti-clickjacking, nosniff, CSP, etc.).
  - Sin SQL en el sistema -> sin superficie de inyección SQL.

Hace todo solo: scheduler interno que refresca datos+cuotas+simulación y sirve el dashboard.

Arranque local:  python server.py   (lee credenciales de .env)
"""
from __future__ import annotations
import datetime as dt
import os
import secrets
import threading
import time

import pandas as pd
from flask import (Flask, Response, jsonify, redirect, request,
                   send_from_directory, session, url_for)
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "webapp")

# Carga .env si existe (para correr local sin exportar variables a mano)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(APP_DIR, ".env"))
except Exception:
    pass

from wc2026.data import DATA_DIR          # noqa: E402
from wc2026.pipeline import Pipeline       # noqa: E402
from wc2026 import reports, lineups, userpicks, espn, freeze, knockout  # noqa: E402
from wc2026.decision import g              # noqa: E402
from wc2026.monte_carlo import TournamentSimulator, derive_groups  # noqa: E402

REFRESH_HOURS = float(os.environ.get("WC_REFRESH_HOURS", "6"))
SIM_N = int(os.environ.get("WC_SIM_N", "10000"))

app = Flask(__name__, static_folder=None)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("WC_HTTPS", "0") == "1",
    MAX_CONTENT_LENGTH=64 * 1024,         # rechaza cuerpos enormes
    PERMANENT_SESSION_LIFETIME=dt.timedelta(days=7),
)
# Solo confiar en X-Forwarded-* si hay un proxy (nginx) que las sanee (WC_BEHIND_PROXY=1).
# Por defecto NO: con el puerto directo, request.remote_addr es la IP TCP real (no
# falsificable). Si confiáramos siempre, el rate-limiting del login sería evadible
# falsificando X-Forwarded-For. [fix auditoría HIGH-1]
if os.environ.get("WC_BEHIND_PROXY") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

_lock = threading.Lock()
_compute_lock = threading.Lock()           # serializa cómputos (evita STATE pisado + créditos duplicados)
SWING_REST = True                          # perfil SWING/agresivo para el resto del torneo (decisión del usuario,
                                           #   jun-2026): todos los partidos por venir van a la moda (máx varianza).
STATE = {"status": "iniciando", "updated": None, "predictions": [],
         "simulation": [], "standings": {}, "n_market": 0, "sim_conditioned": 0}
_GROUP_FX = None                           # último DataFrame de fase de grupos (para recomputar tablas barato)
_LAST_LOOKUP = {}                          # último consenso de cuotas (para re-simular sin gastar créditos)

# ESPN: resultados finales (rápidos) + marcadores en vivo. Se refresca aparte (gratis).
ESPN = {}                                  # frozenset(local,visita) -> evento
_espn_today = dt.date.today()              # fecha real; compute() lo re-sincroniza con pipe.today
_LIVE_KO_COUNT = 0                         # nº de cruces KO finalizados que el modelo ya incorporó (Elo/goles)


def _post_ko_count():
    """Cuántos partidos de ELIMINATORIAS (date > fin de grupos) ve ESPN como finalizados. Sirve para
    detectar cuándo un cruce KO recién terminó y hay que RE-APRENDER el modelo + recalcular sim/tablas."""
    n = 0
    for e in ESPN.values():
        if e.get("state") == "post" and e.get("home_score") is not None \
                and e.get("away_score") is not None and e.get("date"):
            try:
                if str(pd.to_datetime(e["date"]).date()) > reports.GROUP_STAGE_END:
                    n += 1
            except Exception:                  # noqa: BLE001
                pass
    return n


def _live_results_from_espn():
    """Resultados YA FINALIZADOS que ve ESPN (grupos + TODAS las rondas de eliminatoria), como DataFrame
    tipo fixtures, para que el modelo (Elo + goles) APRENDA de ellos al instante — sin esperar el ~1 día
    de lag de martj42. Los nombres ya vienen reconciliados (ESPN_ALIASES); KO = cancha neutral. El dedup
    de `merge_live_results` evita duplicar los de grupos que el dataset ya trae."""
    rows = []
    for e in ESPN.values():
        if e.get("state") != "post" or e.get("home_score") is None or e.get("away_score") is None:
            continue
        d = e.get("date")
        if not d:
            continue
        try:
            ts = pd.Timestamp(pd.to_datetime(d).date())
        except Exception:                      # noqa: BLE001
            continue
        rows.append({"date": ts, "home_team": e["home"], "away_team": e["away"],
                     "home_score": int(e["home_score"]), "away_score": int(e["away_score"]),
                     "tournament": "FIFA World Cup", "city": None, "country": None, "neutral": True})
    return pd.DataFrame(rows) if rows else None


def _new_post_result():
    """¿ESPN ya da por finalizado algún partido (grupos o ELIMINATORIAS) que el último cómputo aún no
    reflejó? Dispara el recálculo de sim+tablas Y el re-aprendizaje del modelo (Elo/goles) sin esperar
    al próximo cómputo (hasta 6 h)."""
    if _post_ko_count() > _LIVE_KO_COUNT:          # un cruce de eliminatoria recién finalizó
        return True
    if _GROUP_FX is None:
        return False
    for r in _GROUP_FX.itertuples(index=False):
        if pd.isna(r.home_score):
            e = ESPN.get(frozenset((r.home_team, r.away_team)))
            if e and e.get("state") == "post" and e.get("home_score") is not None \
                    and e.get("away_score") is not None:
                return True
    return False


def refresh_espn(wide=False):
    """Baja el marcador en vivo / resultado de ESPN (gratis) y lo indexa por par de equipos.
    Si detecta un partido recién finalizado, recalcula simulación+tablas (sin gastar créditos).

    `wide=False` (cada 3 min): ventana corta -3..+1 días (en vivo + resultados recientes).
    `wide=True` (al arrancar y cada 6 h): ventana amplia hasta +14 días para tener los HORARIOS de
    los próximos partidos (la hora se respalda con ESPN cuando las cuotas aún no la traen).
    FUSIONA en vez de reemplazar: así el refresco corto no borra los horarios futuros ya bajados."""
    global ESPN
    span = range(-3, 15) if wide else (-3, -2, -1, 0, 1)
    dates = [(_espn_today + dt.timedelta(days=k)).strftime("%Y%m%d") for k in span]
    events = espn.fetch_scoreboard(dates)
    if events:
        ESPN.update({frozenset((e["home"], e["away"])): e for e in events})
        if _new_post_result():     # resultado nuevo -> que Posiciones y Simulación no esperen 6 h
            threading.Thread(target=_recompute_tournament, daemon=True).start()


_last_refresh = 0.0                        # epoch del último refresco con cuotas (guarda de créditos)


def prematch_refresh():
    """Disciplina de cierre: si un partido arranca en ~20 min, refresca para la línea de cierre.
    Guardado para no gastar créditos: máximo uno cada ~25 min."""
    if time.time() - _last_refresh < 1500:
        return
    now = dt.datetime.now(dt.timezone.utc)
    for p in STATE.get("predictions", []):
        ko = p.get("kickoff")
        if not ko or "real_local" in p:
            continue
        try:
            k = dt.datetime.fromisoformat(ko.replace("Z", "+00:00"))
        except ValueError:
            continue
        if 0 <= (k - now).total_seconds() / 60.0 <= 20:
            threading.Thread(target=refresh, daemon=True).start()
            return


# ---------------- credenciales (nunca en código) ----------------
def _persisted(envvar, filename, generator):
    val = os.environ.get(envvar)
    if val:
        return val
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        return open(path, encoding="utf-8").read().strip()
    val = generator()
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(val)
    except OSError:
        pass
    return val


app.secret_key = _persisted("WC_SECRET_KEY", "secret.key", lambda: secrets.token_hex(32))
WC_USER = os.environ.get("WC_USER", "admin")
_pw = _persisted("WC_PASSWORD", "credentials.txt", lambda: secrets.token_urlsafe(9))
_PW_HASH = generate_password_hash(_pw)        # solo el hash queda en memoria
del _pw
print(f"[AUTH] Login activo para el usuario '{WC_USER}'.")


# ---------------- rate-limiting de login ----------------
_fails: dict[str, list[float]] = {}
_fails_lock = threading.Lock()
MAX_FAILS, WINDOW = 10, 900                    # 10 intentos fallidos / 15 min por IP


def _blocked(ip):
    now = time.time()
    with _fails_lock:
        arr = [t for t in _fails.get(ip, []) if now - t < WINDOW]
        _fails[ip] = arr
        return len(arr) >= MAX_FAILS


def _record_fail(ip):
    with _fails_lock:
        _fails.setdefault(ip, []).append(time.time())


# ---------------- guardas y cabeceras ----------------
PUBLIC_PATHS = ("/login", "/health")


@app.before_request
def _guard():
    if request.path in PUBLIC_PATHS or session.get("auth"):
        return
    if request.path.startswith("/api/"):
        return jsonify({"error": "no autenticado"}), 401
    return redirect(url_for("login"))


@app.after_request
def _security_headers(resp):
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data: https://flagcdn.com; "
        "base-uri 'self'; frame-ancestors 'none'")
    return resp


# ---------------- login ----------------
@app.get("/login")
def login():
    return send_from_directory(WEB_DIR, "login.html")


@app.post("/login")
def login_post():
    ip = request.remote_addr or "?"
    if _blocked(ip):
        return Response("Demasiados intentos fallidos. Espera 15 minutos.", status=429)
    u = request.form.get("user", "")
    p = request.form.get("password", "")
    if secrets.compare_digest(u, WC_USER) and check_password_hash(_PW_HASH, p):
        with _fails_lock:
            _fails.pop(ip, None)               # un login correcto borra los fallos previos
        session.clear()                        # evita fijación de sesión
        session.permanent = True
        session["auth"] = True
        return redirect(url_for("index"))
    _record_fail(ip)
    return redirect(url_for("login") + "?e=1")


@app.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------------- cómputo ----------------
def _augment_results(fx, use_manual=True):
    """Rellena los marcadores que el dataset (martj42) aún no tiene, usando ESPN (resultado
    FINAL) y los resultados manuales. Así Posiciones, Simulación y la detección de "ya
    arrancó" usan los MISMOS resultados al día que la pestaña de Partidos (que ya lee ESPN).
    Sin esto, las tablas y la simulación se quedaban un día atrás respecto a los partidos.

    `use_manual=False`: IGNORA resultados_manuales.json y usa SOLO el resultado OFICIAL
    (dataset/ESPN). El override manual existe para que los PUNTOS cuadren con Polla Ya (que
    a veces puntúa distinto al oficial, p.ej. Argelia-Austria: ESPN 3-3 pero la polla 3-2),
    pero NO debe tocar la TABLA: con 3-2 Argelia salía 2ª y Austria 3ª (a terceros), cuando
    oficialmente Austria es 2ª. Tabla/sim/cuadro/terceros -> oficial; Partidos/puntos -> polla."""
    manual = userpicks.load_results_manual() if use_manual else {}
    fx = fx.copy()
    filled = 0
    for i, r in fx.iterrows():
        h, a = r["home_team"], r["away_team"]
        key = f"{r['date'].date()}|{h}|{a}"
        if key in manual:                          # corrección MANUAL = autoritativa: override de dataset Y ESPN
            fx.at[i, "home_score"], fx.at[i, "away_score"] = manual[key][0], manual[key][1]
            filled += 1
            continue                               # (p.ej. ESPN marcó Argelia-Austria 3-3 pero Polla Ya lo puntuó 3-2)
        if not pd.isna(r["home_score"]):           # el dataset ya lo trae
            continue
        e = ESPN.get(frozenset((h, a)))            # si no, ESPN (resultado FINAL)
        if e and e.get("state") == "post" and e.get("home_score") is not None \
                and e.get("away_score") is not None:
            hs, as_ = (e["home_score"], e["away_score"]) if e.get("home") == h \
                else (e["away_score"], e["home_score"])
            fx.at[i, "home_score"], fx.at[i, "away_score"] = hs, as_   # ambos goles o nada
            filled += 1
    return fx


def _started_keys(pipe, fixtures, lookup):
    """Keys de los partidos que YA arrancaron (su predicción se congela y no se recalcula).

    Se calcula ANTES de predecir y se pasa tanto a predict_fixtures (para NO anclar totales
    a un partido en curso) como a freeze.apply — así ambos coinciden exactamente en qué está
    arrancado. Señales, de más a menos fiable: resultado en el dataset · ESPN en vivo/
    finalizado · pitazo (kickoff de las cuotas) ya pasado."""
    now = dt.datetime.now(dt.timezone.utc)
    started = set()
    for r in fixtures.itertuples(index=False):
        k = f"{r.date.date()}|{r.home_team}|{r.away_team}"
        if not pd.isna(r.home_score):
            started.add(k); continue
        e = ESPN.get(frozenset((r.home_team, r.away_team)))
        if e and e.get("state") in ("in", "post"):
            started.add(k); continue
        hc, ac = pipe.resolve(r.home_team), pipe.resolve(r.away_team)
        entry = lookup.get(frozenset((hc, ac))) if (hc and ac) else None
        ko = entry.get("kickoff") if entry else None
        if ko:
            try:
                if dt.datetime.fromisoformat(ko.replace("Z", "+00:00")) <= now:
                    started.add(k)
            except (ValueError, TypeError, AttributeError):
                pass
    return started


def _to_epoch(iso):
    try:
        return dt.datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError, AttributeError):
        return None


def _lineup_auto(pipe, shown, lookup, started):
    """Ajuste automático por alineación: baja el XI confirmado de ESPN SOLO para partidos que
    arrancan pronto (~90 min) y aún no empezaron, detecta ausencias de jugadores clave y
    devuelve (adj, audit). Si no hay lista blanca (data/key_players.json), no hace nada."""
    key_map = lineups.load_key_players()
    if not key_map:
        return {}, {}
    now = time.time()
    matches, fetches = [], 0
    for r in shown.itertuples(index=False):
        if pd.notna(r.home_score):
            continue
        key = f"{r.date.date()}|{r.home_team}|{r.away_team}"
        if key in started:
            continue
        hc, ac = pipe.resolve(r.home_team), pipe.resolve(r.away_team)
        entry = lookup.get(frozenset((hc, ac))) if (hc and ac) else None
        ev = ESPN.get(frozenset((r.home_team, r.away_team)))
        ko = _to_epoch(entry.get("kickoff")) if entry else None
        if ko is None and ev:
            ko = _to_epoch(ev.get("date"))
        if ko is None or not (now - 600 <= ko <= now + 3600):   # solo ~T-60..T-0 (cuando el XI ya salió)
            continue
        if not ev or not ev.get("id") or fetches >= 6:          # tope de descargas por cómputo
            continue
        lu = espn.fetch_lineup(ev["id"], timeout=8); fetches += 1   # timeout corto: no bloquear el compute
        if not lu:
            continue
        xi_h, xi_a = (lu.get("home"), lu.get("away")) if ev.get("home") == r.home_team \
            else (lu.get("away"), lu.get("home"))
        matches.append({"key": key, "home": r.home_team, "away": r.away_team,
                        "xi_home": xi_h, "xi_away": xi_a,
                        "has_market": bool(entry and entry.get("probs")),
                        "fetched_at": entry.get("fetched_at") if entry else None,
                        "kickoff_epoch": ko})
    if not matches:
        return {}, {}
    try:                                                        # un whitelist mal editado NO debe tumbar el compute
        streaks = lineups.load_streaks()
        adj, audit = lineups.auto_adjustments(matches, key_map, streaks)
        lineups.save_streaks(streaks)
        return adj, audit
    except Exception:                                           # noqa: BLE001
        return {}, {}


def _ko_norm(iso):
    if iso and iso.endswith("Z") and iso.count(":") == 1:       # ESPN "...T17:00Z" sin segundos
        return iso[:-1] + ":00Z"
    return iso


def _knockout(pipe, standings, lookup=None, started=None):
    """Cuadro OFICIAL (ESPN, se auto-rellena) + predicción (perfil SWING) en cada cruce definido +
    mejores terceros. Devuelve (bracket, thirds, ko_rows): `ko_rows` son filas de pronóstico CON EL
    MISMO DETALLE que las de grupos (para la pestaña Partidos), de los cruces ya proyectados.
    `started`: keys de partidos ya arrancados (se complementa con el estado ESPN del propio cuadro)
    para que las filas KO también se CONGELEN al pitazo — antes iban con started_keys=set() y un
    octavo aún fuera del dataset se re-anclaba al mercado en pleno partido.
    Falla en silencio para no tumbar el compute."""
    try:
        thirds = knockout.best_thirds(standings)
    except Exception:                                           # noqa: BLE001
        thirds = []
    bracket, ko_rows = {"rounds": [], "third": None}, []
    try:
        ko_start = pd.Timestamp(reports.GROUP_STAGE_END) + pd.Timedelta(days=1)
        dates = [(ko_start + pd.Timedelta(days=k)).strftime("%Y%m%d") for k in range(23)]
        events = espn.fetch_bracket(dates)

        lk = lookup or {}

        def _pred(h, a):
            mp = reports.market_for(pipe, lk, h, a)             # consenso de casas, si hay cuotas para el cruce
            hc, ac = pipe.resolve(h), pipe.resolve(a)
            entry = lk.get(frozenset((hc, ac))) if (hc and ac) else None
            tot = entry.get("total_mu") if entry else None
            mar = entry.get("margin_mu") if entry else None
            if mar is not None and entry and entry.get("home") != hc:
                mar = -mar
            p = pipe.predict(h, a, home_field=0.0, market_probs=mp, total_mu=tot, margin_mu=mar,
                             knockout=True)                     # neutral + mercado + política KO
            if "error" in p:
                return None
            pH, pD, pA = p["p_home"], p["p_draw"], p["p_away"]
            adv = pH + pD * pH / (pH + pA + 1e-9)               # el empate se resuelve (prórroga/penales)
            ph, pa = p["pred"]
            return {"marcador": f"{ph}-{pa}", "p_home": round(pH, 3), "p_draw": round(pD, 3),
                    "p_away": round(pA, 3), "p_pasa_local": round(adv, 3)}

        bracket = knockout.build_bracket(events, _pred, standings)

        # filas con DETALLE COMPLETO de los cruces ya definidos -> aparecen en la pestaña Partidos
        seen, meta = set(), {}
        rows_fx = []
        ko_started = set(started or ())                        # + estado ESPN del propio cuadro
        allm = [m for rnd in bracket["rounds"] for m in rnd["matches"]]
        if bracket.get("third"):
            allm.append(bracket["third"])
        for m in allm:
            if not m.get("defined"):
                continue
            key = (m["home"], m["away"])
            if key in seen:
                continue
            seen.add(key)
            d = pd.Timestamp(m["date"]) if m.get("date") else ko_start
            d = d.tz_localize(None) if d.tzinfo else d
            rows_fx.append({"date": d, "home_team": m["home"],
                            "away_team": m["away"], "home_score": float("nan"),
                            "away_score": float("nan"), "neutral": True})
            meta[key] = {"kickoff": _ko_norm(m.get("date")), "ronda": m.get("round_name") or "",
                         "confirmado": bool(m.get("confirmed"))}
            ep = _to_epoch(m.get("date")) if m.get("date") else None
            if m.get("state") in ("in", "post") or (ep and ep <= time.time()):
                ko_started.add(f"{d.date()}|{m['home']}|{m['away']}")   # mismo formato que predict_fixtures
        groups_done = str(pipe.today) > reports.GROUP_STAGE_END    # ¿terminó la fase de grupos?
        if rows_fx:
            ko_rows = reports.predict_fixtures(pipe, pd.DataFrame(rows_fx), lookup=lk,
                                               started_keys=ko_started, aggressive=SWING_REST)
            for r in ko_rows:                                  # hora + etiqueta de ronda + marca de proyectado
                info = meta.get((r.get("local"), r.get("visitante")), {})
                r["kickoff"] = info.get("kickoff")
                r["grupo"] = info.get("ronda", "")
                # cruce con AMBOS equipos ya puestos por ESPN = REAL (confirmado), aunque sea de
                # octavos en adelante; solo lo aún no definido por resultados queda "proyectado"
                r["proyectado"] = not (info.get("confirmado")
                                       or (info.get("ronda") == "Dieciseisavos" and groups_done))
            ko_rows, _ = freeze.apply(ko_rows, ko_started)     # congela la fila KO al pitazo
    except Exception:                                           # noqa: BLE001
        pass
    return bracket, thirds, ko_rows


def compute(sharp=False):
    """Calcula todo. SIEMPRE incluye el mercado de TOTALES (Over/Under) — es el que clava cuántos
    goles, sobre todo en goleadas (Alemania-Curazao: el mercado ve 6.4 goles, el modelo solo 2.8).
    Costo por escaneo = mercados x regiones; con h2h+totals+spreads son 3 mercados: `sharp=True`
    (refresco manual) usa eu+uk = 6 créditos; por defecto solo eu = 3 créditos.
    WC_BOOKMAKERS (env, coma-separado) MANDA sobre las regiones: grupos de hasta 10 casas se
    facturan como 1 región -> 10 casas afiladas cuestan lo mismo que "eu" (3 créditos)."""
    global _espn_today, _GROUP_FX, _LAST_LOOKUP, _LIVE_KO_COUNT
    pipe = Pipeline().build(live_results=_live_results_from_espn())   # el modelo APRENDE de grupos Y eliminatorias ya jugadas (sin lag de martj42)
    _LIVE_KO_COUNT = _post_ko_count()                                 # marca cuántos KO ya incorporó (gatillo de re-aprendizaje)
    _espn_today = pipe.today
    fx = _augment_results(reports.load_wc_fixtures())     # Polla Ya (manual) -> Partidos + puntos (cuadran con la polla)
    official_fx = _augment_results(reports.load_wc_fixtures(), use_manual=False)  # OFICIAL (ESPN) -> tabla/sim/cuadro/terceros
    group_fx = official_fx[official_fx["date"] <= pd.Timestamp(reports.GROUP_STAGE_END)]   # fase de grupos (resultado real)
    _GROUP_FX = group_fx
    # TODOS los partidos: no-jugados + TODOS los jugados. No se recorta por fecha para que los
    # puntos acumulados NO desaparezcan con el paso de los días (el filtro de día/grupo es solo UI).
    shown = fx.sort_values("date")
    bookmakers = os.environ.get("WC_BOOKMAKERS", "").strip() or None   # casas explícitas (opcional)
    lookup = reports.build_odds_lookup(pipe, verbose=False, include_totals=True,
                                       regions=("eu,uk" if sharp else "eu"),
                                       bookmakers=bookmakers)
    _LAST_LOOKUP = lookup
    groups = derive_groups(group_fx)
    team_group = {t: g for g, ts in groups.items() for t in ts}
    started = _started_keys(pipe, shown, lookup)            # un solo veredicto de "ya arrancó"
    auto_adj, lineup_audit = _lineup_auto(pipe, shown, lookup, started)   # XI confirmado de ESPN -> ajuste de λ
    adjustments = {**auto_adj, **lineups.load_adjustments()}              # el archivo manual SIEMPRE manda (kill switch)
    preds = reports.predict_fixtures(pipe, shown, lookup, adjustments,
                                     team_group, started_keys=started, aggressive=SWING_REST)
    for p in preds:                                        # respaldo de HORA: ESPN si las cuotas no la traen
        if not p.get("kickoff") and "error" not in p:      # (cuotas faltan en partidos lejanos o sin mercado)
            e = ESPN.get(frozenset((p.get("local"), p.get("visitante"))))
            ko = e.get("date") if e else None
            if ko:
                if ko.endswith("Z") and ko.count(":") == 1:   # ESPN da "...T17:00Z" sin segundos -> normalizar
                    ko = ko[:-1] + ":00Z"
                p["kickoff"] = ko
    preds, _ = freeze.apply(preds, started)                # fija la predicción de partidos ya arrancados
    for p in preds:                                         # adjunta el detalle de la alineación para la UI
        info = lineup_audit.get(f"{p.get('fecha')}|{p.get('local')}|{p.get('visitante')}")
        if info and not p.get("congelado"):
            p["lineup_info"] = info
    sim = TournamentSimulator(pipe, group_fx, market_lookup=lookup)   # la sim mezcla mercado igual que las tarjetas
    sim_df = sim.run(n=SIM_N)
    standings = reports.current_standings(group_fx)
    bracket, thirds, ko_rows = _knockout(pipe, standings, lookup, started)   # cuadro oficial + predicciones + mercado + terceros
    # Anti-DUPLICADO: el dataset ya trae los cruces reales (16avos) y el cómputo principal los predijo
    # (con la letra de grupo). _knockout los re-genera desde el bracket -> duplicado. Solución: a las
    # filas de eliminatoria del dataset les pongo su RONDA (no la letra de grupo) y solo añado de
    # ko_rows los cruces PROYECTADOS que el dataset aún NO tiene (octavos+).
    ronda_de = {frozenset((m["home"], m["away"])): rnd["name"]
                for rnd in bracket.get("rounds", []) for m in rnd["matches"]}
    seen = set()
    for p in preds:
        seen.add(frozenset((p.get("local"), p.get("visitante"))))
        if p.get("fase") == "eliminatorias":
            rn = ronda_de.get(frozenset((p.get("local"), p.get("visitante"))))
            if rn:
                p["grupo"] = rn                                       # "Dieciseisavos" en vez de la letra de grupo
            p["proyectado"] = False                                  # está en el dataset = cruce REAL
    preds = preds + [r for r in ko_rows
                     if frozenset((r.get("local"), r.get("visitante"))) not in seen]
    return {
        "status": "ok",
        "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "today": str(pd.Timestamp(pipe.today).date()),
        "predictions": preds,
        "simulation": sim_df.round(4).to_dict("records"),
        "standings": standings,
        "bracket": bracket,
        "thirds": thirds,
        "n_market": len(lookup),
        "sim_conditioned": int(sim.played),
        "model": pipe.kind,
        "refresh_hours": REFRESH_HOURS,
        "credits": reports.LAST_CREDITS,
        "with_totals": True,
        "sharp": sharp,
    }


def refresh(sharp=False):
    global STATE, _last_refresh
    with _compute_lock:                                # serializa: no se pisan dos cómputos ni se duplican créditos
        with _lock:
            STATE = {**STATE, "status": "actualizando"}
        try:
            STATE = compute(sharp)
            _last_refresh = time.time()
        except Exception as e:                          # noqa: BLE001
            STATE = {**STATE, "status": f"error: {type(e).__name__}: {e}"}


def _recompute_tournament():
    """Recalcula simulación + tablas + CUADRO con los resultados ESPN más recientes, SIN bajar
    cuotas (cero créditos): reutiliza el último consenso cacheado. Se dispara cuando ESPN ve
    un partido recién finalizado, para que Posiciones, Simulación y Eliminatorias no esperen
    al próximo cómputo completo (hasta 6 h). Antes NO reconstruía el cuadro y una proyección
    corrupta (bug "Argentina x2", jul 2026) quedaba pegada hasta 6 h después de existir el
    resultado real que la corregía."""
    global STATE, _GROUP_FX, _LIVE_KO_COUNT
    if not _compute_lock.acquire(blocking=False):      # ya hay un cómputo en curso -> él lo cubrirá
        return
    try:
        pipe = Pipeline().build(live_results=_live_results_from_espn())   # el modelo aprende del KO recién jugado
        _LIVE_KO_COUNT = _post_ko_count()
        group_fx = _augment_results(reports.load_wc_fixtures(), use_manual=False)   # tabla/sim = OFICIAL
        group_fx = group_fx[group_fx["date"] <= pd.Timestamp(reports.GROUP_STAGE_END)]
        _GROUP_FX = group_fx
        sim = TournamentSimulator(pipe, group_fx, market_lookup=_LAST_LOOKUP)
        sim_df = sim.run(n=SIM_N)
        standings = reports.current_standings(group_fx)
        upd = {"simulation": sim_df.round(4).to_dict("records"),
               "standings": standings, "sim_conditioned": int(sim.played)}
        # reconstruye el cuadro con el resultado recién caído (cero créditos: reusa _LAST_LOOKUP)
        bracket, thirds, ko_rows = _knockout(pipe, standings, _LAST_LOOKUP)
        if bracket.get("rounds"):                       # si _knockout falló, NO pisar el cuadro bueno
            ronda_de = {frozenset((m["home"], m["away"])): rnd["name"]
                        for rnd in bracket.get("rounds", []) for m in rnd["matches"]}
            preds, seen = [], set()
            for p in STATE.get("predictions", []):
                if p.get("proyectado"):                 # las filas proyectadas se regeneran del cuadro nuevo
                    continue
                p = dict(p)
                seen.add(frozenset((p.get("local"), p.get("visitante"))))
                if p.get("fase") == "eliminatorias":
                    rn = ronda_de.get(frozenset((p.get("local"), p.get("visitante"))))
                    if rn:
                        p["grupo"] = rn
                preds.append(p)
            preds += [r for r in ko_rows
                      if frozenset((r.get("local"), r.get("visitante"))) not in seen]
            upd.update({"bracket": bracket, "thirds": thirds, "predictions": preds})
        with _lock:
            STATE = {**STATE, **upd}
    except Exception:                                   # noqa: BLE001
        pass
    finally:
        _compute_lock.release()


# ---------------- pronósticos del usuario ----------------
def _pair_index(dmap):
    """Índice por par de equipos de un dict {fecha|local|visitante: valor}. Tolera el DESFASE DE
    FECHA entre la fila proyectada del cuadro (fecha UTC de ESPN) y la fila del dataset (fecha
    local de la sede): un octavo de las 00:00Z (p.ej. México-Inglaterra) cambia de fecha al migrar
    de ko_row a fila del dataset y el pick guardado quedaba huérfano -> 0 puntos en silencio."""
    out = {}
    for k, v in dmap.items():
        parts = k.split("|")
        if len(parts) == 3:
            out.setdefault(frozenset(parts[1:]), []).append((parts[0], parts[1], v))
    return out


def _get_tol(key, dmap, idx):
    """Valor para `key`: exacto, o mismo par de equipos con ±1 día de diferencia.
    Devuelve (valor, invertido): invertido=True si el local/visitante del guardado está al revés."""
    if key in dmap:
        return dmap[key], False
    parts = key.split("|")
    if len(parts) != 3:
        return None, False
    fecha, local = parts[0], parts[1]
    best = None
    for f2, lo2, v in idx.get(frozenset(parts[1:]), []):
        try:
            dd = abs((pd.Timestamp(fecha) - pd.Timestamp(f2)).days)
        except (ValueError, TypeError):
            continue
        if dd <= 1 and (best is None or dd < best[0]):
            best = (dd, v, lo2 != local)
    return (best[1], best[2]) if best else (None, False)


def overlay_picks(predictions):
    """Superpone pronósticos del usuario + resultados manuales; calcula SUS puntos y los
    que tendría siguiendo la recomendación del sistema (sin recalcular el modelo)."""
    picks = userpicks.load()
    pmap, excl = picks.get("pred", {}), set(picks.get("excl", []))
    manual = userpicks.load_results_manual()
    exclmap = {k: True for k in excl}
    pidx, midx, eidx = _pair_index(pmap), _pair_index(manual), _pair_index(exclmap)
    total = sistema = scored = 0
    out = []
    for p in predictions:
        q = dict(p)
        key = f"{p.get('fecha')}|{p.get('local')}|{p.get('visitante')}"
        q["key"] = key
        q["excluido"] = key in excl or _get_tol(key, exclmap, eidx)[0] is not None
        rl, rv = p.get("real_local"), p.get("real_visita")     # dataset (puede tener lag)
        e = ESPN.get(frozenset((p.get("local"), p.get("visitante"))))
        man, mflip = _get_tol(key, manual, midx)
        if man is not None:                                    # corrección MANUAL = autoritativa (override de ESPN)
            rl, rv = (man[1], man[0]) if mflip else (man[0], man[1])   # (p.ej. ESPN da 3-3 pero Polla Ya puntuó 3-2)
        elif e:                                                # si no, ESPN: más rápido + en vivo
            esh, esa = (e.get("home_score"), e.get("away_score")) if e.get("home") == p.get("local") \
                else (e.get("away_score"), e.get("home_score"))
            if e.get("state") == "post" and esh is not None:
                rl, rv = esh, esa                              # resultado FINAL de ESPN
            elif e.get("state") == "in":
                q["live"] = {"sh": esh, "sa": esa, "clock": e.get("clock"), "detail": e.get("detail")}
        if rl is not None:
            q["real_local"], q["real_visita"] = rl, rv
        if rl is not None and "pred_local" in p:
            q["puntos"] = g(rl, rv, p["pred_local"], p["pred_visitante"])   # puntos del SISTEMA
        mp, pflip = _get_tol(key, pmap, pidx)
        if mp:
            mh, ma = (mp["pa"], mp["ph"]) if pflip else (mp["ph"], mp["pa"])
            q["mi_local"], q["mi_visita"] = mh, ma
            if rl is not None:
                q["mis_puntos"] = g(rl, rv, mh, ma)
        if rl is not None and not q["excluido"] and "pred_local" in p:
            scored += 1
            total += q.get("mis_puntos", 0)
            sistema += q["puntos"]
        out.append(q)
    return out, {"total": total, "sistema": sistema, "partidos": scored}


# ---------------- rutas de datos ----------------
@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/api/state")
def api_state():
    preds, resumen = overlay_picks(STATE.get("predictions", []))
    state = {**STATE, "predictions": preds, "mi_resumen": resumen}
    if _GROUP_FX is not None:                # tablas al instante con ESPN (barato), sin esperar al compute
        try:
            state["standings"] = reports.current_standings(_augment_results(_GROUP_FX, use_manual=False))
        except Exception:                    # noqa: BLE001
            pass
    state["rivals"] = userpicks.load_rivals()
    return jsonify(state)


@app.post("/api/mypred")
def api_mypred():
    d = request.get_json(force=True, silent=True) or {}
    key = d.get("key")
    if not key:
        return jsonify({"error": "sin key"}), 400
    if d.get("clear"):
        userpicks.clear_pick(key)
    elif "exclude" in d:
        userpicks.toggle_excl(key)
    else:
        try:
            userpicks.set_pick(key, int(d["ph"]), int(d["pa"]))
        except (KeyError, ValueError, TypeError):
            return jsonify({"error": "datos inválidos"}), 400
    return jsonify({"ok": True})


@app.get("/api/status")
def api_status():
    return jsonify({k: STATE.get(k) for k in ("status", "updated", "n_market",
                                              "sim_conditioned", "model", "refresh_hours")})


@app.post("/api/refresh")
def api_refresh():
    # El refresco manual incluye TOTALES (línea de cierre + goles esperados) -> la jugada sharp.
    threading.Thread(target=refresh, args=(True,), daemon=True).start()
    return jsonify({"status": "refresco lanzado"})


@app.post("/api/fill_pending")
def api_fill_pending():
    """Rellena de una sola vez TODOS los partidos por jugar sin pronóstico con el marcador del
    sistema (no toca los que ya tienes ni los excluidos/ya jugados/en curso)."""
    preds, _ = overlay_picks(STATE.get("predictions", []))
    new = {}
    for q in preds:
        if "pred_local" not in q:
            continue
        if q.get("real_local") is not None or q.get("live") or q.get("congelado"):
            continue                                    # ya jugó / en curso / fijado
        if q.get("excluido") or q.get("mi_local") is not None:
            continue                                    # excluido o ya tiene tu pronóstico
        new[q["key"]] = (q["pred_local"], q["pred_visitante"])
    if new:
        userpicks.set_picks(new)
    return jsonify({"ok": True, "filled": len(new)})


@app.get("/api/rivals")
def api_rivals_get():
    return jsonify({"rivals": userpicks.load_rivals()})


@app.post("/api/rivals")
def api_rivals_set():
    d = request.get_json(force=True, silent=True) or {}
    rivals = d.get("rivals")
    if not isinstance(rivals, list):
        return jsonify({"error": "datos inválidos"}), 400
    clean = []
    for x in rivals[:30]:                               # tope sano
        try:
            clean.append({"name": str(x.get("name", ""))[:40], "points": int(x.get("points", 0))})
        except (TypeError, ValueError):
            continue
    userpicks.save_rivals(clean)
    return jsonify({"ok": True, "rivals": clean})


@app.get("/health")
def health():
    return Response("ok", mimetype="text/plain")


def _warmup():
    """Arranque: ESPN PRIMERO, luego el primer cómputo. Así el primer compute ya ve los
    partidos finalizados (señal ESPN) y los congela bien desde el inicio, sin depender de
    una carrera entre hilos. No bloquea el bind del puerto (corre en su propio hilo)."""
    refresh_espn(wide=True)        # amplio al arrancar: horarios de los próximos ~2 semanas
    refresh()


def start_background():
    from apscheduler.schedulers.background import BackgroundScheduler
    threading.Thread(target=_warmup, daemon=True).start()          # ESPN -> primer compute (en orden)
    sched = BackgroundScheduler(daemon=True)
    sched.add_job(refresh, "interval", hours=REFRESH_HOURS, id="refresh")
    sched.add_job(refresh_espn, "interval", minutes=3, id="espn")  # marcadores en vivo / resultados
    sched.add_job(lambda: refresh_espn(wide=True), "interval", hours=6, id="espn_wide")  # horarios futuros
    sched.add_job(prematch_refresh, "interval", minutes=15, id="prematch")  # línea de cierre T-15
    sched.start()


start_background()

if __name__ == "__main__":
    from waitress import serve
    port = int(os.environ.get("PORT", "8000"))
    print(f"Servidor en http://0.0.0.0:{port}  (refresco cada {REFRESH_HOURS} h)")
    serve(app, host="0.0.0.0", port=port)
