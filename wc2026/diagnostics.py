"""Diagnóstico adaptativo: cómo le va al sistema con los resultados REALES que van saliendo,
y qué ajustar en consecuencia. La idea: en vez de un plan fijo, proponer mejoras según los datos.

Uso vía `python wc.py diagnostico`.
"""
from __future__ import annotations
import datetime as dt

import numpy as np

from .pipeline import Pipeline
from . import reports, espn, userpicks
from .decision import g, best_prediction, outcome_probs


def _rps(pH, pD, pA, rh, ra):
    probs = np.array([pH, pD, pA])
    o = 0 if rh > ra else (1 if rh == ra else 2)
    obs = np.zeros(3); obs[o] = 1
    return float(np.sum((np.cumsum(probs) - np.cumsum(obs)) ** 2) / 2.0)


def collect_results(pipe):
    """Resultados reales (dataset + ESPN) de partidos del Mundial ya jugados."""
    fx = reports.load_wc_fixtures()
    out = {}
    for r in fx[fx["home_score"].notna()].itertuples(index=False):
        out[(r.home_team, r.away_team)] = (int(r.home_score), int(r.away_score))
    dates = [(pipe.today + dt.timedelta(days=k)).strftime("%Y%m%d") for k in range(-7, 1)]
    for e in espn.fetch_scoreboard(dates):
        if e["state"] == "post" and e["home_score"] is not None:
            if pipe.rating(e["home"]) and pipe.rating(e["away"]):
                out[(e["home"], e["away"])] = (e["home_score"], e["away_score"])
    return out


def report():
    pipe = Pipeline().build()
    results = collect_results(pipe)
    picks = userpicks.load()
    pmap, excl = picks.get("pred", {}), set(picks.get("excl", []))

    sys_pts = user_pts = exact = ok = rps_sum = 0.0
    n = 0
    lines = []
    for (h, a), (rh, ra) in sorted(results.items()):
        hc, ac = pipe.resolve(h), pipe.resolve(a)
        if not hc or not ac:
            continue
        hf = 1.0 if hc in ("United States", "Mexico", "Canada") else 0.0
        M = pipe.model.matrix_for(hc, ac, pipe.rating(h), pipe.rating(a), hf)
        (ph, pa), _ = best_prediction(M)
        sp = g(rh, ra, ph, pa)
        sys_pts += sp
        exact += int(ph == rh and pa == ra)
        ok += int(np.sign(ph - pa) == np.sign(rh - ra))
        rps_sum += _rps(*outcome_probs(M), rh, ra)
        n += 1
        key = f"{None}|{h}|{a}"  # las claves de picks llevan fecha; se busca por nombres abajo
        up = next((v for k, v in pmap.items() if k.endswith(f"|{h}|{a}")), None)
        if up:
            user_pts += g(rh, ra, up["ph"], up["pa"])
        lines.append(f"  {h} {rh}-{ra} {a}: sistema {ph}-{pa} (+{sp})")

    print("=" * 60)
    print(f"DIAGNÓSTICO ADAPTATIVO — {n} partidos jugados")
    print("=" * 60)
    for ln in lines:
        print(ln)
    if not n:
        print("Aún no hay resultados.")
        return
    print(f"\nRendimiento del SISTEMA (sobre lo jugado):")
    print(f"  Puntos: {sys_pts:.0f} ({sys_pts/n:.2f}/partido)")
    print(f"  Marcador exacto: {100*exact/n:.0f}%   Acierto 1X2: {100*ok/n:.0f}%   RPS: {rps_sum/n:.3f}")
    print(f"  Tus puntos reales (de tus picks): {user_pts:.0f}")

    print("\nQUÉ AJUSTAR (según cómo van los datos):")
    recs = []
    if rps_sum / n > 0.21:
        recs.append("• RPS alto: el modelo va flojo en estos partidos → asegúrate de refrescar con "
                    "mercado cerca del pitazo (botón Refrescar) y de usar totales.")
    if 100 * exact / n < 8:
        recs.append("• Marcador exacto bajo: integra el mercado de TOTALES en cada refresco manual "
                    "(ya implementado) para anclar mejor los goles por equipo.")
    if sys_pts > user_pts:
        recs.append(f"• El sistema te supera por {sys_pts-user_pts:.0f} pts → teclea el marcador "
                    "'SISTEMA' (verde) en Polla Ya en vez de tu corazonada.")
    if n >= 32:
        recs.append("• Ya hay ~fase de grupos completa: re-corre `wc.py calibrate` y `wc.py compare` "
                    "para recalibrar con datos del propio Mundial (temperatura/Platt, no isotónica).")
    if n >= 16:
        recs.append("• Suficientes partidos: revisa si el peso modelo/mercado (0.30) sigue razonable; "
                    "NO lo sobre-optimices (con <100 partidos es ruido), pero si el sistema pierde "
                    "consistentemente vs el mercado, sube el peso de mercado.")
    if not recs:
        recs.append("• Todo en rango esperado. Mantén la disciplina: refresca a T-10 y teclea el marcador del sistema.")
    for r in recs:
        print(r)
    print("=" * 60)
