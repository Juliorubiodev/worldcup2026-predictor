"""wc.py — comando único del sistema (reemplaza los 7 scripts sueltos).

  python wc.py predict            hoja de pronósticos de los próximos partidos
  python wc.py predict --date 2026-06-18      una fecha   (--all = todo el torneo)
  python wc.py sim [--n 20000]    simulación del torneo (avance/título)
  python wc.py backtest           backtest honesto (capa de decisión vs moda)
  python wc.py compare            compara Dixon-Coles vs ML vs bayesiano vs ensamble
  python wc.py calibrate          ajusta/selecciona la calibración
  python wc.py serve              levanta el dashboard web (lo mismo que server.py)

Sin argumentos = predict de hoy + mañana.
"""
from __future__ import annotations
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _print_preds(rows):
    hdr = f"{'Fecha':<11}{'Partido':<40}{'Pred':>6}{'1X2 (L/E/V)':>20}{'EP':>6}{'Mkt':>5}{'Alin':>6}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        if "error" in r:
            print(f"{r['fecha']:<11}{r['local']+' vs '+r['visitante']:<40} {r['error']}")
            continue
        prob = f"{r['p_local']:.2f}/{r['p_empate']:.2f}/{r['p_visita']:.2f}"
        line = (f"{r['fecha']:<11}{r['local']+' vs '+r['visitante']:<40}"
                f"{str(r['pred_local'])+'-'+str(r['pred_visitante']):>6}{prob:>20}"
                f"{r['EP']:>6.2f}{('sí' if r['mercado'] else '-'):>5}{('sí' if r['alineacion'] else '-'):>6}")
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode())


def cmd_predict(args):
    from wc2026.pipeline import Pipeline
    from wc2026 import reports, lineups
    pipe = Pipeline().build()
    fx = reports.load_wc_fixtures()
    unplayed = fx[fx["home_score"].isna()].sort_values("date")
    if args.date:
        sel = unplayed[unplayed["date"] == pd.Timestamp(args.date)]
    elif args.all:
        sel = unplayed
    else:
        today = pd.Timestamp(pipe.today)
        sel = unplayed[(unplayed["date"] >= today) &
                       (unplayed["date"] <= today + pd.Timedelta(days=args.days))]
    lookup = {} if args.no_odds else reports.build_odds_lookup(pipe)
    rows = reports.predict_fixtures(pipe, sel, lookup, lineups.load_adjustments())
    print(f"\n{len(rows)} partidos:\n")
    _print_preds(rows)
    out = os.path.join(os.path.dirname(__file__), "data", "pronosticos.csv")
    pd.DataFrame([r for r in rows if "error" not in r]).to_csv(out, index=False, encoding="utf-8")
    print(f"\nGuardado en {out}")


def cmd_sim(args):
    from wc2026.pipeline import Pipeline
    from wc2026 import reports
    from wc2026.monte_carlo import TournamentSimulator
    pipe = Pipeline().build()
    sim = TournamentSimulator(pipe, reports.load_wc_fixtures())
    res = sim.run(n=args.n)
    print(f"(condicionado en {sim.played} resultados reales)\n")
    show = res.head(20).copy()
    for c in ["P_avance", "P_gana_grupo", "P_semis", "P_final", "P_titulo"]:
        show[c] = (show[c] * 100).round(1)
    try:
        print(show.to_string(index=False))
    except UnicodeEncodeError:
        print(show.to_string(index=False).encode("ascii", "replace").decode())
    res.to_csv(os.path.join(os.path.dirname(__file__), "data", "simulacion_torneo.csv"),
               index=False, encoding="utf-8")


def cmd_backtest(args):
    from wc2026.validation import walk_forward
    walk_forward()


def cmd_compare(args):
    from wc2026.validation import compare_models
    compare_models()


def cmd_calibrate(args):
    from wc2026.validation import run_calibration
    run_calibration()


def cmd_serve(args):
    import server
    from waitress import serve
    port = int(os.environ.get("PORT", "8000"))
    print(f"Dashboard en http://0.0.0.0:{port}")
    serve(server.app, host="0.0.0.0", port=port)


def cmd_diag(args):
    from wc2026.diagnostics import report
    report()


def main():
    p = argparse.ArgumentParser(description="Sistema de predicción Mundial 2026 (Polla Ya)")
    sub = p.add_subparsers(dest="cmd")
    pp = sub.add_parser("predict", help="hoja de pronósticos")
    pp.add_argument("--date"); pp.add_argument("--all", action="store_true")
    pp.add_argument("--days", type=int, default=1); pp.add_argument("--no-odds", action="store_true")
    ps = sub.add_parser("sim", help="simulación del torneo"); ps.add_argument("--n", type=int, default=20000)
    sub.add_parser("backtest", help="backtest honesto")
    sub.add_parser("compare", help="comparar modelos")
    sub.add_parser("calibrate", help="calibración")
    sub.add_parser("diagnostico", help="diagnóstico adaptativo según resultados")
    sub.add_parser("serve", help="dashboard web")
    args = p.parse_args()
    cmd = args.cmd or "predict"
    if cmd == "predict" and not hasattr(args, "date"):     # default sin args
        args = p.parse_args(["predict"])
    {"predict": cmd_predict, "sim": cmd_sim, "backtest": cmd_backtest,
     "compare": cmd_compare, "calibrate": cmd_calibrate, "diagnostico": cmd_diag,
     "serve": cmd_serve}[cmd](args)


if __name__ == "__main__":
    main()
