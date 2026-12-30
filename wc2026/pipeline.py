"""Orquestador del pipeline de predicción (Fase 1).

    pipe = Pipeline().build()
    pred = pipe.predict("Mexico", "South Africa", odds=(1.80, 3.60, 4.50))

`predict` devuelve el marcador óptimo (argmax E[puntos]), las probabilidades 1X2,
los marcadores más probables y la matriz completa.
"""
from __future__ import annotations
import datetime as dt
import numpy as np

from .data import load_results, merge_live_results
from .elo import compute_elo
from .model import fit_goal_model, dixon_coles_matrix
from .ml_model import fit_ml_model
from .hier_model import fit_hier_model
from .ensemble import EnsembleModel
from .market import implied_shin, log_pool, apply_market_to_matrix
from .calibration import Calibrator
from .decision import (best_prediction, ep_ranked, outcome_probs, top_scorelines,
                       robust_prediction, mode_prediction, knockout_prediction, expected_points,
                       extra_time_extend)

# Sedes anfitrionas (localía real dentro de un torneo mayormente neutral)
HOSTS = {"United States", "Mexico", "Canada"}

# Alias para reconciliar nombres entre fuentes y el dataset maestro
ALIASES = {
    "Czechia": "Czech Republic", "USA": "United States", "Türkiye": "Turkey",
    "Korea Republic": "South Korea", "IR Iran": "Iran", "China PR": "China",
    "Cabo Verde": "Cape Verde", "Côte d'Ivoire": "Ivory Coast",
}


class Pipeline:
    def __init__(self, today=None, w_model_market: float = 0.30):
        self.today = today or dt.date.today()      # fecha real (HOY/MAÑANA, filtro de día, ventana ESPN)
        self.w_model = w_model_market
        self.df = None
        self.ratings = None
        self.model = None
        self.fitres = None
        self.calibrator = None

    def build(self, force: bool = False, kind: str = "dc", data_max_age_hours: float = 12.0,
              live_results=None):
        """kind: 'dc' (Dixon-Coles anclado a Elo, default y mejor en backtest),
        'ml', 'hier' (bayesiano) o 'ensemble'. Ver backtest_models.py: ML/bayesiano/
        ensamble no mejoran al DC de forma significativa (resultado documentado).

        `data_max_age_hours`: auto-refresca el dataset (y recalcula Elo/modelo con los
        resultados nuevos) si el caché es más viejo que esto. Así el sistema se ajusta
        solo a medida que salen resultados de la fase de grupos.

        `live_results`: DataFrame de partidos YA jugados (de ESPN, al día) que el dataset martj42
        aún no trae — se fusionan ANTES de calcular Elo y ajustar el modelo, para que el sistema
        APRENDA de los resultados de ELIMINATORIAS al instante (martj42 llega ~1 día tarde y las
        rondas KO son día a día). Ver `data.merge_live_results` (dedup + guarda anti-fantasma)."""
        df = load_results(force=force, max_age_hours=data_max_age_hours)
        if live_results is not None:
            df = merge_live_results(df, live_results)
        df_elo, ratings = compute_elo(df)
        self.df, self.ratings = df_elo, ratings
        self.kind = kind
        dc, self.fitres = fit_goal_model(df_elo, self.today)
        if kind == "dc":
            self.model = dc
        elif kind == "ml":
            self.model = fit_ml_model(df_elo, self.today)
        elif kind == "hier":
            self.model = fit_hier_model(df_elo, self.today)
        else:
            self.model = EnsembleModel(
                [dc, fit_ml_model(df_elo, self.today), fit_hier_model(df_elo, self.today)],
                names=["DixonColes", "ML", "Hier"])
        self.calibrator = Calibrator.load()          # None si aún no se ha ajustado
        return self

    # --- resolución de nombres de equipo ---
    def resolve(self, team: str):
        if not isinstance(team, str) or not team:    # NaN/None (placeholder del dataset): no resoluble
            return None
        cands = [team, ALIASES.get(team)]
        cands += [k for k, v in ALIASES.items() if v == team]
        low = {k.lower(): k for k in self.ratings if isinstance(k, str)}
        for c in cands:
            if not c:
                continue
            if c in self.ratings:
                return c
            if c.lower() in low:
                return low[c.lower()]
        return None

    def rating(self, team: str):
        r = self.resolve(team)
        return self.ratings.get(r) if r else None

    def predict(self, home, away, home_field=None, odds=None, market_probs=None,
                lambda_mult=None, total_mu=None, margin_mu=None, maxg=10, swing=False,
                allow_draw=True, knockout=False):
        """Predice un partido.

        `odds`         = (cuota_local, cuota_empate, cuota_visita)  -> se quita el vig.
        `market_probs` = (pL, pE, pV) ya sin margen (p.ej. consenso de casas).
        `lambda_mult`  = (mult_local, mult_visita) por alineación/bajas (loop T-10).
        `total_mu`     = goles totales esperados por el mercado O/U -> ancla λ_local+λ_visita.
        `margin_mu`    = margen esperado (local-visita) del hándicap asiático -> mezcla λ_local−λ_visita
                         (70% mercado), mejora la diferencia de gol y los goles por equipo.
        `swing`        = si True, recomienda la MODA (marcador exacto más probable) en vez de la jugada
                         robusta — el "swing" de remontada para 1-2 partidos por jornada (perfil híbrido).
        Si se pasan odds y market_probs, manda `market_probs`.
        """
        rh, ra = self.rating(home), self.rating(away)
        if rh is None or ra is None:
            missing = ", ".join(t for t, r in [(home, rh), (away, ra)] if r is None)
            return {"home": home, "away": away, "error": f"equipo no encontrado: {missing}"}

        hc, ac = self.resolve(home), self.resolve(away)
        if home_field is None:
            home_field = 1.0 if hc in HOSTS else 0.0

        lh, la = self.model.lambdas_for(hc, ac, rh, ra, home_field)
        if lambda_mult is not None:                   # ajuste por alineación (T-10)
            lh, la = lh * lambda_mult[0], la * lambda_mult[1]
        if total_mu is not None and (lh + la) > 0:    # anclar goles totales al mercado O/U
            f = float(total_mu) / (lh + la)
            lh, la = lh * f, la * f
        if margin_mu is not None and (lh + la) > 0:   # anclar el MARGEN al hándicap (mezcla 70% mercado)
            tot = lh + la
            m_blend = self.w_model * (lh - la) + (1.0 - self.w_model) * float(margin_mu)
            m_blend = max(-0.98 * tot, min(0.98 * tot, m_blend))   # mantener λ ≥ ~0
            lh, la = (tot + m_blend) / 2.0, (tot - m_blend) / 2.0
        if lambda_mult is not None or total_mu is not None or margin_mu is not None:
            M = dixon_coles_matrix(lh, la, maxg=maxg)
        else:
            M = self.model.matrix_for(hc, ac, rh, ra, home_field, maxg)

        if self.calibrator is not None:              # calibración (modelo) antes de mezclar
            M = apply_market_to_matrix(M, self.calibrator.apply(outcome_probs(M)))

        p_mkt = None
        if market_probs is not None:
            p_mkt = np.asarray(market_probs, float)
            p_mkt = p_mkt / p_mkt.sum()
        elif odds is not None:
            p_mkt = implied_shin(odds)

        p_model = outcome_probs(M)                 # 1X2 del MODELO (antes del mercado)
        blended = False
        if p_mkt is not None:
            p_blend = log_pool(np.array(p_model), p_mkt, self.w_model)
            M = apply_market_to_matrix(M, p_blend)
            blended = True

        # ELIMINATORIAS: Polla Ya puntúa el marcador a 120' (prórroga incluida, SIN penales). El modelo
        # y el mercado (cuotas 1X2/totales) dan el marcador a 90'; aquí "alargamos" los empates a 90' con
        # los 30 min de prórroga -> menos empates puntuables y algo más de goles = cómo se puntúa el cruce.
        if knockout:
            M = extra_time_extend(M)

        rob = robust_prediction(M, allow_draw=allow_draw)   # jugada RECOMENDADA (anti-cero + empate suave)
        mode = mode_prediction(M)                  # moda = swing de remontada (busca el +10)
        ko_kind = None
        if knockout:                               # ELIMINATORIAS: swing decisivo salvo favorito muy claro
            (ph, pa), ko_kind = knockout_prediction(M)
        elif swing:                                # perfil swing: 1-2 swings por jornada (grupos)
            (ph, pa) = mode[0]
        else:
            (ph, pa) = rob["pred"]
        ep = expected_points(ph, pa, M)
        # transparencia: el argmax EP puro (sistema viejo) como alternativa visible
        alt = {"m": f"{rob['argmax'][0]}-{rob['argmax'][1]}", "ep": rob["argmax_ep"]}
        pH, pD, pA = outcome_probs(M)              # 1X2 COMBINADO (final)
        return {
            "home": home, "away": away,
            "elo_home": round(rh, 1), "elo_away": round(ra, 1),
            "home_field": home_field,
            "lambda_home": round(lh, 3), "lambda_away": round(la, 3),
            "p_home": round(pH, 3), "p_draw": round(pD, 3), "p_away": round(pA, 3),
            "p_model": [round(x, 3) for x in p_model],
            "p_market": ([round(float(x), 3) for x in p_mkt] if p_mkt is not None else None),
            "pred": (ph, pa), "EP": round(float(ep), 3), "alt": alt,
            "is_draw": (ko_kind == "empate") if knockout else rob["is_draw"],
            "swing": (ko_kind == "swing") if knockout else bool(swing),
            "ko_kind": ko_kind,
            "robust": rob["pred"], "robust_ep": rob["ep"], "p_zero": rob["p_zero"],
            "mode": mode[0], "mode_prob": round(float(mode[1]), 3),
            "mode_ep": round(float(expected_points(mode[0][0], mode[0][1], M)), 3),
            "argmax": rob["argmax"], "argmax_ep": rob["argmax_ep"],
            "top5": top_scorelines(M, 5),
            "blended_market": blended,
            "matrix": M,
        }
