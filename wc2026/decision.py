"""Capa de decisión — el corazón del sistema.

Rúbrica Polla Ya (máx 10 por partido):
  +5  ganador 1X2 correcto   (signo de la diferencia coincide)
  +2  goles del local correctos
  +2  goles del visitante correctos
  +1  diferencia de gol correcta

Dada una matriz de probabilidad P sobre marcadores, el argmax de PUNTOS ESPERADOS es:

    a* = argmax_(ph,pa)  E_{(ah,aa)~P}[ g((ah,aa), (ph,pa)) ]

que se descompone limpiamente gracias a la estructura de la rúbrica:

    E[puntos](ph,pa) = 5·P(región 1X2) + 2·P_H(ph) + 2·P_A(pa) + 1·P_D(ph-pa)

PERO maximizar E[puntos] en aislamiento es la función objetivo EQUIVOCADA para una polla
(comprobado con datos reales, jun-2026): el +5 del 1X2 pesa 5× cada +2, así que el argmax casi
NUNCA predice un empate (solo 6/56 escenarios de fase de grupos) y tiende a marcadores tipo
"favorito 2-0" — el peor compromiso: bajo techo (solo pega el marcador exacto) y máxima
probabilidad de sacar 0 (muere ante cualquier empate, ~25-28% de los partidos, y el "0" casi
nunca acierta porque casi todos marcan). En una jornada de 3 empates el sistema sacó 4 pts
mientras predecir 1-1 daba 26. Por eso la jugada recomendada usa una POLÍTICA ROBUSTA
(`robust_prediction`) que maximiza el ranking, no el EP propio:

  1. Penaliza la probabilidad de sacar 0 puntos  →  EP − risk_w·P(0 pts)  (cambia 2-0 por 1-0/2-1,
     gratis o positivo en EP, y baja el riesgo de cero).
  2. Preferencia de EMPATE en partidos parejos: si P(empate) ≥ draw_floor y el mejor empate está
     dentro de draw_bias EP del óptimo, predice el empate (captura el +5/+1 que hoy es upside cero).

`mode_prediction` (la moda, marcador exacto más probable) es la jugada de "swing" para 1-2 partidos
por jornada cuando se busca el +10 (perfil híbrido). `best_prediction` se conserva como el argmax EP
puro (transparencia / referencia).
"""
from __future__ import annotations
import numpy as np


def g(real_h, real_a, pred_h, pred_a):
    """Puntos de la rúbrica Polla Ya para un marcador real vs. predicho (máx 10).

    +5 ganador 1X2 (signo de la diferencia), +2 goles del local exactos, +2 goles del
    visitante exactos, +1 diferencia de gol exacta. Acertar el número exacto de goles de un
    equipo otorga +2 AUNQUE ese número sea 0 y AUNQUE falles el ganador — confirmado por el
    usuario en la app real de Polla Ya: predecir España 3-0 y que quede 0-0 da +2 por acertar
    el 0 de Cabo Verde (el visitante). NO condicionar este +2 a acertar el ganador."""
    pts = 0
    if np.sign(pred_h - pred_a) == np.sign(real_h - real_a):
        pts += 5                       # ganador 1X2
    if pred_h == real_h:
        pts += 2                       # goles del local
    if pred_a == real_a:
        pts += 2                       # goles del visitante
    if (pred_h - pred_a) == (real_h - real_a):
        pts += 1                       # diferencia de gol
    return pts


def outcome_probs(M):
    """(P(victoria local), P(empate), P(victoria visitante)) desde la matriz."""
    n = M.shape[0] - 1
    idx = np.arange(n + 1)
    d = idx[:, None] - idx[None, :]
    return float(M[d > 0].sum()), float(M[d == 0].sum()), float(M[d < 0].sum())


# --- Prórroga (eliminatorias) ---
# La prórroga son 30 min = 1/3 del tiempo reglamentario, así que sus tasas de gol son ~1/3 de las
# de 90' (coincide con el dato empírico: ~0.8 goles de prórroga vs ~2.6 a 90').
_ET_FRACTION = 1.0 / 3.0


def _poisson_pmf(lam, n):
    """Vector pmf de Poisson para k=0..n (sin depender de scipy)."""
    if lam <= 0:
        p = np.zeros(n + 1)
        p[0] = 1.0
        return p
    k = np.arange(n + 1)
    logfact = np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, n + 1)))))
    return np.exp(k * np.log(lam) - lam - logfact)


def extra_time_extend(M):
    """Convierte la matriz de marcador a 90' en la de 120' — cómo PUNTÚA Polla Ya en eliminatorias:
    el marcador tras la prórroga; los penales NO cuentan (un empate a 120' sigue siendo empate).

    Los marcadores NO-empate a 90' se quedan igual (el cruce se decidió en el tiempo reglamentario).
    Cada empate a 90' (k-k) se 'alarga' 30 min: se reparte sobre (k+a, k+b) con a,b goles de prórroga
    ~ Poisson(tasa·1/3). Eso ROMPE muchos empates (menos 1-1 puntuable) y sube algo los goles, que es
    como realmente se puntúa el cruce. El mercado (cuotas 1X2/totales) es a 90', por eso hay que extender."""
    n = M.shape[0] - 1
    idx = np.arange(n + 1)
    mu_h = float((idx[:, None] * M).sum())            # goles medios del local a 90'
    mu_a = float((idx[None, :] * M).sum())            # goles medios de la visita a 90'
    ph = _poisson_pmf(mu_h * _ET_FRACTION, n)         # goles de prórroga (local)
    pa = _poisson_pmf(mu_a * _ET_FRACTION, n)         # goles de prórroga (visita)
    out = M.copy()
    for k in range(n + 1):                            # cada empate a 90' se redistribuye por la prórroga
        mass = float(M[k, k])
        if mass <= 0:
            continue
        out[k, k] = 0.0
        lim = n + 1 - k                               # no salirse de la matriz (cap + renormaliza)
        for a in range(lim):
            out[k + a, k:k + lim] += mass * ph[a] * pa[:lim]
    s = out.sum()
    return out / s if s > 0 else out


def _decomposition(M):
    """Marginales y probabilidades de región necesarias para E[puntos]."""
    n = M.shape[0] - 1
    p_home = M.sum(axis=1)             # P(goles local = h)
    p_away = M.sum(axis=0)             # P(goles visitante = a)
    idx = np.arange(n + 1)
    dd = idx[:, None] - idx[None, :]
    diffs = {d: float(M[dd == d].sum()) for d in range(-n, n + 1)}
    pH, pD, pA = outcome_probs(M)
    return p_home, p_away, diffs, pH, pD, pA


def expected_points(ph, pa, M, _cache=None):
    """Puntos esperados de enviar (ph, pa) dada la matriz P."""
    if _cache is None:
        _cache = _decomposition(M)
    p_home, p_away, diffs, pH, pD, pA = _cache
    region = pH if ph > pa else (pD if ph == pa else pA)
    return 5 * region + 2 * p_home[ph] + 2 * p_away[pa] + 1 * diffs[ph - pa]


def ep_ranked(M, k=2):
    """Top-k marcadores por PUNTOS ESPERADOS (no por probabilidad). El 1º es la recomendación
    del sistema (argmax E[puntos], óptimo); el 2º+ son las mejores alternativas, para que el
    usuario decida arriesgar conscientemente en un partido puntual (transparencia)."""
    n = M.shape[0] - 1
    cache = _decomposition(M)
    flat = [((ph, pa), expected_points(ph, pa, M, cache))
            for ph in range(n + 1) for pa in range(n + 1)]
    flat.sort(key=lambda x: -x[1])
    return flat[:k]


def best_prediction(M):
    """Devuelve ((ph, pa), E[puntos]) que maximiza los puntos esperados (argmax)."""
    return ep_ranked(M, 1)[0]


def top_scorelines(M, k=5):
    """Los k marcadores individualmente más probables (la 'moda' y vecinos)."""
    n = M.shape[0] - 1
    flat = [((i, j), float(M[i, j])) for i in range(n + 1) for j in range(n + 1)]
    flat.sort(key=lambda x: -x[1])
    return flat[:k]


def p_zero(M, ph, pa):
    """Probabilidad de que el pronóstico (ph,pa) saque 0 puntos bajo la matriz P.

    P0 = Σ_{(ah,aa)} P(ah,aa)·[g((ah,aa),(ph,pa)) == 0]. Es la métrica que más nos hundió:
    el "favorito 2-0" tiene la P0 más alta de los marcadores decisivos."""
    n = M.shape[0] - 1
    s = 0.0
    for ah in range(n + 1):
        for aa in range(n + 1):
            m = M[ah, aa]
            if m > 0 and g(ah, aa, ph, pa) == 0:
                s += m
    return float(s)


def mode_prediction(M):
    """La 'moda': el marcador exacto más probable. Es la jugada de SWING (busca el +10) para
    los 1-2 partidos por jornada con la distribución más concentrada (perfil híbrido)."""
    return top_scorelines(M, 1)[0]


def decisive_mode(M):
    """El marcador NO-empate más probable. En eliminatorias evita el sesgo al 1-1: la moda de un
    cruce parejo en cancha neutral suele ser el empate (consenso de la manada); este la fuerza a
    comprometerse con un ganador (1-0/2-1 hacia el favorito)."""
    n = M.shape[0] - 1
    best, bp = None, -1.0
    for i in range(n + 1):
        for j in range(n + 1):
            if i != j and M[i, j] > bp:
                bp, best = float(M[i, j]), (i, j)
    return best, bp


def knockout_prediction(M, muy_claro=0.68, draw_margin=0.03):
    """Política de ELIMINATORIAS (estrategia del usuario, jun-2026, AJUSTADA). NO invalida el 1-1:
    predice el marcador más probable (la moda), pero corrige el SESGO de predecirlo de más.
      • Favorito MUY claro (P(gana favorito) ≥ `muy_claro`) → robusto (no malgastar varianza).
      • La moda es un empate y DOMINA claramente (muy cantado: P(empate) − P(mejor decisivo) ≥
        `draw_margin`) → se RESPETA el empate.
      • La moda es un empate pero gana por un pelo (distribución plana = el sesgo) → marcador
        decisivo (se compromete con el favorito y se diferencia del 1-1 de consenso).
      • La moda ya es decisiva → se usa tal cual.
    Devuelve (pred, tipo: 'robusto'|'empate'|'swing'). La matriz M que entra YA es la de 120' (el
    pipeline aplica `extra_time_extend` en eliminatorias), así que el empate aquí es el empate PUNTUABLE
    tras la prórroga (penales aparte). Por eso no se prohíbe el 1-1: un 1-1 a 120' es un marcador válido."""
    pH, _pD, pA = outcome_probs(M)
    if max(pH, pA) >= muy_claro:
        return robust_prediction(M, allow_draw=False)["pred"], "robusto"
    mode = top_scorelines(M, 1)[0][0]
    if mode[0] == mode[1]:                              # la moda es un empate
        dec, p_dec = decisive_mode(M)
        if float(M[mode[0], mode[1]]) - p_dec < draw_margin:
            return dec, "swing"                        # plano -> decisivo (corrige el exceso de 1-1)
        return mode, "empate"                          # empate muy cantado -> se respeta
    return mode, "swing"                               # moda ya decisiva


def robust_prediction(M, risk_w=0.7, draw_floor=0.30, draw_bias=0.4, topk=24, allow_draw=True):
    """Jugada RECOMENDADA (perfil "modo ganar"): maximiza la PROBABILIDAD de quedar 1º, no el
    EP en aislamiento ni la protección del puesto (ver docstring del módulo).

    Validado con Monte Carlo (jun-2026): para ganar desde atrás conviene EP alto + diferenciación;
    una preferencia de empate fuerte te ata al 1-1 del consenso (correlación ~1 con el líder → no
    se cierra el gap). Dos palancas:
      • `risk_w`     penaliza P(0 pts): saca del "favorito 2-0" hacia 1-0/2-1 (guardarraíl anti-cero,
                     bueno para CUALQUIER meta; NO desactivar).
      • `draw_bias`  preferencia de empate, AHORA SUAVE (0.4): solo predice empate cuando es casi
                     el óptimo de EP y muy probable (P(empate) ≥ `draw_floor`). Así no copia el 1-1
                     de la manada. `allow_draw=False` la apaga del todo (p.ej. en eliminatorias,
                     donde el empate de 90' no rinde como en fase de grupos).

    Devuelve un dict: pred, ep, is_draw, p_zero, y la referencia argmax (EP puro) para transparencia."""
    n = M.shape[0] - 1
    cache = _decomposition(M)
    pD = cache[4]

    def adj(s):                                   # objetivo robusto: EP penalizado por riesgo de cero
        return expected_points(s[0], s[1], M, cache) - risk_w * p_zero(M, s[0], s[1])

    cand = [s for s, _ in ep_ranked(M, topk)]     # candidatos por EP (suficiente para el óptimo robusto)
    base = max(cand, key=adj)
    ep_base = expected_points(base[0], base[1], M, cache)

    draws = [(d, d) for d in range(n + 1)]
    best_draw = max(draws, key=adj)               # mejor empate por el mismo objetivo robusto
    ep_draw = expected_points(best_draw[0], best_draw[1], M, cache)

    is_draw = bool(allow_draw and pD >= draw_floor and ep_draw >= ep_base - draw_bias)
    pick = best_draw if is_draw else base
    argmax = ep_ranked(M, 1)[0]
    return {
        "pred": pick,
        "ep": round(expected_points(pick[0], pick[1], M, cache), 3),
        "is_draw": is_draw,
        "p_zero": round(p_zero(M, pick[0], pick[1]), 3),
        "argmax": argmax[0], "argmax_ep": round(float(argmax[1]), 3),
    }
