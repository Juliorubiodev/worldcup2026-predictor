"""Tests de la capa de decisión y la rúbrica.

Incluye validación contra resultados REALES del usuario en Polla Ya (jornada 1),
que dieron 12 puntos en 4 partidos — confirma que `g` modela la rúbrica exacta.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wc2026.decision import (g, best_prediction, expected_points, outcome_probs,  # noqa: E402
                             robust_prediction, mode_prediction, p_zero,
                             extra_time_extend, knockout_prediction)
from wc2026.model import GoalModel, dixon_coles_matrix  # noqa: E402


def _egoles(X):
    n = X.shape[0] - 1
    idx = np.arange(n + 1)
    return float((idx[:, None] * X).sum() + (idx[None, :] * X).sum())


def test_rubrica_marcador_exacto():
    assert g(2, 1, 2, 1) == 10            # exacto -> máximo
    assert g(0, 0, 0, 0) == 10


def test_rubrica_resultados_reales_usuario():
    # Corea 2-1 Chequia: predijo 2-1 -> exacto
    assert g(2, 1, 2, 1) == 10
    # Canadá 1-1 Bosnia: predijo 3-0 -> falla todo
    assert g(1, 1, 3, 0) == 0
    # Catar 1-1 Suiza: predijo 0-2 (Suiza gana) -> falla todo
    assert g(1, 1, 0, 2) == 0
    # USA 4-1 Paraguay: predijo 1-1 -> acierta solo el 1 del visitante = 2
    assert g(4, 1, 1, 1) == 2
    total = g(2, 1, 2, 1) + g(1, 1, 3, 0) + g(1, 1, 0, 2) + g(4, 1, 1, 1)
    assert total == 12                    # coincide con el puntaje real


def test_rubrica_cero_goles():
    # Confirmado en la app real: acertar el nº exacto de goles de un equipo da +2 AUNQUE
    # sea 0 y AUNQUE falles el ganador.
    assert g(0, 0, 3, 0) == 2          # España 3-0 que quedó 0-0: +2 por acertar el 0 del visitante (Cabo Verde)
    assert g(0, 0, 0, 2) == 2          # mismo caso por el otro lado
    assert g(0, 1, 0, 1) == 10         # 0-1 exacto (Haití)
    assert g(1, 0, 2, 0) == 7          # ganador + 0 del visitante: 5 + 2
    assert g(0, 0, 0, 0) == 10         # empate 0-0 exacto


def test_rubrica_componentes():
    # acertar solo la diferencia (sin marcador) -> ganador(5) + diferencia(1) = 6
    assert g(3, 2, 2, 1) == 6
    # acertar solo goles del local -> 2
    assert g(1, 3, 1, 0) == 2


def test_decision_no_es_la_moda():
    """La jugada óptima puede diferir del marcador más probable (la moda)."""
    m = GoalModel(b0=0.1, b_rd=0.6, b_home=0.25)
    lh, la = m.lambdas(1700, 1500, home_field=1.0)   # local favorito
    M = m.score_matrix(lh, la)
    (ph, pa), ep = best_prediction(M)
    pH, pD, pA = outcome_probs(M)
    assert pH > pD and pH > pA            # local favorito
    assert ph > pa                        # la predicción respeta el favoritismo
    assert ep > 0


def test_expected_points_consistente():
    m = GoalModel(b0=0.0, b_rd=0.5, b_home=0.2)
    M = m.score_matrix(*m.lambdas(1600, 1500, 0.0))
    (best, ep_best) = best_prediction(M)
    # ningún otro marcador supera al óptimo
    worse = expected_points(5, 5, M)
    assert ep_best >= worse


def test_robust_captura_empate_en_partido_parejo():
    """En un partido parejo/bajo marcaje la jugada robusta predice EMPATE (el argmax puro no)."""
    M = dixon_coles_matrix(1.1, 1.0)
    r = robust_prediction(M)
    assert r["is_draw"] is True
    assert r["pred"][0] == r["pred"][1]            # es un empate
    # el argmax EP puro casi nunca es empate (sesgo del +5): aquí difiere de la jugada robusta
    assert best_prediction(M)[0][0] != best_prediction(M)[0][1] or r["pred"] == best_prediction(M)[0]


def test_robust_mantiene_decisivo_con_favorito_claro():
    """Con un favorito claro NO se fuerza el empate; se mantiene un marcador decisivo."""
    M = dixon_coles_matrix(2.2, 0.6)
    r = robust_prediction(M)
    assert r["is_draw"] is False
    assert r["pred"][0] != r["pred"][1]


def test_robust_baja_riesgo_de_cero():
    """Cuando la jugada robusta NO es empate, nunca tiene más riesgo de 0 que el argmax puro
    (la penalización P0 saca al sistema del 2-0 hacia 1-0/2-1). Si es empate, el +P0 es un trade
    deliberado por el upside del empate, así que solo se exige la cota [0,1]."""
    for lh, la in [(1.4, 0.9), (1.9, 0.8), (1.2, 1.1), (0.66, 1.85)]:
        M = dixon_coles_matrix(lh, la)
        r = robust_prediction(M)
        assert 0.0 <= r["p_zero"] <= 1.0
        if not r["is_draw"]:
            am = best_prediction(M)[0]
            assert p_zero(M, *r["pred"]) <= p_zero(M, *am) + 1e-9


def test_modo_ganar_no_copia_el_empate_de_consenso():
    """Perfil "modo ganar": en un partido con FAVORITO claro (Bélgica λ 1.42/0.87) NO se predice el
    1-1 de consenso (eso te ata a la manada y no cierra el gap), sino un decisivo que diverge. Es el
    trade consciente: menos en una jornada de puros empates, pero maximiza P(quedar 1º)."""
    M = dixon_coles_matrix(1.417, 0.867)
    r = robust_prediction(M)
    assert r["is_draw"] is False
    assert r["pred"][0] != r["pred"][1]             # decisivo, no el empate de consenso


def test_robust_allow_draw_false_apaga_empates():
    """En eliminatorias (allow_draw=False) no se fuerza empate ni en partidos muy parejos."""
    M = dixon_coles_matrix(1.0, 1.0)                 # parejísimo: con allow_draw=True sería empate
    assert robust_prediction(M, allow_draw=True)["is_draw"] is True
    assert robust_prediction(M, allow_draw=False)["is_draw"] is False


def test_mode_es_el_marcador_mas_probable():
    M = dixon_coles_matrix(1.5, 1.0)
    (ph, pa), pr = mode_prediction(M)
    assert M[ph, pa] == M.max()                      # la moda es la celda de mayor probabilidad


def test_prorroga_conserva_masa():
    """La matriz a 120' sigue siendo una distribución de probabilidad (suma 1)."""
    for lh, la in [(1.2, 1.1), (1.0, 1.0), (2.2, 0.6)]:
        out = extra_time_extend(dixon_coles_matrix(lh, la))
        assert abs(out.sum() - 1.0) < 1e-9


def test_prorroga_reduce_empates():
    """La prórroga rompe empates: P(empate) a 120' SIEMPRE < P(empate) a 90'."""
    for lh, la in [(1.2, 1.1), (1.0, 1.0), (1.6, 0.9), (2.2, 0.6)]:
        M = dixon_coles_matrix(lh, la)
        assert outcome_probs(extra_time_extend(M))[1] < outcome_probs(M)[1]


def test_prorroga_no_reduce_decisivos():
    """Un marcador NO-empate a 90' conserva (o aumenta) su masa: ese cruce se decidió en el
    reglamentario y además recibe los empates a 90' que la prórroga rompió hacia él."""
    M = dixon_coles_matrix(1.3, 1.0)
    out = extra_time_extend(M)
    n = M.shape[0] - 1
    for i in range(n + 1):
        for j in range(n + 1):
            if i != j:
                assert out[i, j] >= M[i, j] - 1e-12


def test_prorroga_sube_goles():
    """Alargar los empates con 30 min de prórroga sube los goles esperados del cruce."""
    M = dixon_coles_matrix(1.2, 1.1)
    assert _egoles(extra_time_extend(M)) > _egoles(M)


def test_prorroga_rompe_el_empate_de_consenso():
    """Caso del usuario (regla de Polla Ya): un cruce parejísimo cuya jugada KO a 90' sería un
    EMPATE deja de serlo al puntuar a 120' (prórroga) — menos 1-1 perezosos."""
    M = dixon_coles_matrix(1.0, 1.0)                  # parejísimo
    _, kind90 = knockout_prediction(M)
    pred120, kind120 = knockout_prediction(extra_time_extend(M))
    assert kind90 == "empate"                         # a 90' la política respeta el 1-1
    assert kind120 != "empate" and pred120[0] != pred120[1]   # a 120' se compromete con un decisivo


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
