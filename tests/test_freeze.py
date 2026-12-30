"""Prueba del congelado de predicciones (bug: marcador de partido finalizado derivaba).

Reproduce el escenario real: Haití-Escocia terminó 0-1, el sistema lo predijo 0-1; un
refresco con TOTALES movía la recomendación a 0-2. Tras el fix, una vez arrancado el
partido la predicción queda FIJA a la última foto pre-pitazo y no cambia.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wc2026 import freeze


def _row(pred_local, pred_visitante, **extra):
    r = {"fecha": "2026-06-13", "local": "Haiti", "visitante": "Scotland",
         "kickoff": "2026-06-13T18:00:00Z",
         "pred_local": pred_local, "pred_visitante": pred_visitante,
         "p_local": 0.21, "p_empate": 0.30, "p_visita": 0.49,
         "EP": 6.98, "mercado": True, "alineacion": False,
         "p_model": [0.21, 0.30, 0.49], "p_market": [0.0, 0.02, 0.98],
         "lambda_local": 0.862, "lambda_visita": 1.10,
         "elo_local": 1716.0, "elo_visita": 1852.0,
         "top5": [{"m": "0-1", "p": 0.25}, {"m": "0-2", "p": 0.20}]}
    r.update(extra)
    return r


def main():
    tmp = tempfile.mkdtemp()
    freeze.STORE = os.path.join(tmp, "frozen.json")
    k = "2026-06-13|Haiti|Scotland"

    # --- Ronda 1: partido AÚN por jugarse -> se guarda la foto pre-pitazo (0-1) ---
    rows = [_row(0, 1)]
    freeze.apply(rows, started_keys=set())          # no arrancado
    assert os.path.exists(freeze.STORE), "debió guardar la foto"
    snap = json.load(open(freeze.STORE, encoding="utf-8"))[k]
    assert (snap["pred_local"], snap["pred_visitante"]) == (0, 1), snap
    assert rows[0].get("congelado") is not True, "no debe marcar congelado si no arrancó"

    # --- Ronda 2: el partido YA arrancó y un refresco con totales lo predice 0-2 (drift) ---
    drift = [_row(0, 2, EP=7.0, lambda_visita=1.42,
                  top5=[{"m": "0-1", "p": 0.25}, {"m": "0-2", "p": 0.20}])]
    out, restored = freeze.apply(drift, started_keys={k})   # arrancado -> restaurar
    assert restored == 1, restored
    assert (out[0]["pred_local"], out[0]["pred_visitante"]) == (0, 1), \
        f"la predicción derivó a {out[0]['pred_local']}-{out[0]['pred_visitante']} (debió quedar 0-1)"
    assert out[0]["congelado"] is True
    assert out[0]["lambda_visita"] == 1.10, "también deben restaurarse λ/EP/top5 (panel consistente)"
    assert out[0]["EP"] == 6.98
    print("OK 1: partido arrancado NO deriva - queda fijo en 0-1 (con lambda/EP/top5 consistentes)")

    # --- Ronda 3: refrescar de nuevo NO debe re-derivar ni re-guardar otra cosa ---
    drift2 = [_row(0, 3)]
    out2, restored2 = freeze.apply(drift2, started_keys={k})
    assert (out2[0]["pred_local"], out2[0]["pred_visitante"]) == (0, 1), out2[0]
    print("OK 2: refrescos repetidos siguen devolviendo la foto fijada")

    # --- Congelado de un partido legado (ya jugado, sin foto previa) -> fija una sola vez ---
    freeze.STORE = os.path.join(tmp, "frozen2.json")
    legacy = [_row(0, 1)]
    out3, restored3 = freeze.apply(legacy, started_keys={k})
    assert restored3 == 0, "no había foto: cuenta como congelado-nuevo, no restaurado"
    assert out3[0]["congelado"] is True
    snap2 = json.load(open(freeze.STORE, encoding="utf-8"))[k]
    assert (snap2["pred_local"], snap2["pred_visitante"]) == (0, 1)
    # y a partir de aquí ya está fijo
    out4, restored4 = freeze.apply([_row(0, 2)], started_keys={k})
    assert (out4[0]["pred_local"], out4[0]["pred_visitante"]) == (0, 1)
    assert restored4 == 1
    print("OK 3: partido legado (sin foto) se fija una vez y luego ya no cambia")

    # --- Fix 2: p_market=None en la foto debe RESTAURARSE (no dejar el valor vivo) ---
    freeze.STORE = os.path.join(tmp, "frozen3.json")
    pre = [_row(0, 1, p_market=None, mercado=False)]     # foto pre-pitazo sin cuotas
    freeze.apply(pre, started_keys=set())
    live = [_row(0, 1, p_market=[0.0, 0.02, 0.98], mercado=True)]   # recompute post-pitazo con cuotas
    out5, _ = freeze.apply(live, started_keys={k})
    assert out5[0]["p_market"] is None, f"p_market debió restaurarse a None, quedó {out5[0]['p_market']}"
    assert out5[0]["mercado"] is False, "mercado y p_market deben quedar consistentes en el panel"
    print("OK 4: p_market=None se restaura (panel 'de donde sale' consistente)")

    # --- Fix 4: store con forma rara / entrada corrupta no debe tumbar el refresco ---
    freeze.STORE = os.path.join(tmp, "frozen4.json")
    with open(freeze.STORE, "w", encoding="utf-8") as f:
        f.write("[1, 2, 3]")                              # JSON valido pero NO es un dict
    assert freeze.load() == {}, "load() debe ignorar un JSON con forma rara"
    out6, _ = freeze.apply([_row(0, 1)], started_keys={k})   # no debe lanzar
    assert (out6[0]["pred_local"], out6[0]["pred_visitante"]) == (0, 1)
    # entrada por-partido corrupta (string en vez de dict)
    with open(freeze.STORE, "w", encoding="utf-8") as f:
        json.dump({k: "corrupto"}, f)
    out7, _ = freeze.apply([_row(0, 2)], started_keys={k})   # re-congela en vez de crashear
    assert out7[0].get("congelado") is True
    print("OK 5: store corrupto se auto-sana sin tumbar el refresco")

    print("\nTODAS LAS PRUEBAS DE CONGELADO PASARON")


if __name__ == "__main__":
    main()
