"""Congela la predicción del sistema cuando el partido arranca.

Un partido que YA EMPEZÓ (o terminó) no debe re-predecirse: no se predice el pasado.
La recomendación del sistema se FIJA a la última calculada *antes* del pitazo y deja de
cambiar, aunque después lleguen cuotas/totales nuevos. Esto:

  1. Es lo correcto: la predicción de un partido es la que hiciste a tiempo, no una que
     "mejora" después de ver (parte de) el resultado.
  2. Elimina la inestabilidad que veías: un partido finalizado que sigue dentro de la
     ventana de eventos de The Odds API recibía `total_mu` y su marcador óptimo derivaba
     (0-1 -> 0-2). Refrescar de nuevo lo sacaba de la ventana y "se arreglaba". Ahora ya
     no: una vez arrancado, la foto queda fija.

Mecánica: mientras el partido está por jugarse, cada cómputo guarda una "foto" de su
predicción (la más reciente = la línea de cierre). Cuando arranca, se deja de actualizar
y se restaura siempre esa última foto pre-pitazo.
"""
from __future__ import annotations

import json
import os
import threading

from .data import DATA_DIR

STORE = os.path.join(DATA_DIR, "predicciones_congeladas.json")
_LOCK = threading.Lock()        # serializa load-modify-save (refresco manual vs. programado)

# Campos de la PREDICCIÓN DEL SISTEMA que se congelan (no resultados reales ni identidad).
FROZEN_FIELDS = (
    "pred_local", "pred_visitante",
    "p_local", "p_empate", "p_visita",
    "EP", "mercado", "alineacion",
    "p_model", "p_market",
    "lambda_local", "lambda_visita",
    "elo_local", "elo_visita",
    "top5",
)


def key_of(row):
    return f"{row.get('fecha')}|{row.get('local')}|{row.get('visitante')}"


def load():
    try:
        with open(STORE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}      # archivo con forma rara -> arranca limpio
    except (OSError, ValueError):
        return {}


def save(store):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = STORE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, default=float)
    os.replace(tmp, STORE)        # escritura atómica


def _snapshot(row):
    snap = {field: row.get(field) for field in FROZEN_FIELDS}
    snap["kickoff"] = row.get("kickoff")
    return snap


def apply(rows, started_keys):
    """Congela/restaura predicciones in-place.

    `started_keys` = conjunto de keys de partidos ya arrancados (resultado conocido, o en
    vivo según ESPN, o pitazo ya pasado). El llamador lo arma con la mejor señal disponible.

    - Partido NO arrancado  -> actualiza su foto (última predicción pre-pitazo).
    - Partido arrancado:
        * si hay foto previa -> la restaura (no recalcula); marca row["congelado"]=True.
        * si no hay foto (p.ej. ya estaba jugado antes de existir esta función) -> congela
          la actual una sola vez y la marca.

    Devuelve (rows, n_restauradas).
    """
    with _LOCK:                                # load-modify-save serializado entre refrescos
        store = load()
        changed = False
        restored = 0
        for row in rows:
            if "pred_local" not in row:        # filas de error: nada que congelar
                continue
            k = key_of(row)
            if k not in started_keys:          # por jugarse: refresca la foto pre-pitazo
                snap = _snapshot(row)
                if store.get(k) != snap:
                    store[k] = snap
                    changed = True
                continue
            # ya arrancado: fijar
            snap = store.get(k)
            if not isinstance(snap, dict):     # primera vez que lo vemos arrancado (o entrada corrupta)
                store[k] = _snapshot(row)
                changed = True
            else:
                for field in FROZEN_FIELDS:    # restaurar la predicción de cierre (foto atómica = consistente)
                    if field in snap:
                        row[field] = snap[field]
                restored += 1
            row["congelado"] = True
        if changed:
            save(store)
    return rows, restored
