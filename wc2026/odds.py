"""Feed de cuotas vía The Odds API (https://the-odds-api.com).

Hace un "bookmaker consensus" (estilo Zeileis): quita el margen a cada casa y
promedia las probabilidades entre todas las casas disponibles (eu+uk incluye
Pinnacle y exchanges), que es la señal más afilada y casi eficiente.

La API key se lee de la variable de entorno ODDS_API_KEY o de
`data/odds_api_key.txt` (ninguno se sube a git).
"""
from __future__ import annotations
import os

import numpy as np
import requests

from .data import DATA_DIR
from .market import implied_multiplicative

API_BASE = "https://api.the-odds-api.com/v4"


def get_api_key():
    k = os.environ.get("ODDS_API_KEY")
    if k:
        return k.strip()
    path = os.path.join(DATA_DIR, "odds_api_key.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    return None


def list_sports(key):
    r = requests.get(f"{API_BASE}/sports", params={"apiKey": key}, timeout=30)
    r.raise_for_status()
    return r.json()


def find_wc_sport_key(key):
    """Localiza la clave de deporte del Mundial masculino (no femenino, no qualifiers)."""
    for s in list_sports(key):
        sk = s.get("key", "")
        if "fifa_world_cup" in sk and "women" not in sk and "qualif" not in sk:
            return sk
    return "soccer_fifa_world_cup"


def fetch_consensus(key, sport_key=None, regions="eu,uk", include_totals=False, bookmakers=None):
    """Devuelve (lista de eventos con consenso, sport_key, créditos restantes).

    Cada evento: {home, away, commence_time, market_probs=(pL,pE,pV), n_books, total_mu}.
    `include_totals=True` añade TOTALES + SPREADS (costo = mercados x regiones: 3 mercados).
    `bookmakers` (coma-separado) MANDA sobre `regions` (la API la ignora si se envía): cada
    grupo de hasta 10 casas se factura como 1 región -> 10 casas bien elegidas = mismo costo
    que una región, con consenso más amplio/afilado. El consenso ya promedia TODAS las casas
    que la respuesta traiga, así que no hace falta tocar nada más.
    """
    from .market import total_mu_from_over, margin_mu_from_handicap
    if sport_key is None:
        sport_key = find_wc_sport_key(key)
    # con include_totals añadimos TOTALES (suma de goles) y SPREADS (hándicap = margen)
    markets = "h2h,totals,spreads" if include_totals else "h2h"
    params = {"apiKey": key, "regions": regions, "markets": markets, "oddsFormat": "decimal"}
    if bookmakers:
        params["bookmakers"] = bookmakers
        params.pop("regions", None)
    r = requests.get(
        f"{API_BASE}/sports/{sport_key}/odds",
        params=params,
        timeout=45,
    )
    r.raise_for_status()
    remaining = r.headers.get("x-requests-remaining")
    events = []
    for ev in r.json():
        home, away = ev.get("home_team"), ev.get("away_team")
        probs, mus, hcaps = [], [], []
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                k = mk.get("key")
                if k == "h2h":
                    price = {o["name"]: o["price"] for o in mk.get("outcomes", [])}
                    if home in price and away in price and "Draw" in price:
                        probs.append(implied_multiplicative([price[home], price["Draw"], price[away]]))
                elif k == "totals":
                    over = next((o for o in mk["outcomes"] if o["name"] == "Over"), None)
                    under = next((o for o in mk["outcomes"] if o["name"] == "Under"), None)
                    if over and under and over.get("point"):
                        p = implied_multiplicative([over["price"], under["price"]])
                        mu = total_mu_from_over(float(p[0]), float(over["point"]))
                        if mu:
                            mus.append(mu)
                elif k == "spreads":                       # hándicap asiático -> margen esperado
                    ho = next((o for o in mk["outcomes"] if o["name"] == home), None)
                    aw = next((o for o in mk["outcomes"] if o["name"] == away), None)
                    if ho and aw and ho.get("point") is not None and ho.get("price") and aw.get("price"):
                        pc = implied_multiplicative([ho["price"], aw["price"]])
                        hcaps.append((float(ho["point"]), float(pc[0])))
        if probs:
            cons = np.mean(np.vstack(probs), axis=0)
            cons = cons / cons.sum()
            total_mu = float(np.mean(mus)) if mus else None
            margin_mu = None
            if hcaps and total_mu:                          # consenso de hándicap -> margen (necesita σ≈√total)
                pt = float(np.mean([c[0] for c in hcaps]))
                pcov = float(np.mean([c[1] for c in hcaps]))
                margin_mu = margin_mu_from_handicap(pt, pcov, total_mu)
            events.append({
                "home": home, "away": away,
                "commence_time": ev.get("commence_time"),
                "market_probs": tuple(float(x) for x in cons),
                "n_books": len(probs),
                "total_mu": total_mu,
                "margin_mu": margin_mu,
            })
    return events, sport_key, remaining
