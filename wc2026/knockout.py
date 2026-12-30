"""Fase eliminatoria del Mundial 2026.

  • `best_thirds`  — ranking de los 12 terceros de grupo; los 8 mejores clasifican.
  • `build_bracket`— reconstruye el ÁRBOL OFICIAL del cuadro a partir de los eventos de ESPN
                     (que traen las referencias "Round of 32 N Winner", "Quarterfinal N Winner"...),
                     ordena cada ronda por POSICIÓN DE BRACKET (para que las llaves alimentadoras
                     queden adyacentes y se puedan dibujar las líneas), resuelve los slots 1º/2º de
                     grupo desde la tabla actual y PROPAGA la predicción del modelo hacia arriba.

El número oficial de cada partido no lo da ESPN, pero el árbol sí: se numera cada ronda por
(fecha, id) y las referencias entre rondas son consistentes (validado). Los slots de tercero
("3º Grupo A/B/C/D/F") quedan como placeholder hasta que se conozcan los 8 mejores terceros.
"""
from __future__ import annotations
import re

_PLACEHOLDER = ("Group", "Winner", "Place", "Round of", "Quarterfinal", "Semifinal", "Loser")
_SLOT_ES = (
    ("Round of 32", "Ganador 16avos"), ("Round of 16", "Ganador 8vos"),
    ("Quarterfinal", "Ganador Cuartos"), ("Semifinal", "Semi"),
    ("Winner", "Ganador"), ("Loser", "Perdedor"), ("2nd Place", "2º"),
    ("Third Place", "3º"), ("Group", "Grupo"), ("Place", ""),
)
_REF = {"Round of 32": "R32", "Round of 16": "R16", "Quarterfinal": "QF", "Semifinal": "SF"}
_ROUND_SEQ = [("R32", "Dieciseisavos"), ("R16", "Octavos"), ("QF", "Cuartos"),
              ("SF", "Semifinales"), ("F", "Final")]
_RNAME = dict(_ROUND_SEQ + [("3P", "Tercer puesto")])


def is_team(name: str) -> bool:
    """¿`name` es un equipo real (no un slot por resolver)?"""
    return bool(name) and not any(k in name for k in _PLACEHOLDER)


def slot_label(name: str) -> str:
    """Texto corto en español para un slot sin resolver."""
    if is_team(name):
        return name
    r = _ref(name)
    if r:                                              # referencia a otra llave: "Ganador 8vo 3"
        kind = "Perdedor" if "Loser" in name else "Ganador"
        nm = {"R32": "16avo", "R16": "8vo", "QF": "Cuarto", "SF": "Semi"}[r[0]]
        return f"{kind} {nm} {r[1]}"
    out = name
    for en, es in _SLOT_ES:
        out = out.replace(en, es)
    return re.sub(r"\s+", " ", out).strip()


def best_thirds(standings: dict) -> list:
    """Ranking de los 12 terceros por (pts, dg, gf). Los 8 primeros clasifican a 16avos."""
    thirds = []
    for grp in sorted(standings):
        rows = standings[grp]
        if len(rows) >= 3:
            r = rows[2]
            thirds.append({"grupo": grp, "equipo": r["equipo"], "pts": r["pts"],
                           "dg": r["dg"], "gf": r["gf"], "pj": r.get("pj", 0)})
    thirds.sort(key=lambda t: (t["pts"], t["dg"], t["gf"]), reverse=True)
    for i, t in enumerate(thirds):
        t["rank"], t["clasifica"] = i + 1, i < 8
    return thirds


def _round_of(home, away):
    s = f"{home} | {away}"
    if "Semifinal" in s and "Loser" in s:   return "3P"
    if "Semifinal" in s:                     return "F"
    if "Quarterfinal" in s:                  return "SF"
    if "Round of 16" in s:                   return "QF"
    if "Round of 32" in s:                   return "R16"
    return "R32"


def _ref(name):
    """Si `name` es 'Round of 32 5 Winner'/'Semifinal 1 Loser'..., devuelve ('R32', 5) / ('SF',1)."""
    m = re.match(r"(Round of 32|Round of 16|Quarterfinal|Semifinal)\s+(\d+)", name or "")
    return (_REF[m.group(1)], int(m.group(2))) if m else None


def _resolve_group_slot(name, standings):
    """'Group H Winner' -> líder del grupo H (proyectado); 'Group J 2nd Place' -> 2º. None si no."""
    m = re.match(r"Group (\w+) Winner", name or "")
    if m and standings.get(m.group(1)):
        return standings[m.group(1)][0]["equipo"]
    m = re.match(r"Group (\w+) 2nd Place", name or "")
    if m and len(standings.get(m.group(1), [])) > 1:
        return standings[m.group(1)][1]["equipo"]
    return None


def build_bracket(events: list, predict, standings: dict) -> dict:
    """Devuelve {"rounds":[{key,name,matches:[...]}], "third": match|None}. Cada partido trae
    home/away (equipo o etiqueta de slot), defined (ambos equipos reales), pred, real y winner.
    Las rondas vienen en ORDEN DE BRACKET (top->bottom) para poder dibujar las líneas."""
    standings = standings or {}
    # 1) numerar cada ronda por el ID de ESPN -> nodo[(ronda,num)]
    for e in events:
        if not e.get("round"):                  # fetch_bracket ya lo fija por el slug OFICIAL de ESPN
            e["round"] = _round_of(e["home"], e["away"])   # (robusto); esto es solo respaldo
    node = {}
    # BLINDAJE (bug "Argentina x2", jul 2026): la numeración posicional SOLO es válida si la ronda
    # está COMPLETA y sin sobras. Un evento duplicado (misma llave en dos páginas de fecha) o
    # extraño (clasificado R32 por el respaldo) corre los números +1 y "Round of 32 16 Winner"
    # deja de ser Colombia-Ghana para ser Argentina-Cabo Verde -> Suiza-Argentina fantasma con
    # Argentina duplicada en octavos. Se deduplica por id y se marca la CONFIANZA por ronda:
    # confiable = tamaño potencia de 2 (16/8/4/2/1) que cubra la máxima referencia "N Winner".
    max_ref = {}                               # ronda -> máximo N referenciado por otras llaves
    for e in events:
        for side in ("home", "away"):
            r = _ref(e.get(side))
            if r:
                max_ref[r[0]] = max(max_ref.get(r[0], 0), r[1])
    trusted = {}                               # ronda -> ¿numeración posicional confiable?
    for rk, _ in _ROUND_SEQ + [("3P", "")]:
        # OJO: numerar por ID (secuencial = orden OFICIAL de bracket de ESPN), NO por fecha. Las
        # referencias "Round of 32 N Winner" usan ese N; ordenar por fecha lo baraja (p.ej. 16avo
        # oficial #3 Países Bajos-Marruecos se juega DESPUÉS del #4 Alemania-Paraguay) y proyecta
        # equipos equivocados en los cruces aún no jugados.
        uniq = {}                              # dedup por id (defensa extra al dedup del fetch)
        for e in events:
            if e["round"] == rk:
                uniq.setdefault(str(e.get("id") or f"@{id(e)}"), e)
        ms = sorted(uniq.values(), key=lambda x: int(x.get("id") or 0))
        n = len(ms)
        trusted[rk] = n > 0 and (n & (n - 1)) == 0 and n >= max_ref.get(rk, 1)
        for i, e in enumerate(ms):
            e["num"] = i + 1
            node[(rk, i + 1)] = e

    def mk(e):
        # OJO: ESPN da marcador 0-0 a los partidos NO jugados (pre). Solo es resultado real si "post".
        real = (f"{e['home_score']}-{e['away_score']}"
                if e.get("state") == "post" and e.get("home_score") is not None
                and e.get("away_score") is not None else None)
        return {"date": e.get("date"), "round": e["round"], "round_name": _RNAME.get(e["round"], ""),
                "num": e["num"], "home": e["home"], "away": e["away"],
                "winner": None, "pred": None, "real": real, "state": e.get("state"),
                # confirmed = ESPN YA resolvió ambos lados a equipos reales (cruce oficial, no proyección)
                "confirmed": is_team(e["home"]) and is_team(e["away"])}

    M = {k: mk(e) for k, e in node.items()}

    # 2) resolver R32 (slots 1º/2º de grupo -> tabla; terceros quedan placeholder) y predecir
    def settle(m):
        m["defined"] = is_team(m["home"]) and is_team(m["away"])
        if m["defined"]:
            m["pred"] = predict(m["home"], m["away"])
            if m.get("real"):                              # YA JUGADO: el ganador REAL manda sobre el predicho
                try:
                    rh, ra = (int(x) for x in m["real"].split("-"))
                    if rh != ra:                           # decisivo a 120'; si fue empate (penales) cae al pred
                        m["winner"] = m["home"] if rh > ra else m["away"]
                except (ValueError, AttributeError):
                    pass
            if m["winner"] is None and m["pred"]:
                m["winner"] = m["home"] if m["pred"]["p_pasa_local"] >= 0.5 else m["away"]
        m["home_label"] = slot_label(m["home"])
        m["away_label"] = slot_label(m["away"])

    for (rk, num), m in M.items():
        if rk == "R32":
            for side in ("home", "away"):
                if not is_team(m[side]):
                    r = _resolve_group_slot(m[side], standings)
                    if r:
                        m[side] = r
            settle(m)

    # 3) propagar hacia arriba: el equipo de cada slot = ganador (real o predicho) de su alimentadora
    # BLINDAJE: (a) solo se resuelve una referencia si la ronda alimentadora es CONFIABLE (tamaño
    # oficial exacto); (b) un equipo NO puede aparecer dos veces en la misma ronda ni enfrentarse a
    # sí mismo — ante conflicto gana el lado que ESPN ya resolvió y la propagación se queda con su
    # etiqueta de slot ("Ganador 16avo N"): un slot sin resolver es mejor que un equipo equivocado.
    def feeder_team(ref):
        fm = M.get(ref)
        return fm["winner"] if fm else None

    for rk in ("R16", "QF", "SF", "F"):
        placed = {}                            # equipo -> (num, side) donde YA figura en esta ronda
        for num in sorted(n for (r, n) in M if r == rk):
            e = node[(rk, num)]
            for side in ("home", "away"):
                if is_team(e[side]):           # resuelto por ESPN = verdad oficial
                    placed.setdefault(e[side], (num, side))
        for num in sorted(n for (r, n) in M if r == rk):
            m = M[(rk, num)]
            e = node[(rk, num)]
            for side in ("home", "away"):
                ref = _ref(e[side])
                if ref:
                    if not trusted.get(ref[0], False):     # ronda alimentadora contaminada
                        continue                           # -> no proyectar desde ella
                    w = feeder_team(ref)
                    other = m["away" if side == "home" else "home"]
                    if w and w != other and placed.setdefault(w, (num, side)) == (num, side):
                        m[side] = w
            settle(m)

    # 4) tercer puesto (perdedores de semifinal)
    third = M.get(("3P", 1))
    if third:
        e = node[("3P", 1)]
        for side in ("home", "away"):
            ref = _ref(e[side])
            if ref and trusted.get(ref[0], False):
                fm = M.get(ref)
                if fm and fm.get("pred") and fm["winner"]:        # perdedor = el que NO ganó la semi
                    loser = fm["away"] if fm["winner"] == fm["home"] else fm["home"]
                    if is_team(loser):
                        m_third = third
                        m_third[side] = loser
        settle(third)

    # 5) orden de BRACKET: hoja (R32) por DFS desde la Final; resto por su mínima hoja.
    # OJO: cuando una llave alimentadora YA se jugó, ESPN reemplaza "Round of 32 N Winner" por el
    # equipo real (p.ej. "Canada"), y `_ref` ya no la encuentra -> la alimentadora quedaba HUÉRFANA
    # y se iba al fondo del cuadro (líneas cruzadas). Se recupera por el equipo: si un lado ya es un
    # equipo, se busca en qué llave de la RONDA PREVIA juega.
    prev = {"R16": "R32", "QF": "R16", "SF": "QF", "F": "SF"}
    team_num = {}                                  # equipo -> num de su llave, por ronda
    for (rk, num), m in M.items():
        for side in ("home", "away"):
            if is_team(m[side]):
                team_num.setdefault(rk, {})[m[side]] = num

    def feeder(rk, num, side):
        raw = node[(rk, num)][side]
        ref = _ref(raw)
        if ref:
            return ref
        pr = prev.get(rk)                          # ESPN ya lo resolvió a un equipo -> recuperar la alimentadora
        if pr and is_team(raw):
            n = team_num.get(pr, {}).get(raw)
            if n:
                return (pr, n)
        return None

    children = {}
    for rk in ("R16", "QF", "SF", "F"):
        for num in (n for (r, n) in node if r == rk):
            children[(rk, num)] = [feeder(rk, num, s) for s in ("home", "away")]

    # corrige el GANADOR de las llaves YA JUGADAS con lo que ESPN resolvió en la ronda siguiente:
    # sobre todo EMPATES a 120' definidos por PENALES (el modelo no sabe el penal; ESPN sí, porque ya
    # colocó al equipo real en el cruce siguiente). Así el ▸ del ganador = quien de verdad avanzó.
    for rk in ("R16", "QF", "SF", "F"):
        for num in (n for (r, n) in node if r == rk):
            for side in ("home", "away"):
                t = node[(rk, num)][side]
                if is_team(t):
                    fk = feeder(rk, num, side)
                    if fk and fk in M and M[fk].get("real"):   # solo pisa el ganador de una llave ya jugada
                        M[fk]["winner"] = t

    def leaves(key):
        if key[0] == "R32":
            return [key[1]]
        out = []
        for c in children.get(key, []):
            if c:
                out += leaves(c)
        return out

    rounds = []
    fin = ("F", 1) if ("F", 1) in M else None
    leaf_order = leaves(fin) if fin else sorted(n for (r, n) in M if r == "R32")
    pos = {("R32", n): i for i, n in enumerate(leaf_order)}

    def minleaf(key):
        ls = leaves(key)
        return min(pos.get(("R32", l), 999) for l in ls) if ls else 999

    for rk, rname in _ROUND_SEQ:
        keys = [k for k in M if k[0] == rk]
        keys.sort(key=lambda k: pos.get(k, minleaf(k)))
        ms = [M[k] for k in keys]
        if ms:
            rounds.append({"key": rk, "name": rname, "matches": ms})
    return {"rounds": rounds, "third": third}
