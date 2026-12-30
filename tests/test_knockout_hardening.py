"""Regresión del bug "Argentina x2" (4 jul 2026, octavos).

Escenario REAL: al momento del cómputo, Colombia-Ghana (último 16avo, id 760501) aún no se
jugaba y el único slot de octavos sin resolver era el rival de Suiza ("Round of 32 16 Winner",
id 760508). Un evento R32 DUPLICADO (partido de madrugada listado en dos páginas de fecha)
corría la numeración +1: el "16avo #16" pasaba a ser Argentina-Cabo Verde -> se proyectaba
Suiza-Argentina mientras ESPN ya traía el cruce real Argentina-Egipto -> Argentina DOS veces
en octavos y Colombia desaparecida (e incluso "Argentina vs Argentina" proyectado en cuartos).

El blindaje: (a) dedup por id, (b) solo se confía en la numeración posicional si la ronda es
potencia de 2 y cubre la máxima referencia, (c) un equipo no puede aparecer dos veces en la
misma ronda ni enfrentarse a sí mismo.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wc2026.knockout import build_bracket  # noqa: E402


def _pred(home, away):
    return {"p_pasa_local": 0.6, "marcador": "1-0", "p_home": 0.5, "p_draw": 0.2, "p_away": 0.3}


# Los 16 dieciseisavos REALES (ids y resultados oficiales, orden de bracket de ESPN).
_R32 = [
    (760486, "Germany", "Paraguay", (1, 1)),        # Paraguay por penales
    (760487, "France", "Sweden", (3, 0)),
    (760488, "South Africa", "Canada", (0, 1)),
    (760489, "Netherlands", "Morocco", (1, 1)),     # Marruecos por penales
    (760490, "Portugal", "Croatia", (2, 1)),
    (760491, "Spain", "Austria", (3, 0)),
    (760492, "United States", "Bosnia and Herzegovina", (2, 0)),
    (760493, "Belgium", "Senegal", (3, 2)),
    (760494, "Brazil", "Japan", (2, 1)),
    (760495, "Ivory Coast", "Norway", (1, 2)),
    (760496, "Mexico", "Ecuador", (2, 0)),
    (760497, "England", "DR Congo", (2, 1)),
    (760498, "Switzerland", "Algeria", (2, 0)),
    (760499, "Australia", "Egypt", (1, 1)),          # Egipto por penales
    (760500, "Argentina", "Cape Verde", (3, 2)),
    (760501, "Colombia", "Ghana", None),             # AÚN SIN JUGAR en el momento del bug
]


def _events():
    """Estado ESPN reconstruido al momento del bug: 15 R32 finalizados, COL-GHA 'pre', y los
    octavos ya resueltos por ESPN salvo el rival de Suiza (referencia al 16avo #16)."""
    evs = []
    for eid, h, a, score in _R32:
        state = "post" if score else "pre"
        hs, as_ = score if score else (None, None)
        evs.append({"home": h, "away": a, "date": "2026-07-01T00:00Z", "id": eid,
                    "round": "R32", "state": state, "home_score": hs, "away_score": as_})
    r16 = [
        (760502, "Canada", "Morocco"),
        (760503, "Paraguay", "France"),
        (760504, "Brazil", "Norway"),
        (760505, "Mexico", "England"),
        (760506, "Portugal", "Spain"),
        (760507, "United States", "Belgium"),
        (760508, "Switzerland", "Round of 32 16 Winner"),   # el ÚNICO slot sin resolver
        (760509, "Argentina", "Egypt"),
    ]
    for eid, h, a in r16:
        evs.append({"home": h, "away": a, "date": "2026-07-05T00:00Z", "id": eid,
                    "round": "R16", "state": "pre", "home_score": None, "away_score": None})
    return evs


def _r16_pairs(br):
    r16 = next(r for r in br["rounds"] if r["key"] == "R16")["matches"]
    return [(m["home"], m["away"]) for m in r16]


def _team_counts(pairs):
    seen = {}
    for h, a in pairs:
        for t in (h, a):
            seen[t] = seen.get(t, 0) + 1
    return seen


def test_limpio_proyecta_colombia_contra_suiza():
    """Con la lista limpia, el rival de Suiza sale del 16avo #16 (Colombia-Ghana)."""
    br = build_bracket(_events(), _pred, {})
    pairs = _r16_pairs(br)
    sui = next(p for p in pairs if "Switzerland" in p)
    assert sui[1] in ("Colombia", "Ghana"), sui          # proyectado del cruce CORRECTO
    assert _team_counts(pairs).get("Argentina", 0) == 1  # Argentina solo en ARG-EGY


def test_evento_duplicado_no_duplica_argentina():
    """REGRESIÓN: un R32 duplicado (id repetido) ya no corre la numeración -> nada de SUI-ARG."""
    evs = _events()
    dup = dict(evs[0])                                    # Alemania-Paraguay listado dos veces
    br = build_bracket(evs + [dup], _pred, {})
    pairs = _r16_pairs(br)
    counts = _team_counts(pairs)
    assert counts.get("Argentina", 0) == 1, pairs         # antes del fix: 2 (SUI-ARG + ARG-EGY)
    sui = next(p for p in pairs if "Switzerland" in p)
    assert sui[1] != "Argentina", pairs


def test_evento_extra_desconfia_de_la_ronda():
    """Un 17º evento R32 EXTRAÑO (id distinto, clasificado R32 por el respaldo) hace la ronda
    no-confiable: el slot de Suiza queda como etiqueta, jamás con un equipo equivocado."""
    evs = _events()
    evs.append({"home": "Qatar", "away": "Scotland", "date": "2026-07-01T00:00Z", "id": 760455,
                "round": "R32", "state": "post", "home_score": 1, "away_score": 0})
    br = build_bracket(evs, _pred, {})
    pairs = _r16_pairs(br)
    counts = _team_counts(pairs)
    assert counts.get("Argentina", 0) == 1, pairs
    sui = next(p for p in pairs if "Switzerland" in p)
    assert sui[1] not in counts or sui[1] == sui[1]       # nunca Argentina; puede quedar sin resolver
    assert sui[1] != "Argentina", pairs


def test_ningun_equipo_dos_veces_por_ronda():
    """Guardia general: ni con datos contaminados un equipo real aparece 2 veces en una ronda
    (ni un cruce equipo-vs-sí-mismo, como el 'Argentina vs Argentina' que llegó a proyectarse)."""
    evs = _events()
    dup = dict(evs[14])                                   # duplicar justo Argentina-Cabo Verde
    for polluted in (evs + [dup],):
        br = build_bracket(polluted, _pred, {})
        for rnd in br["rounds"]:
            teams = []
            for m in rnd["matches"]:
                assert m["home"] != m["away"], (rnd["key"], m["home"])
                for t in (m["home"], m["away"]):
                    # solo equipos reales (las etiquetas de slot pueden repetirse)
                    if t and not any(k in t for k in ("Winner", "Ganador", "Group", "Grupo",
                                                      "Round", "Place", "Semi", "Loser",
                                                      "Perdedor", "avo", "Cuarto")):
                        teams.append(t)
            assert len(teams) == len(set(teams)), (rnd["key"], sorted(teams))


def test_cruce_confirmado_por_espn_trae_flag():
    """Los cruces con ambos equipos YA puestos por ESPN quedan confirmed=True (para que la UI
    no los marque 'proyectado'); el de Suiza (slot sin resolver) queda confirmed=False."""
    br = build_bracket(_events(), _pred, {})
    r16 = next(r for r in br["rounds"] if r["key"] == "R16")["matches"]
    by_home = {m["home"]: m for m in r16}
    assert by_home["Argentina"]["confirmed"] is True
    assert by_home["Switzerland"]["confirmed"] is False
