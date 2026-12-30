"""Simulación Monte Carlo del torneo (Fase C).

Deriva los 12 grupos del fixture, simula la fase de grupos muestreando marcadores
del modelo, aplica desempates (puntos -> diferencia -> goles a favor), clasifica 1º y
2º de cada grupo + los 8 mejores terceros, y simula la eliminación directa para estimar
probabilidades de avance, de ganar el grupo, de llegar a semis/final y de título.

Simplificaciones (documentadas):
- Desempate por pts/GD/GF (sin head-to-head fino; cubre la gran mayoría de casos).
- Cuadro de eliminatorias por siembra de Elo (1 vs 32, ...), no el mapeo oficial de
  slots FIFA de los terceros. Probabilidades coherentes; el mapeo exacto es refinación.
- Todo vectorizado sobre las N simulaciones para que corra en segundos.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .decision import outcome_probs
from .market import log_pool, apply_market_to_matrix


# Asignación OFICIAL del sorteo del Mundial 2026 (fuente: standings de ESPN). La letra del grupo
# NO se puede inferir del calendario (los anfitriones van a A1/B1/D1, así que p.ej. el Grupo D de
# USA abre antes que el C de Brasil) ni alfabéticamente. Es un dato fijo del sorteo -> se fija aquí.
OFFICIAL_GROUPS = {
    "A": {"Mexico", "Czech Republic", "South Korea", "South Africa"},
    "B": {"Canada", "Bosnia and Herzegovina", "Switzerland", "Qatar"},
    "C": {"Brazil", "Scotland", "Haiti", "Morocco"},
    "D": {"Paraguay", "Turkey", "Australia", "United States"},
    "E": {"Ecuador", "Germany", "Ivory Coast", "Curaçao"},
    "F": {"Netherlands", "Sweden", "Japan", "Tunisia"},
    "G": {"Belgium", "Iran", "Egypt", "New Zealand"},
    "H": {"Spain", "Uruguay", "Saudi Arabia", "Cape Verde"},
    "I": {"Norway", "France", "Senegal", "Iraq"},
    "J": {"Argentina", "Austria", "Algeria", "Jordan"},
    "K": {"Colombia", "Portugal", "Uzbekistan", "DR Congo"},
    "L": {"England", "Croatia", "Panama", "Ghana"},
}


def derive_groups(fixtures: pd.DataFrame) -> dict:
    """Grupos de 4 con su LETRA OFICIAL del sorteo (ver OFFICIAL_GROUPS). Se detectan las componentes
    conexas del grafo de partidos (robusto a los nombres del dataset) y se etiqueta cada una con la
    letra oficial que MÁS se solapa con sus equipos — así un nombre distinto (p.ej. Curaçao/Curacao)
    no rompe la asignación. Devuelve {letra: [equipos ordenados]} de la A a la L."""
    adj: dict[str, set] = {}
    for r in fixtures.itertuples(index=False):
        adj.setdefault(r.home_team, set()).add(r.away_team)
        adj.setdefault(r.away_team, set()).add(r.home_team)
    seen, comps = set(), []
    for t in adj:
        if t in seen:
            continue
        comp, stack = [], [t]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack.extend(adj[x] - seen)
        comps.append(set(comp))
    out = {}
    for comp in comps:                       # etiqueta cada componente con su letra oficial (máx solapamiento)
        letter = max(OFFICIAL_GROUPS, key=lambda L: len(OFFICIAL_GROUPS[L] & comp))
        out[letter] = sorted(comp)
    return {L: out[L] for L in sorted(out)}


def _key(pts, gd, gf):
    return pts * 10000 + (gd + 50) * 100 + gf


class TournamentSimulator:
    def __init__(self, pipe, fixtures: pd.DataFrame, maxg=8, market_lookup=None):
        self.pipe = pipe
        self.maxg = maxg
        self.fixtures = fixtures
        self.market_lookup = market_lookup or {}     # consenso de cuotas -> mezcla la sim con el mercado
        self.groups = derive_groups(fixtures)
        self.teams = sorted({t for g in self.groups.values() for t in g})
        self.tidx = {t: i for i, t in enumerate(self.teams)}

    def _matrix(self, home, away, home_field, blend=False):
        """Matriz de marcadores. `blend=True` mezcla con el mercado (log-pooling w=0.30) igual
        que la predicción por partido, para que la simulación NO use un modelo distinto al que
        ve el usuario en las tarjetas. Usa el protocolo model-agnóstico (matrix_for), así sirve
        para dc/ml/hier/ensemble por igual."""
        rh, ra = self.pipe.rating(home), self.pipe.rating(away)
        hc, ac = self.pipe.resolve(home), self.pipe.resolve(away)
        M = self.pipe.model.matrix_for(hc, ac, rh, ra, home_field, self.maxg)
        if blend and self.market_lookup:
            entry = self.market_lookup.get(frozenset((hc, ac)))
            if entry:
                pH, pD, pA = entry["probs"]
                mp = (pH, pD, pA) if entry["home"] == hc else (pA, pD, pH)
                p_model = outcome_probs(M)
                p_blend = log_pool(np.array(p_model), np.array(mp, float), self.pipe.w_model)
                M = apply_market_to_matrix(M, p_blend)
        return M

    def _build_win_matrix(self):
        """WIN[i,j] = P(i elimina a j) en cancha neutral (empate resuelto por fuerza)."""
        T = len(self.teams)
        WIN = np.zeros((T, T))
        for i in range(T):
            for j in range(T):
                if i == j:
                    continue
                pa, pd_, pb = outcome_probs(self._matrix(self.teams[i], self.teams[j], 0.0))
                WIN[i, j] = pa + pd_ * pa / (pa + pb + 1e-9)
        return WIN

    def run(self, n=20000, seed=12345):
        rng = np.random.default_rng(seed)
        teams, tidx, T = self.teams, self.tidx, len(self.teams)

        # 1) Pre-muestrear marcadores de cada partido de grupos
        pts = {t: np.zeros(n, np.int32) for t in teams}
        gd = {t: np.zeros(n, np.int32) for t in teams}
        gf = {t: np.zeros(n, np.int32) for t in teams}
        cols = self.maxg + 1
        self.played = 0
        for r in self.fixtures.itertuples(index=False):
            h, a = r.home_team, r.away_team
            if not pd.isna(r.home_score):            # resultado REAL -> condiciona la sim
                hg = np.full(n, int(r.home_score), np.int32)
                ag = np.full(n, int(r.away_score), np.int32)
                self.played += 1
            else:                                     # pendiente -> se muestrea del modelo+mercado
                hf = 0.0 if r.neutral else 1.0
                M = self._matrix(h, a, hf, blend=True).ravel()
                idx = rng.choice(len(M), size=n, p=M / M.sum())
                hg, ag = idx // cols, idx % cols
            pts[h] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
            pts[a] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
            gd[h] += hg - ag; gd[a] += ag - hg
            gf[h] += hg; gf[a] += ag

        # 2) Standings por grupo
        adv = np.zeros(T); won_group = np.zeros(T); third_adv = np.zeros(T)
        glist = list(self.groups.items())
        thirds_key = np.full((len(glist), n), -1.0, np.float64)  # float: conserva el desempate aleatorio
        thirds_team = np.full((len(glist), n), -1, np.int64)
        firsts, seconds = {}, {}
        for gi, (grp, ts) in enumerate(glist):
            keys = np.stack([_key(pts[t], gd[t], gf[t]) for t in ts], axis=1).astype(np.float64)
            keys += rng.random(keys.shape) * 0.5     # empates EXACTOS (pts=gd=gf) -> sorteo al azar, no por nombre
            order = np.argsort(-keys, axis=1)
            ti = np.array([tidx[t] for t in ts])
            firsts[grp] = ti[order[:, 0]]
            seconds[grp] = ti[order[:, 1]]
            np.add.at(won_group, firsts[grp], 1)
            np.add.at(adv, firsts[grp], 1)
            np.add.at(adv, seconds[grp], 1)
            thirds_team[gi] = ti[order[:, 2]]
            thirds_key[gi] = keys[np.arange(n), order[:, 2]]

        # 3) 8 mejores terceros
        order_thirds = np.argsort(-thirds_key, axis=0)
        qual = np.full((n, 32), -1, np.int64)
        for gi, (grp, _) in enumerate(glist):
            qual[:, gi] = firsts[grp]
            qual[:, 12 + gi] = seconds[grp]
        for rank in range(8):
            sel = order_thirds[rank]
            chosen = thirds_team[sel, np.arange(n)]
            np.add.at(adv, chosen, 1)
            np.add.at(third_adv, chosen, 1)
            qual[:, 24 + rank] = chosen

        # 4) Eliminatorias vectorizadas (siembra por Elo)
        elo = np.array([self.pipe.rating(t) for t in teams])
        WIN = self._build_win_matrix()
        champ = np.zeros(T); final = np.zeros(T); semi = np.zeros(T)
        seeded = np.take_along_axis(qual, np.argsort(-elo[qual], axis=1), axis=1)
        cur = seeded
        while cur.shape[1] > 1:
            k = cur.shape[1]
            a = cur[:, :k // 2]
            b = cur[:, k // 2:][:, ::-1]
            pa = WIN[a, b]
            winner = np.where(rng.random(pa.shape) < pa, a, b)
            if k == 4:
                for c in range(4):
                    np.add.at(semi, cur[:, c], 1)
            if k == 2:
                for c in range(2):
                    np.add.at(final, cur[:, c], 1)
            cur = winner
        np.add.at(champ, cur[:, 0], 1)

        res = pd.DataFrame({
            "equipo": teams,
            "grupo": [next(g for g, ts in self.groups.items() if t in ts) for t in teams],
            "elo": elo.round(0),
            "P_avance": adv / n,
            "P_gana_grupo": won_group / n,
            "P_semis": semi / n,
            "P_final": final / n,
            "P_titulo": champ / n,
        }).sort_values("P_titulo", ascending=False).reset_index(drop=True)
        return res
