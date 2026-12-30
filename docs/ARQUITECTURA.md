# Sistema de Predicción — Copa Mundial 2026 (Polla Ya)

> **Objetivo:** maximizar los puntos acumulados en la polla a lo largo de los 104 partidos del Mundial 2026, y documentar el proceso (ambas cosas puntúan en la competencia).
> **Stack:** Python · **Ingreso:** manual en la app *Polla Ya* (editable hasta **10 min antes** de cada partido) · **Estado:** torneo en curso (jornada 1 jugada).
> **Fuente:** síntesis de investigación multi-agente (9 clusters, ~682k tokens, 203 búsquedas/fetches), corregida a la rúbrica real.

---

## 0. TL;DR (la tesis que gana la polla)

1. **La rúbrica es de crédito parcial (5/2/2/1), no "exacto o nada".** Eso cambia la jugada óptima: **no se envía el marcador más probable (la moda), se envía el que maximiza los puntos esperados** (`argmax E[puntos]`). Esta sola decisión vale más puntos que cualquier mejora del modelo de goles, y es donde ~90% de los competidores regala puntos.
2. **El mercado de cierre (Pinnacle/Betfair) es el baseline a vencer.** Se descuenta el margen (de-vig) y se mezcla con el modelo por *log-pooling*. Editar hasta T-10 nos deja usar la **línea de cierre + alineaciones confirmadas** — las dos señales más potentes que existen.
3. **El modelo base ancla las medias de goles a un rating Elo**, no a parámetros ataque/defensa por equipo (con 3-10 partidos por selección, eso sería puro ruido).
4. **Construir una matriz de probabilidad completa sobre marcadores** (0-0…10-10) por partido; todo el pipeline existe para afinar esa matriz `P`, y la capa de decisión la convierte en la jugada.

---

## 1. La función objetivo: rúbrica 5/2/2/1

Para un marcador **predicho** `(pₕ, pₐ)` contra el **real** `(aₕ, aₐ)`:

| Componente | Condición | Puntos |
|---|---|---|
| **Ganador (1X2)** | `signo(pₕ−pₐ) == signo(aₕ−aₐ)` | **5** |
| **Goles del local** | `pₕ == aₕ` | **2** |
| **Goles del visitante** | `pₐ == aₐ` | **2** |
| **Diferencia de gol** | `(pₕ−pₐ) == (aₕ−aₐ)` | **1** |
| **Marcador exacto** | todo lo anterior | **= 10** |

Verificado empíricamente con datos reales del usuario (12 pts en 4 partidos): un 1-1 contra un 4-1 real dio exactamente 2 puntos (acertó el 1 del visitante), confirmando que **los 2 puntos de goles se otorgan por cada equipo de forma independiente**.

```python
import numpy as np

def g(real_h, real_a, pred_h, pred_a):
    """Puntos de la rúbrica Polla Ya (máx 10)."""
    pts = 0
    if np.sign(pred_h - pred_a) == np.sign(real_h - real_a): pts += 5   # ganador 1X2
    if pred_h == real_h: pts += 2                                       # goles local
    if pred_a == real_a: pts += 2                                       # goles visitante
    if (pred_h - pred_a) == (real_h - real_a): pts += 1                 # diferencia
    return pts
```

**Implicación estratégica:** el término del ganador (5) domina la mitad del puntaje, así que la predicción casi siempre debe apuntar al resultado 1X2 más probable; dentro de esa región, los términos de goles (2+2) tiran hacia las modas marginales de cada equipo. Esos objetivos se contradicen → la jugada óptima es una optimización explícita, no una corazonada.

---

## 2. Arquitectura de 7 capas

```
[1 DATOS] → [2 MODELOS BASE] → [3 ENSAMBLE] → [4 MEZCLA MERCADO]
   → [5 CALIBRACIÓN] → [6 CAPA DE DECISIÓN argmax E[puntos]] → [7 MONTE CARLO TORNEO]
```

| Capa | Qué hace | Recomendación principal |
|---|---|---|
| 1. Datos | histórico + eliminatorias + fixture + ratings + mercado + tiempo real | dataset `martj42` + Elo propio + The Odds API + RotoWire |
| 2. Modelos base | producir matriz de marcadores por partido | **Dixon-Coles con medias ancladas a Elo + decaimiento temporal**; versión robusta: bayesiano jerárquico PyMC |
| 3. Ensamble | combinar varios modelos | pool **lineal equiponderado** al inicio → stacking cuando haya datos |
| 4. Mezcla mercado | anclar al consenso de Pinnacle/Betfair | **log-opinion pooling** (~30% modelo / 70% mercado, reajustable) |
| 5. Calibración | corregir sobre/infra-confianza | **Platt** al inicio → **isotónica** con >~1-2k resultados |
| 6. **Decisión** | elegir el marcador a enviar | **`argmax E[puntos]`** sobre la rejilla (el corazón) |
| 7. Monte Carlo | P(avance)/P(título) y cruces de eliminatoria | ≥50k rollouts con desempates FIFA |

---

## 3. Capa de decisión — el corazón de la ventaja

La jugada óptima (acción de Bayes) **no** es la moda `argmax P(i,j)` ni la media redondeada, sino:

$$a^* = \arg\max_{(p_h,p_a)} \; \sum_{i,j} P(i,j)\,\cdot\,g\big((i,j),(p_h,p_a)\big)$$

Por la estructura 5/2/2/1, esto se descompone limpiamente:

$$E[\text{puntos}](p_h,p_a) = 5\,P(\text{región}) + 2\,P_H(p_h) + 2\,P_A(p_a) + 1\,P_D(p_h-p_a)$$

donde `P(región)` = prob. del resultado 1X2 al que pertenece la predicción, `P_H`/`P_A` = marginales de goles de cada equipo, `P_D` = distribución de la diferencia de goles.

```python
def puntos_esperados(ph, pa, P):
    """P[h,a] = prob. del marcador (local=h, visitante=a). Rúbrica 5/2/2/1."""
    N = P.shape[0] - 1
    H = np.arange(N+1)[:, None]      # goles reales local
    A = np.arange(N+1)[None, :]      # goles reales visitante
    p_ganador = P[np.sign(H - A) == np.sign(ph - pa)].sum()   # +5
    p_local   = P[ph, :].sum()                                 # +2  P(local = ph)
    p_visita  = P[:, pa].sum()                                 # +2  P(visita = pa)
    p_dif     = P[(H - A) == (ph - pa)].sum()                  # +1  P(dif = ph-pa)
    return 5*p_ganador + 2*p_local + 2*p_visita + 1*p_dif

def mejor_prediccion(P):
    N = P.shape[0] - 1
    cand = [(ph, pa, puntos_esperados(ph, pa, P)) for ph in range(N+1) for pa in range(N+1)]
    ph, pa, ep = max(cand, key=lambda x: x[2])
    return (ph, pa), ep
```

### Ejemplo numérico (con la rúbrica REAL 5/2/2/1)

Supón un partido con local favorito; el modelo da regiones `P(L)=0.52, P(E)=0.27, P(V)=0.21` y marginales `P_H(1)=0.38, P_H(2)=0.26`, `P_A(0)=0.34, P_A(1)=0.37`, `P_D(+1)=0.20, P_D(+2)=0.13, P_D(0)=0.27`:

| Marcador | Cálculo `5·región + 2·Pₕ + 2·Pₐ + 1·P_dif` | E[puntos] |
|---|---|---|
| **1-0** | 5·0.52 + 2·0.38 + 2·0.34 + 1·0.20 | **4.24** ← óptimo |
| **2-1** | 5·0.52 + 2·0.26 + 2·0.37 + 1·0.20 | 4.06 |
| **2-0** | 5·0.52 + 2·0.26 + 2·0.34 + 1·0.13 | 3.93 |
| **1-1** (la moda del empate) | 5·0.27 + 2·0.38 + 2·0.37 + 1·0.27 | 3.12 |

El **1-0** gana: se queda en la región "victoria local" (cosecha los 5) y maximiza los términos de goles. Regla empírica que emerge: el marcador óptimo casi siempre es de pocos goles (**1-0, 2-1, 1-1, 2-0**) — nunca goleadas arriesgadas, porque cuando una goleada falla, falla en los 4 componentes a la vez (→ 0). *(Esto explica por qué los dos 3-0 / 0-2 del usuario dieron 0 puntos.)*

---

## 4. Mezcla con el mercado (de-vig + log-pooling)

El cierre de Pinnacle/Betfair es prácticamente el techo de lo predecible con datos públicos. Procedimiento:

1. **Prob. implícita cruda:** `π_i = 1/cuota_i`. La suma `Σπ_i > 1`; el exceso es el margen (Pinnacle ~2-3%, casas blandas ~15%).
2. **De-vig:** base multiplicativo `p_i = π_i / Σπ_j`; cross-check con **Shin** (corrige el sesgo favorito-longshot).
3. **Log pooling:** `logit(p) = w_mkt·logit(p_mkt) + w_mod·logit(p_mod)` → `p = σ(logit)`, renormalizar. Empezar `w_mod ≈ 0.30`, reajustar por backtest minimizando RPS. (Clip a `ε` para evitar colapsos.)

```python
def devig_multiplicativo(odds):           # odds = [o_L, o_E, o_V]
    inv = 1/np.asarray(odds); return inv/inv.sum()

def log_pool(p_mod, p_mkt, w_mod=0.30, eps=1e-6):
    p_mod = np.clip(p_mod, eps, 1); p_mkt = np.clip(p_mkt, eps, 1)
    z = w_mod*np.log(p_mod) + (1-w_mod)*np.log(p_mkt)   # log-pooling = media geométrica ponderada
    p = np.exp(z); return p/p.sum()
```

**Refresco T-10:** como Polla Ya permite editar hasta 10 min antes, el pipeline tiene un paso final que, en esa ventana, jala la **línea de cierre** + **alineaciones oficiales** (salen ~60 min antes), recalcula `P`, corre la capa de decisión y emite el marcador final a teclear.

---

## 5. Modelos base

### 5.1 Línea base: Dixon-Coles anclado a Elo (rápido, robusto)
- Medias de goles por **diferencia de Elo**, no att/def por equipo: `λ_local = exp(β0 + β1·EloDiff + β2·ventaja_sede)`. **Esto resuelve el problema central del Mundial** (pocos partidos por selección): pocos coeficientes globales informados por todo el historial, y permite predecir cruces sin historial mutuo.
- **Corrección Dixon-Coles τ** (ρ≈−0.13) sobre las 4 celdas bajas (0-0,1-0,0-1,1-1), que son los marcadores más frecuentes y los que más emergen como respuesta óptima del argmax. **Renormalizar siempre** tras aplicar τ.
- **Decaimiento temporal** `exp(−ξ·t)`; ojo: en selecciones el calendario es disperso → considera decaer por nº de partidos, no por días.
- Matriz completa: `M = np.outer(poisson.pmf(range(11), λh), poisson.pmf(range(11), λa))`, aplicar τ, renormalizar.
- Implementación rápida con **`penaltyblog`** (`DixonColesGoalModel`, `BivariatePoissonGoalModel`, `dixon_coles_weights`).

### 5.2 Versión robusta: bayesiano jerárquico (PyMC v5)
- Baio & Blangiardo con `ZeroSumNormal` sobre att/def, `HalfNormal` sobre sigmas, y **Elo como covariable del prior** (`ability ~ Normal(μ + b·Elo_z, σ)`) para evitar el *overshrinkage* de favoritos (si no, el modelo infraestima a Brasil/Francia/Argentina y fallas sus goleadas).
- `nuts_sampler='numpyro'` para velocidad; matriz de marcadores vía `sample_posterior_predictive` → **propaga la incertidumbre de estimación**, clave con pocos datos.

### 5.3 ML estilo Groll (ensamble)
- XGBoost `objective='count:poisson'` con features de **diferencia** (Elo, valor Transfermarkt vía `ScraperFC`, forma reciente con `shift(1)`, contexto logístico 2026). Árboles poco profundos (depth 3-4), regularización fuerte, pocas features.

---

## 6. Datos y pipeline en vivo

### Cargar una vez (histórico + eliminatorias)
- **Dataset maestro:** `https://raw.githubusercontent.com/martj42/international_results/master/results.csv` (~49k partidos desde 1872, con `neutral`, torneo, sede) + `goalscorers.csv`, `shootouts.csv`, `former_names.csv` (para normalizar nombres). Las eliminatorias 2026 vienen con `tournament` que contiene `'World Cup qualification'`.
- **Fixture/grupos:** `https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json` (12 grupos A-L, sedes).
- Geocodificar las 16 sedes (lat/lon/altitud) para features logísticos.

### Actualización ronda por ronda
| Señal | Fuente | Método |
|---|---|---|
| Resultados FT | API-Football (`league=1, season=2026`) / Sofascore / **FIFA oficial** | Fijar solo cuando FT confirmado; re-correr MC sobre lo pendiente |
| Alineaciones | **RotoWire** primaria + API-Football | Scraping ~60-75 min pre-kickoff |
| Lesiones | RotoWire + **GDELT DOC API** (multilingüe, sin key) | GDELT como flag probabilístico, confirmar con lineup oficial |
| Cuotas | **The Odds API** (`soccer_fifa_world_cup`, `regions=eu,uk`) | Capturar apertura + último precio (CLV); de-vig |
| Elo | Recalcular tú mismo con cada FT (K=60) | No depender del ciclo de publicación de eloratings.net |

**Rate limits críticos:** API-Football free = **100 req/día**, The Odds API free = **500 créditos/mes**. **Caché agresiva obligatoria** (parquet/sqlite) + 1 pull de fixtures/día + 1 de lineups por partido cerca del kickoff, o te quedas sin cuota a mitad de grupos.

### Estrategia de amplitud de datos y alineaciones (decisión de diseño)
- **Amplitud:** el dataset `martj42` ya incluye TODOS los internacionales desde 1872 — eliminatorias de las 6 confederaciones, **Copa América, Eurocopa, AFCON, Gold Cup, Copa Asiática, Nations League y amistosos**. Se ingiere todo en un solo CSV; no hay que recolectar torneos por separado.
- **Ponderación > volumen:** con selecciones el riesgo dominante es el **sobreajuste**, no la falta de datos. Cada partido entra ponderado por **(a) recencia** (decaimiento temporal/por nº de partidos) y **(b) importancia** (Mundial > continental > eliminatoria > amistoso, vía el factor K del Elo). Un amistoso de gira con suplentes ≠ una final de Copa América con titulares. Meter "todos los factores" en bruto baja la precisión; usar regularización + selección de features la sube.
- **Alineaciones — distinguir histórico vs. predicción:**
  - *Histórico (quién jugó cada partido pasado):* ROI bajo, costo altísimo (scraping de XIs + name-matching + cientos de parámetros → overfit). La fuerza histórica del plantel se captura mejor y más barato con **Elo + valor de mercado (Transfermarkt)**. Posponer a una extensión de investigación.
  - *Predicción (XI confirmado a T-10):* **ROI altísimo y tractable** (solo necesitas el XI de ese partido). Nivel 1 = valor de plantel Transfermarkt (Fase 3); Nivel 2 = ajuste de λ por titular clave ausente con el XI confirmado (Fase 6); Nivel 3 = modelo player-level histórico solo si sobra tiempo.
- **El mercado integra "todos los factores" gratis:** la línea de cierre de Pinnacle/Betfair ya incorpora alineaciones, lesiones, clima y motivación. La mezcla con el mercado (§4) es el atajo a esos factores sin re-derivarlos ni arriesgar overfit; el modelo solo aporta el edge marginal que el mercado no ve.

### Contexto logístico 2026 (multiplicadores pequeños sobre λ, empezando en 1.0)
Altitud (Azteca ~2240 m, Akron ~1566 m → favorece a México aclimatado), calor húmedo diurno (Dallas/Houston/Miami → tiende a reducir goles), viajes transcontinentales + jet lag. **Segundo orden**, calibrar con datos del propio torneo. Ojo techos retráctiles (clima neutralizado).

---

## 7. Validación y backtesting

- **Walk-forward / `TimeSeriesSplit`** (NUNCA k-fold aleatorio → filtra el futuro). La re-estimación ronda por ronda ES walk-forward natural.
- Backtest sobre **eliminatorias 2026** (mismos planteles) + Mundiales/Euros históricos.
- **Anti-fuga de datos:** toda feature rolling con `shift(1)` por equipo/fecha; evitar doble conteo Elo↔likelihood.
- **Métricas (reportar todas):**
  - **PUNTOS-DE-POLLA simulados** (la métrica final real) vs. baseline de mercado ← el objetivo.
  - **RPS** (estándar 1X2 ordinal), **Brier**, **log-loss** (calibración).
  - **Tasa de marcador exacto** (~8-12% realista) y 1X2 (~50-55%).
  - **CLV (Closing Line Value)** vs. cierre Pinnacle/Betfair: el mejor validador de *proceso*; con 100-200 obs ya distingue suerte de habilidad. Objetivo +2% a +5%.
- **Sanity-checks:** la diagonal de la matriz debe igualar `skellam.pmf(0, λh, λa)`; comparar P(campeón) contra Opta y el mercado.

```python
def rps(probs, outcome):  # probs=[pL,pE,pV] ordinal, outcome in {0,1,2}
    obs = np.zeros(len(probs)); obs[outcome] = 1
    return np.sum((np.cumsum(probs)-np.cumsum(obs))**2)/(len(probs)-1)
```

---

## 8. Plan de implementación por fases

| Fase | Duración | Entregable |
|---|---|---|
| **0. Prerrequisito** | medio día | `g()` rúbrica (✓ hecho) + repo (`numpy, scipy, pandas, statsmodels, httpx`) + caché (parquet/sqlite) + scheduler (APScheduler) |
| **1. Línea base ⚡** | 1-2 días | Cargar `martj42` → Elo propio → mercado de-vigged → **Dixon-Coles (penaltyblog)** → log-pooling → **capa de decisión**. *Esto solo ya es competitivo y permite empezar a jugar la polla.* |
| **2. Robusto** | 3-5 días | Bayesiano jerárquico PyMC (Elo como prior) + matriz vía `sample_posterior_predictive` + τ post-hoc |
| **3. Ensamble + ML** | 2-4 días | XGBoost Poisson estilo Groll + pool equiponderado → stacking |
| **4. Calibración** | 1 día | `CalibratedClassifierCV` (sigmoid→isotonic) + reliability diagrams |
| **5. Monte Carlo** | 2-3 días | 50k rollouts + desempates FIFA + tabla de terceros (refs: `github.com/0xNadr/wc2026`, `github.com/Hicruben/world-cup-2026-prediction-model`) |
| **6. Loop en vivo** | continuo | Ingestor FT + alineaciones + cuotas → re-estima → **refresco T-10** → hoja de pronósticos |

**Prioridad:** terminar la Fase 1 cuanto antes — con el torneo en marcha, cada jornada sin sistema son puntos perdidos.

---

## 9. Estrategia de documentación (para ganar la rúbrica)

La competencia premia documentar el proceso. Construir desde el día 1:
- **Notebooks reproducibles** por capa, con narrativa: por qué Elo-anclado, por qué Dixon-Coles, **por qué `argmax E[puntos]` en vez de la moda** (incluir el ejemplo numérico de §3 — es el argumento estrella).
- **Reproducibilidad:** seed fijo, `requirements.txt`/`environment.yml` con versiones, **snapshots con timestamp** de cuotas y predicciones (demuestra que se re-estimó con datos en vivo).
- **Registro por ronda:** para cada partido guardar `p_modelo`, cuota de cierre de-vigged, marcador enviado, marcador real, puntos obtenidos. Reportar cada ronda: **tus puntos vs. baseline de mercado + RPS + log-loss + CLV%**.
- **Citar técnicas por nombre:** Maher (1982), Dixon-Coles (1997), Karlis-Ntzoufras (2003, Poisson bivariado), Baio-Blangiardo (2010), Groll et al. (random forest híbrido), Constantinou-Fenton (pi-ratings, Dolores), Zeileis (Bookmaker Consensus Model), Shin, Niculescu-Mizil & Caruana (calibración).

---

## 10. Expectativas realistas y riesgos

**Techos de precisión (estado del arte):**
- **RPS 1X2:** modelos buenos ~0.19-0.21; el mercado consenso es el techo práctico ~0.184-0.213. Igualar al mercado ya es éxito notable.
- **Marcador exacto:** el marcador más probable rara vez supera ~7-8% individual; un buen modelo acierta el exacto en **~8-12%** de partidos, el 1X2 en **~50-55%**. *No se puede acertar la mayoría de marcadores — la estrategia es maximizar puntos esperados, no aciertos.*
- **Baseline a vencer:** el Bookmaker Consensus Model. Si tu RPS no baja de ~0.20-0.21, usa directamente las cuotas. El modelo solo añade valor si bate el cierre (medir con CLV).

**Mito a evitar — "más datos = predicción perfecta":** falso. El fútbol tiene **azar irreducible** (pocos goles, un desvío decide partidos). El techo lo marca el mercado de apuestas, que con TODOS los datos del mundo solo logra ~50-55% en 1X2 y ~8-12% en exacto. Los datos tienen **rendimientos decrecientes**: fuerza de equipo (Elo) + forma + mercado ≈ 90% de la señal alcanzable; agregar más variables crudas con datos escasos de selecciones **sobreajusta y empeora**. El objetivo no es predecir perfecto (imposible) sino **estimar la probabilidad tan bien como el mercado y ganar por la capa de decisión** (§3).

**Factores "blandos" (prensa, conflicto de vestuario, motivación):** sí influyen, PERO (1) el mercado de cierre **ya los tiene en el precio** — leer la línea a T-10 los hereda gratis; meterlos a mano arriesga **doble conteo y sobre-corrección**; (2) las narrativas de prensa son ruidosas (una "crisis" a veces hunde y a veces galvaniza). Incorporarlos por niveles: **(1)** hechos duros (titular confirmado fuera, suspensión) → flag → ajuste de λ [alta prioridad]; **(2)** el mercado como integrador de lo blando vía log-pooling [alta]; **(3)** sentimiento/narrativa vía NLP (GDELT) → señal experimental de peso pequeño, validar contra overfit [baja]. Regla: *ride the market, don't fight it* — el edge propio está en partidos de bajo perfil + la capa de decisión, no en tener más datos que el mercado.

**Meta-estrategia de varianza:** ahora (pronto en el torneo, 8 pts atrás del líder con ~100 partidos por jugar) → **maximización pura de E[puntos]** (la ley de los grandes números caza al líder, cuyos 20 pts vienen de 2 exactos = suerte no repetible). Solo si se llega al final muy atrás con pocos partidos → inyectar varianza (arriesgar marcadores exactos) para remontar.

| Riesgo | Mitigación |
|---|---|
| **Enviar moda/media en vez de `argmax E[puntos]`** (el error más caro) | Implementar la capa §3; verificar contra el ejemplo numérico |
| Sobreajuste (pocos datos de selecciones) | Elo-anclado, regularización, equiponderado al inicio, walk-forward |
| Probabilidades descalibradas | Platt→isotónica obligatorio antes de decidir |
| Eventos de cola (favoritos caen en KO) | No infra-poner probabilidad a sorpresas; varianza enorme en eliminatorias |
| Bugs en desempates FIFA / tabla de terceros | Dos comparadores distintos (H2H en grupo vs. GD global entre terceros); tests |
| Fragilidad de scraping | Validación de esquema + fallbacks (espejos Kaggle, openfootball) |
| Mismatch de nombres (Czechia/Chequia, Korea Republic…) | Normalización unicode + `former_names.csv` + códigos FIFA/ISO |
| Rate limits agotados | Caché parquet/sqlite + recalcular Elo localmente |
| Re-verificación de resultados en vivo | Fijar solo FT confirmado por FIFA oficial |

---

## Resultados de la Fase 1 (backtest honesto walk-forward)

Modelo entrenado **solo** con partidos anteriores a 2022-01-01, prediciendo **4.257 partidos posteriores** (2022–2025) con Elo pre-partido — out-of-sample real, sin leakage. Aún **sin cuotas de mercado**.

| Métrica | Todos (n=4.257) | Competitivos (n=3.192, ~como el Mundial) |
|---|---|---|
| **Puntos/partido — ARGMAX E[pts]** | **4.774** | **4.820** |
| Puntos/partido — MODA (marcador más probable) | 4.275 | 4.288 |
| **Ganancia de la capa de decisión** | **+0.499 (+11.7%)** | **+0.531 (+12.4%)** |
| Marcador exacto | 13.5% | 13.7% |
| Acierto 1X2 | 59.7% | 60.7% |
| RPS (menor = mejor) | 0.1724 | 0.1706 |

**Hallazgo estrella (validación de la tesis):** enviar el `argmax E[puntos]` en vez de la moda rinde **~12% más puntos con el MISMO modelo**. Sobre 104 partidos ≈ **+55 puntos gratis** solo por la capa de decisión. Es el diferenciador que los rivales no implementan.

**Honestidad sobre las cifras absolutas:** 60% de acierto 1X2, 13.5% de exacto y RPS 0.17 están *favorecidos* por la muestra internacional amplia (muchos duelos desparejos fáciles: eliminatorias y amistosos con goleadas predecibles). En el Mundial, entre las 48 mejores selecciones y en eliminatorias, los partidos son **más parejos → esperar acierto y RPS algo peores** que estos. El número transferible y robusto es la **ventaja relativa de la capa de decisión (+12%)**, no la precisión absoluta. El benchmark real (vencer al mercado) se mide con CLV en la Fase 2.

Scripts: `backtest.py` (estos números), `upcoming.py` (hoja de los 64 próximos partidos → `data/pronosticos_proximos.csv`), `predict.py` (ilustración jornada 1), `tests/` (rúbrica validada contra los 12 pts reales del usuario).

---

## Resultados de las Fases A-D (implementadas y validadas)

### Fase A — Calibración
Se probaron temperature scaling e isotónica sobre datos out-of-sample (ajuste 2022-2023, evaluación 2024-2025). **Temperatura óptima = 1.009 (≈1.0)** → el modelo Elo+Poisson **ya está bien calibrado**; isotónica empeoró (sobreajuste). **Decisión: no aplicar calibración** (resultado científico válido). El framework (`calibrate.py`, auto-selección) queda listo por si un modelo futuro la necesita.

### Fase D — Ensamble y bayesiano (backtest competitivo, n=3.192)
| Modelo | pts/partido | exacto | 1X2 | RPS |
|---|---|---|---|---|
| **Dixon-Coles (Elo)** ⭐ | **4.820** | 13.7% | 60.7% | **0.1706** |
| ML (HistGradientBoosting) | 4.771 | 12.7% | 60.8% | 0.1706 |
| Bayesiano jerárquico | 4.146 | 11.5% | 50.7% | 0.2365 |
| Ensamble DC+ML+Bay | 4.832 | 13.8% | 60.8% | 0.1773 |
| Ensamble DC+ML | 4.808 | 13.5% | 60.7% | 0.1704 |

**Hallazgo:** las diferencias son ruido (±0.01 pts). **El Dixon-Coles anclado a Elo ya es óptimo**; ML/bayesiano/ensamble no lo mejoran significativamente — el anclaje a Elo ya da el beneficio de partial-pooling que persigue el jerárquico, y este sin Elo discrimina peor (RPS 0.24). **Decisión: DC como modelo por defecto** (mejor punto + mejor calibración + más simple + más rápido). Los 4 modelos quedan implementados y disponibles vía `build(kind=...)`. En producción el mercado domina la mezcla (70%), así que el modelo base importa aún menos. *(PyMC MCMC completo se documenta como upgrade opcional; no aportó valor sobre Elo-anclado para justificar la dependencia pesada.)*

### Fase C — Monte Carlo del torneo
Simulación de 20.000 torneos (grupos derivados del fixture, desempates pts/GD/GF, 8 mejores terceros, eliminatorias por siembra de Elo). Salida: P(avance)/P(grupo)/P(semis)/P(final)/P(título) por equipo (`simulate.py` → `data/simulacion_torneo.csv`). Top título: España ~32%, Argentina ~22%, Francia ~12%. *(Solo-modelo; algo concentrado vs. mercado — mezclar la sim con cuotas y usar el bracket oficial es refinación.)*

### Fase B — Loop en vivo T-10
`live.py` junta las tres señales más afiladas a T-10: modelo + línea de mercado más reciente + **alineación confirmada** (ajuste de λ por baja de titular clave, `wc2026/lineups.py`). Validado: sacar un atacante clave (−22% λ) cambió la predicción óptima de 1-1 a 0-1. Las bajas se ingresan en `data/lineup_adjustments.json` (manual); el fetch automático vía API-Football queda enchufable (requiere su key). **Ideal: correr entre T-60 y T-10** (alineaciones salen ~60 min antes; Polla Ya edita hasta T-10).

---

## Apéndice — Estado de resultados al 13 jun 2026 (verificar contra FIFA oficial antes de fijar)
Jornada 1 confirmada (≥2 fuentes): **México 2-0 Sudáfrica · Corea 2-1 Chequia · Canadá 1-1 Bosnia · Qatar 1-1 Suiza · USA 4-1 Paraguay** (el 4-1 confirmado por el puntaje real obtenido en la polla, no 3-0). Partidos del 13 jun tarde/noche (Brasil-Marruecos, Haití-Escocia, Australia-Turquía): tratar como pendientes — NO hardcodear.

*Documento generado a partir de investigación multi-agente (workflow wf_32986c7f-9df). Próximo paso sugerido: implementar Fase 1.*
