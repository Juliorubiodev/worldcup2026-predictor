# Predicción del Mundial 2026

Sistema de predicción de marcadores para la Copa Mundial 2026, optimizado para la rúbrica
de **Polla Ya** (5 ganador / 2 goles local / 2 goles visitante / 1 diferencia, máx 10).

Idea central: no se predice el marcador *más probable*, sino el que **maximiza los puntos
esperados** bajo la rúbrica (capa de decisión). Ver [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md).

**Resultado:** lo usé en una porra de Polla Ya con otros desarrolladores y quedé 1.º.

**Backtest** (sin cuotas de mercado, con una muestra internacional amplia, así que es optimista): acierta el
ganador o el empate en el 60,7 % de los partidos y el marcador exacto en el 13,7 %; RPS de 0,17.

## Puesta en marcha

```bash
pip install -r requirements.txt

python server.py          # ← dashboard web en http://localhost:8000 (se actualiza solo)
#  o con Docker: copia .env.example como .env y ejecuta docker compose up -d
```

El servidor hace **todo solo**: se auto-refresca (datos + cuotas + simulación) y muestra el
dashboard con próximos partidos + marcador óptimo + probabilidades + simulación del torneo +
posiciones de grupos.

### CLI opcional (`wc.py`) para tareas manuales
```bash
python wc.py predict              # hoja de pronósticos (hoy + mañana)
python wc.py predict --all        # todo el torneo
python wc.py sim                  # simulación del torneo
python wc.py backtest             # backtest honesto (capa de decisión vs moda)
python wc.py compare              # Dixon-Coles vs ML vs bayesiano vs ensamble
python wc.py calibrate            # ajusta/selecciona calibración
python wc.py serve                # = python server.py
```

## Estructura

```
server.py          servidor web + scheduler (el ÚNICO proceso de la VPS)
wc.py              CLI único para tareas manuales
webapp/index.html  dashboard
Dockerfile, docker-compose.yml

wc2026/            paquete (librería interna, no se ejecuta directo)
  data.py          carga + cacheo del dataset (auto-refresco)
  elo.py           ratings Elo por importancia
  model.py         Dixon-Coles anclado a Elo
  ml_model.py / hier_model.py / ensemble.py   modelos alternativos (Fase D)
  market.py / odds.py     de-vig + log-pooling / feed The Odds API
  calibration.py   calibración (auto-selección)
  decision.py      rúbrica 5/2/2/1 + capa de decisión
  monte_carlo.py   simulación del torneo (condiciona en resultados reales)
  lineups.py       ajuste de λ por alineación
  reports.py       generación de pronósticos + posiciones
  validation.py    backtest / comparación / calibración
  pipeline.py      orquestador
tests/             tests (validados contra resultados reales)
data/              caché, API key, ajustes y salidas (no se sube a git)
```

## Configuración
- **Cuotas:** API key de [The Odds API](https://the-odds-api.com) en `data/odds_api_key.txt` o `ODDS_API_KEY`.
- **Alineaciones:** copia `data/lineup_adjustments.example.json` a `data/lineup_adjustments.json`.

## Pruebas

```bash
pip install pytest
python -m pytest
```
