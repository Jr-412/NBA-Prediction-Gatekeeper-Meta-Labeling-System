# Plan de Implementación Paso a Paso — NBA Prediction Gatekeeper

Este documento detalla la ejecución técnica de las **7 fases** definidas en `PROJECT_CONTEXT.md`. Cada fase incluye sus objetivos, tareas concretas y criterios de aceptación para validar que el bloque funciona antes de avanzar al siguiente.

---

## HITO 1: Datos y Modelado (Core)

### Fase 1: Infraestructura base, repositorio y entorno Docker
**Objetivo:** Dejar lista la estructura del proyecto, la base de datos con sus esquemas y el servidor de MLflow ejecutándose localmente.

**Paso a paso:**
1. Inicializar el proyecto con `uv init` y configurar `pyproject.toml` con las dependencias base (`psycopg[binary]`, `sqlalchemy`, `pydantic`, `pydantic-settings`, `polars`, `nba_api`, `httpx`, `pdfplumber`, `dbt-postgres`, `scikit-learn`, `lightgbm`, `shap`, `mlflow`, `fastapi`, `uvicorn`, `streamlit`, `prefect`, `evidently`) y dependencias de desarrollo (`pytest`, `ruff`, `httpx`).
2. Crear la estructura de carpetas exacta definida en `PROJECT_CONTEXT.md`.
3. Crear `sql/init_schemas.sql` para inicializar automáticamente los esquemas `bronze`, `silver`, `gold` y `monitoring` en PostgreSQL, además de la base de datos separada `mlflow_db` para el tracking server.
4. Escribir `docker-compose.yml` con los servicios iniciales:
   * `postgres` (PostgreSQL 16 con volumen persistente y montaje de `init_schemas.sql`).
   * `mlflow` (servidor MLflow apuntando a `mlflow_db` y volumen local para artefactos).
5. Crear `src/config.py` usando `pydantic-settings` para leer credenciales y URLs desde `.env` (incluir `.env.example` en el repo).

**Criterio de aceptación:**
* `docker compose up -d postgres mlflow` levanta sin errores.
* Es posible conectarse a PostgreSQL y ver los 4 esquemas creados.
* La interfaz de MLflow responde en `http://localhost:5000`.

---

### Fase 2: Ingesta histórica e incremental hacia `bronze`
**Objetivo:** Poblar la capa `bronze` con 5 temporadas históricas completas y construir el pipeline de actualización diaria (resultados, calendario y lesiones).

**Paso a paso:**
1. Definir contratos de entrada con **Pydantic v2** en `src/ingestion/schemas.py` para:
   * `TeamGameRaw` (partido y *box score* de equipo).
   * `PlayerBoxscoreRaw` (*box score* por jugador y minutos).
   * `ScheduleGameRaw` (partidos programados del día).
   * `InjuryReportRaw` (jugador, equipo, estado `Out` / `Doubtful` / `Questionable`, fecha/hora de reporte).
2. Crear `src/ingestion/backfill.py`:
   * Descargar las últimas 5 temporadas regulares usando `nba_api` (`LeagueGameFinder` / `BoxScoreTraditionalV2` o `PlayerGameLogs`).
   * Implementar *rate limiting* (pausas de 0.6–1.2 s), manejo de *timeouts* y reintentos con *exponential backoff*.
   * Hacer cargas idempotentes (`ON CONFLICT DO NOTHING` o `UPSERT`) en `bronze.games_raw` y `bronze.player_boxscores_raw`.
3. Crear `src/ingestion/daily_sync.py`:
   * Extraer resultados de la jornada anterior y actualizar `bronze.games_raw` y `bronze.player_boxscores_raw`.
   * Extraer el calendario de hoy en `bronze.schedule_today`.
4. Crear `src/ingestion/injuries.py`:
   * Consultar el endpoint JSON de lesiones de ESPN (y opcionalmente parser PDF del reporte oficial de la NBA con `pdfplumber`).
   * Guardar el snapshot con `fetched_at` en `bronze.injuries_raw`.

**Criterio de aceptación:**
* `bronze.games_raw` y `bronze.player_boxscores_raw` contienen 5 temporadas completas sin duplicados por `(game_id, team_id)` o `(game_id, player_id)`.
* Re-ejecutar `daily_sync.py` dos veces seguidas no duplica registros.

---

### Fase 3: Transformación *Point-in-Time* y Feature Store (`silver` y `gold`)
**Objetivo:** Construir las variables de fuerza base y de riesgo/inestabilidad garantizando cero fuga de datos.

**Paso a paso:**
1. Inicializar el proyecto **dbt Core** en `dbt_nba/` conectado al PostgreSQL local.
2. **Capa `silver` (limpieza y estandarización):**
   * `stg_games`: normalizar fechas, IDs de equipos, indicador de localía, margen de puntos y métricas avanzadas por partido (*Offensive Rating*, *Defensive Rating*, *Net Rating*, *Pace*, *eFG%*, *3P%*).
   * `stg_player_games`: limpiar minutos jugados, *plus-minus* y aporte neto por jugador.
   * `stg_injuries_latest`: obtener el reporte de lesiones más reciente por equipo y fecha.
3. **Cálculo de Rating Elo en Python/Polars (`src/features/elo.py`):**
   * Recorrer `silver.stg_games` en orden cronológico estricto.
   * Registrar `elo_pre_game` antes de actualizar el rating con el resultado del partido.
   * Aplicar regresión a la media al inicio de cada nueva temporada (ej. $75\%$ Elo final anterior $+ 25\%$ base $1500$).
   * Persistir en `silver.team_elo_history`.
4. **Capa `gold` (ventanas *Point-in-Time* en dbt):**
   * `gold.team_features_pit`: usar *window functions* estrictamente pasadas (`ROWS BETWEEN N PRECEDING AND 1 PRECEDING`) para calcular:
     * Fuerza base: `elo_pre_game`, `net_rating_l5/l10/l20`, `pace_l10`, `efg_pct_l10`, `win_pct_season_to_date`.
     * Fatiga: `days_rest`, `is_back_to_back`, `games_in_last_4_days`, `is_high_altitude_away` (visita a DEN/UTA).
     * Inestabilidad y espejismos: `three_pt_pct_l5 - three_pt_pct_season` (regresión a la media), desviación estándar del margen de puntos en los últimos 10 juegos.
     * Lesiones / Ausencias: calcular el impacto promedio de los jugadores regulares de los últimos 10 partidos que no jugaron (histórico) o están `Out`/`Questionable` (hoy) -> `missing_impact_score` y `questionable_impact_score`.
   * `gold.matchup_features`: unir ambos equipos por `game_id` generando las diferencias y *mismatches* (ofensiva interior vs defensa interior, pérdidas vs robos).
5. **Pruebas de calidad en dbt y `pytest`:**
   * Tests de dbt: `not_null`, `unique`, rangos válidos.
   * Test crítico anti-leakage: verificar que las estadísticas móviles del partido 1 de un equipo sean `NULL` o usen solo priors, y que modificar el resultado de un partido en fecha $t$ no altere ninguna *feature* de fecha $\le t$.

**Criterio de aceptación:**
* `dbt run` y `dbt test` pasan al 100%.
* El test unitario anti-leakage en `tests/test_leakage.py` pasa sin fallos.

---

### Fase 4: Modelo 1 (*Walk-Forward*) y Dataset de Meta-Labeling
**Objetivo:** Generar predicciones base estrictamente fuera de muestra y transformar el dataset a la perspectiva `pick` vs `opponent`.

**Paso a paso:**
1. Crear `src/training/train_model1.py`:
   * Definir el **Modelo 1** (Regresión Logística calibrada sobre `elo_diff`, `is_home`, `net_rating_l10_diff`, `days_rest_diff`).
   * Implementar validación temporal expansiva (*walk-forward*):
     * Fold 1: entrenar temporadas 1–2 $\rightarrow$ predecir temporada 3.
     * Fold 2: entrenar temporadas 1–3 $\rightarrow$ predecir temporada 4.
     * Fold 3: entrenar temporadas 1–4 $\rightarrow$ predecir temporada 5.
   * Registrar métricas de cada fold (Log-Loss, Brier Score, Accuracy) en **MLflow**.
   * Entrenar el Modelo 1 final con las 5 temporadas completas y registrarlo en MLflow como `nba_base_model`.
2. Crear `src/training/build_meta_dataset.py`:
   * Tomar **únicamente** las predicciones *out-of-fold* (temporadas 3, 4 y 5).
   * Para cada partido, definir `picked_team` como el equipo favorecido por el Modelo 1 (y opcionalmente generar filas simétricas del lado contrario para que el Gatekeeper también aprenda a evaluar picks *underdog* ingresados por usuarios).
   * Reorientar todas las columnas a perspectiva `pick` vs `opponent` (`pick_is_home`, `pick_is_back_to_back`, `pick_missing_impact`, `pick_3p_overperformance`, `model1_prob_for_pick`, etc.).
   * Crear la variable objetivo binaria: $y_{meta} = 1$ si `picked_team` perdió (mal pronóstico), $y_{meta} = 0$ si ganó.
   * Guardar el dataset listo en `gold.meta_training_dataset`.

**Criterio de aceptación:**
* El Modelo 1 tiene un Accuracy realista (~63%–68%) y Brier Score mejor que la heurística de localía.
* `gold.meta_training_dataset` contiene únicamente predicciones fuera de muestra sin columnas que revelen el resultado final.

---

### Fase 5: Modelo 2 (Filtro de Riesgo), Calibración y SHAP
**Objetivo:** Entrenar el clasificador de riesgo de fallo, calibrarlo, cuantificar incertidumbre y generar explicaciones automáticas.

**Paso a paso:**
1. Crear `src/training/train_gatekeeper.py`:
   * Dividir `gold.meta_training_dataset` temporalmente (ej. temporadas 3–4 para entrenamiento/calibración, temporada 5 como test final intacto).
   * Entrenar un modelo **LightGBM** que prediga $P(y_{meta} = 1 \mid X_{pick})$.
   * Aplicar **Calibración Isotónica** (`CalibratedClassifierCV` o calibración sobre conjunto de validación temporal) para obtener un `failure_risk_score` real.
   * Entrenar un ensamble *bootstrap* de 5–10 modelos LightGBM para medir la desviación estándar de la predicción por partido y asignar `confidence_band` (`High`, `Medium`, `Low`).
2. **Evaluación de negocio (Curva Riesgo-Cobertura):**
   * Calcular la tasa de acierto restante al descartar el 10%, 20%, 30%, 40% y 50% de los partidos con mayor `failure_risk_score`.
   * Comparar esta curva contra un filtro ingenuo (descartar partidos por menor diferencia de récord/Elo).
   * Definir umbrales de decisión (`APPROVED`, `CAUTION`, `REJECTED`).
3. **Explicabilidad con SHAP:**
   * Construir un `shap.TreeExplainer` sobre el modelo base de LightGBM y validar que los valores SHAP identifiquen correctamente factores de riesgo (fatiga, lesiones, regresión de triples).
4. **Registro en MLflow:**
   * Registrar el Modelo 2, el calibrador, los modelos del ensamble, los umbrales y los gráficos de calibración y Riesgo-Cobertura en MLflow bajo `nba_gatekeeper_model` (etiqueta `production`).

**Criterio de aceptación:**
* El filtro supera al filtro ingenuo en la curva Riesgo-Cobertura sobre la temporada 5 de prueba.
* El `Brier Score` mejora después de aplicar la calibración isotónica.
* Todos los artefactos quedan registrados y recuperables desde MLflow.

---

## HITO 2: Producto Gatekeeper

### Fase 6: API Gatekeeper (FastAPI) e Interfaz Copiloto (Streamlit)
**Objetivo:** Exponer el sistema como un servicio usable en tiempo real y ofrecer una interfaz visual para probarlo.

**Paso a paso:**
1. **Servicio de Inferencia (`src/api/`):**
   * Al iniciar FastAPI, cargar `nba_base_model` y `nba_gatekeeper_model` desde MLflow.
   * Implementar un módulo `src/api/explainer.py` que tome los 3 valores SHAP positivos más altos (los que más empujan el riesgo de fallo hacia arriba) y los traduzca a frases legibles en español/inglés para `red_flags`.
   * Crear endpoint `POST /evaluate-pick`:
     * Input: `{ "game_id": "...", "picked_team": "LAL" }`.
     * Flujo: consulta *features* actuales en `gold` + lesiones de hoy, transforma a perspectiva `pick vs opponent`, ejecuta Modelo 1 $\rightarrow$ Modelo 2 $\rightarrow$ calibración + ensamble + SHAP.
     * Output: `decision`, `failure_risk_score`, `confidence_band`, `model1_prob`, `red_flags`.
   * Crear endpoint `GET /daily-slate`: evalúa automáticamente todos los partidos de `bronze.schedule_today` y devuelve la cartelera clasificada.
   * Persistir cada evaluación en `monitoring.predictions_log` (con `timestamp`, `game_id`, `picked_team`, `failure_risk_score`, `decision`, `source` = `auto` o `user`).
2. **Interfaz Streamlit (`src/ui/app.py`):**
   * Pestaña 1 (**Cartelera del Día**): consume `GET /daily-slate` y muestra partidos aprobados, en precaución y bloqueados.
   * Pestaña 2 (**Validador Copiloto**): permite elegir un partido de hoy y un equipo, llama a `POST /evaluate-pick` y muestra el semáforo de riesgo junto con las `red_flags`.
   * Pestaña 3 (**Monitoreo en Vivo**): consulta `monitoring` para mostrar métricas acumuladas de la temporada.
3. **Dockerización:**
   * Agregar `Dockerfile.api`, `Dockerfile.ui` y sumar ambos servicios a `docker-compose.yml`.
   * Escribir pruebas de contrato en `tests/test_api.py` usando `TestClient`.

**Criterio de aceptación:**
* `docker compose up` levanta Postgres, MLflow, FastAPI y Streamlit simultáneamente.
* `POST /evaluate-pick` responde en menos de 500 ms con un JSON válido y `red_flags` coherentes.

---

## HITO 3: Operación MLOps

### Fase 7: Orquestación diaria, Auditoría Matutina, Drift y CI
**Objetivo:** Automatizar el ciclo de vida diario y garantizar calidad continua del código y de los datos.

**Paso a paso:**
1. **Flujo Pre-Partido (`flows/pre_game_flow.py` con Prefect):**
   * Programado 90 minutos antes del primer partido del día.
   * Tareas: `sync_injuries` $\rightarrow$ `dbt run` $\rightarrow$ `dbt test` $\rightarrow$ llamar a `GET /daily-slate` para registrar las decisiones del día.
2. **Flujo de Auditoría Matutina (`flows/morning_audit_flow.py` con Prefect):**
   * Programado cada mañana.
   * Tareas: `daily_sync` (marcadores finales de anoche) $\rightarrow$ cruzar resultados reales contra `monitoring.predictions_log` $\rightarrow$ guardar métricas diarias en `monitoring.daily_performance` (tasa de acierto en `APPROVED` vs tasa de fallo en `REJECTED`, Brier Score acumulado).
3. **Monitoreo de Data Drift (`flows/drift_report.py` con Evidently AI):**
   * Comparar semanalmente la distribución de *features* de la temporada actual en `gold` contra el dataset de entrenamiento.
   * Generar un reporte HTML/JSON de *drift* y disparar una alerta en logs si más del 20% de las *features* clave presentan *drift* significativo.
4. **Integración Continua (`.github/workflows/ci.yml`):**
   * Configurar GitHub Actions para ejecutar automáticamente en cada *push* o *Pull Request*:
     * `ruff check .` (linting y formato).
     * `pytest tests/` (pruebas unitarias, anti-leakage y contratos de API).

**Criterio de aceptación:**
* Ambos flujos de Prefect se ejecutan manualmente de principio a fin sin errores y actualizan `monitoring.daily_performance`.
* El reporte de Evidently AI se genera correctamente y el workflow de GitHub Actions pasa en verde.
