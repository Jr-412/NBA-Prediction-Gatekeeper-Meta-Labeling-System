# NBA Prediction Gatekeeper & Meta-Labeling System

> **GitHub About / Descripción sugerida (ES):**  
> Sistema MLOps end-to-end para la NBA basado en Meta-Labeling y clasificación selectiva con abstención. Evalúa pronósticos deportivos en tiempo real con calibración isotónica, incertidumbre por ensamble, features Point-in-Time sin fuga de datos y explicabilidad SHAP (`red_flags`).
>
> **GitHub About / Suggested Description (EN — ≤ 350 chars):**  
> End-to-end NBA Data Engineering & MLOps platform using two-stage Meta-Labeling (selective classification with abstention). Features strict point-in-time SQL/dbt pipelines, walk-forward validation, isotonic calibration, LightGBM risk filtering, SHAP red-flag explanations, FastAPI, Streamlit, Prefect & Evidently AI.
>
> **Suggested GitHub Topics:**  
> `nba` `mlops` `meta-labeling` `selective-classification` `lightgbm` `shap` `dbt` `polars` `mlflow` `fastapi` `streamlit` `prefect` `evidently-ai` `postgresql`

---

## ¿Qué hace este proyecto?

En lugar de forzar predicciones en todos los partidos de la jornada, **NBA Prediction Gatekeeper** implementa una arquitectura de **Meta-Labeling en dos etapas** para detectar y filtrar pronósticos de alto riesgo:

1. **Modelo 1 (Base):** Regresión Logística calibrada entrenada con validación temporal *walk-forward* sobre diferencias de rating Elo, localía, *Net Rating* reciente y descanso.
2. **Modelo 2 (Gatekeeper / Filtro de Riesgo):** Clasificador **LightGBM** entrenado exclusivamente sobre predicciones *out-of-fold* orientadas en perspectiva `pick` vs `opponent`, con **calibración isotónica** y un **ensamble *bootstrap*** para estimar incertidumbre.
3. **Explicabilidad y Copiloto:** Traduce los valores **SHAP** positivos más altos en `red_flags` legibles y expone decisiones (`APPROVED`, `CAUTION`, `REJECTED`), `failure_risk_score` y banda de confianza (`High`, `Medium`, `Low`) vía **FastAPI** y **Streamlit**.

---

## Reglas de Diseño (No Negociables)

- **Cero Fuga de Datos (*Point-in-Time*):** Todas las métricas se calculan estrictamente con juegos finalizados antes de la fecha $t$ (`ROWS BETWEEN N PRECEDING AND 1 PRECEDING`).
- **Perspectiva `pick` vs `opponent`:** Las *features* del filtro siempre representan al equipo elegido frente a su rival.
- **Validación *Walk-Forward*:** Sin `train_test_split` aleatorio; el Modelo 2 entrena únicamente sobre errores fuera de muestra del Modelo 1.
- **Calibración + Incertidumbre:** Probabilidades calibradas isotónicamente + desviación estándar de ensamble *bootstrap*.
- **Manejo realista de lesiones:** Reportes diarios en producción (ESPN / NBA oficial) y aproximación histórica por ausencias de rotación en los últimos 10 juegos.

---

## Stack Tecnológico

| Capa | Herramientas |
| :--- | :--- |
| **Lenguaje y Dependencias** | Python 3.11+, `uv` |
| **Ingesta y Validación** | `nba_api`, `httpx`, `pdfplumber`, `pydantic` v2 |
| **Data Warehouse** | PostgreSQL 16 (`bronze`, `silver`, `gold`, `monitoring`) |
| **Transformación y Calidad** | `dbt-core` (`dbt-postgres`), `polars` |
| **ML y Explicabilidad** | `scikit-learn`, `lightgbm`, `shap`, MLflow |
| **Serving y UI** | FastAPI, Uvicorn, Streamlit |
| **Orquestación y Monitoreo** | Prefect, Evidently AI |
| **CI / Calidad** | Docker Compose, `pytest`, `ruff`, GitHub Actions |

---

## Inicio Rápido (Fase 1 — Infraestructura Base)

1. **Configurar variables de entorno:**
   ```bash
   cp .env.example .env
   ```

2. **Levantar PostgreSQL 16 y MLflow:**
   ```bash
   docker compose up -d postgres mlflow
   ```
   - PostgreSQL queda disponible en `localhost:5432` con los esquemas `bronze`, `silver`, `gold`, `monitoring` y la base `mlflow_db`.
   - La interfaz web de MLflow responde en [http://localhost:5000](http://localhost:5000).

3. **Instalar dependencias Python con `uv`:**
   ```bash
   uv sync
   ```
