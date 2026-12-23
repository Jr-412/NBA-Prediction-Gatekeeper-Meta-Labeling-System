# NBA Prediction Gatekeeper & Meta-Labeling System

## 1. Propósito del Documento
Este documento provee el contexto técnico, arquitectónico y de negocio necesario para asistir en la programación del proyecto **NBA Prediction Gatekeeper**. Define el problema, las reglas estrictas de modelado (especialmente prevención de fuga de datos), el stack tecnológico, la estructura del repositorio y el mapa de fases.

---

## 2. Resumen del Proyecto: Qué se busca hacer
El objetivo es construir una plataforma de **Ingeniería de Datos y MLOps de extremo a extremo** enfocada en la NBA que funcione como un **sistema de filtración de malos pronósticos (clasificación selectiva con abstención)**.

En lugar de obligar a un modelo a predecir un ganador en todos los partidos de la jornada, el sistema combina dos arquitecturas:
1. **Meta-Labeling (Dos etapas):** Un modelo base simple (Modelo 1) propone pronósticos históricos y diarios. Un segundo modelo (Modelo 2 - Filtro de Riesgo) aprende a detectar cuándo esos pronósticos tienen alta probabilidad de fallar.
2. **Gatekeeper / Copiloto (Validador de Pronósticos):** En producción, el Modelo 2 se expone vía API para evaluar tanto los partidos de la jornada automática como cualquier pronóstico ingresado por un usuario externo, devolviendo una decisión (`APPROVED`, `CAUTION`, `REJECTED`), una probabilidad calibrada de fallo, una banda de confianza y las banderas rojas (`red_flags`) explicadas con SHAP.

---

## 3. Reglas Arquitectónicas y de Diseño (CRÍTICAS)
Cualquier agente o desarrollador que escriba código en este repositorio **debe respetar** estas 5 reglas no negociables:

1. **Cero Fuga de Datos (*Point-in-Time* estricto):** Toda variable estadística para un partido en la fecha $t$ debe calcularse usando **exclusivamente** partidos finalizados antes de la fecha $t$ (en SQL: `ROWS BETWEEN N PRECEDING AND 1 PRECEDING`). Nunca usar promedios de temporada completa.
2. **Perspectiva `pick` vs `opponent`:** Todas las *features* que alimentan al Modelo 2 (Filtro) deben estar orientadas al equipo elegido (`pick`) frente a su rival (`opponent`), no como `home` vs `away` (por ejemplo: `pick_is_home`, `pick_is_back_to_back`, `pick_missing_impact`, `pick_3p_overperformance`). Esto permite que el filtro entrenado sobre el Modelo 1 evalúe cualquier pronóstico de usuario en producción.
3. **Entrenamiento *Out-of-Fold* Temporal (Walk-Forward):** Prohibido usar `train_test_split` aleatorio. El Modelo 1 debe generar predicciones fuera de muestra (*walk-forward* por temporadas) para construir el dataset de entrenamiento del Modelo 2; de lo contrario, el filtro aprenderá sobre errores artificialmente bajos.
4. **Calibración + Incertidumbre:** Las salidas del Modelo 2 deben pasar por calibración de probabilidades (*Isotonic Regression*) y un ensamble (*bootstrapping*) para reportar tanto el `failure_risk_score` calibrado como la banda de confianza (`High`, `Medium`, `Low`).
5. **Manejo Realista de Lesiones:** En producción se ingesta el reporte de lesiones del día (NBA oficial / ESPN). En histórico (5 temporadas), las ausencias se aproximan comparando jugadores regulares de los últimos 10 partidos contra quienes efectivamente jugaron ese día, cuantificando el impacto neto perdido (`pick_missing_impact`).

---

## 4. Stack Tecnológico

| Capa | Herramienta | Rol en el sistema |
| :--- | :--- | :--- |
| **Lenguaje y Gestor** | Python 3.11+, `uv` | Desarrollo principal y gestión reproducible de dependencias |
| **Ingesta y Contratos** | `nba_api`, `httpx`, `pdfplumber`, `pydantic` v2 | Extracción de estadísticas y lesiones con validación estricta de esquemas |
| **Base de Datos / DW** | PostgreSQL 16 (Docker) | Almacenamiento por capas: esquemas `bronze`, `silver`, `gold` y `monitoring` |
| **Transformación y Calidad** | `dbt-core` (SQL) + `polars` | Ventanas *point-in-time*, tests de integridad de datos y cálculo iterativo de Elo |
| **ML y Explicabilidad** | `scikit-learn`, `lightgbm`, `shap` | Modelo 1 (Logística/Elo), Modelo 2 (LightGBM calibrado) y `red_flags` vía SHAP |
| **Tracking y Registry** | MLflow | Versionado de modelos, artefactos, calibradores y métricas de negocio |
| **Serving y UI** | FastAPI + Streamlit | API REST Gatekeeper (`/evaluate-pick`, `/daily-slate`) e interfaz visual |
| **Orquestación y Monitoreo** | Prefect + Evidently AI | Flujos diarios pre-partido/auditoría matutina y detección de *data drift* |
| **Infraestructura y CI** | Docker Compose, `pytest`, `ruff`, GitHub Actions | Contenerización local, linting y pruebas automatizadas |

---

## 5. Estructura del Repositorio

```text
nba-gatekeeper/
├── docker-compose.yml          # PostgreSQL, MLflow, API, UI
├── pyproject.toml              # Dependencias gestionadas con uv y config de ruff/pytest
├── PROJECT_CONTEXT.md          # Este documento
├── IMPLEMENTATION_PLAN.md      # Plan detallado paso a paso por fases
├── sql/
│   └── init_schemas.sql        # Creación de esquemas bronze, silver, gold, monitoring
├── src/
│   ├── config.py               # Variables de entorno y configuración centralizada
│   ├── ingestion/              # Backfill 5 temporadas, carga diaria y parser de lesiones
│   ├── features/               # Cálculo secuencial de rating Elo en Polars
│   ├── training/               # Walk-forward Modelo 1, dataset Meta-Labeling, Modelo 2 + SHAP
│   ├── api/                    # Servicio FastAPI, esquemas Pydantic y traductor de SHAP a red_flags
│   └── ui/                     # Aplicación Streamlit (Copiloto + Dashboard de monitoreo)
├── dbt_nba/                    # Proyecto dbt Core (modelos silver, gold y tests anti-leakage)
├── flows/                      # Flujos Prefect (pre_game_flow.py, morning_audit_flow.py)
├── tests/                      # Pruebas unitarias, anti-leakage y contratos de API
└── .github/workflows/ci.yml    # Pipeline CI (ruff + pytest)
```

---

## 6. Resumen de Fases del Proyecto
El desarrollo se divide en **7 fases** agrupadas en **3 hitos verticales** (detalladas paso a paso en `IMPLEMENTATION_PLAN.md`):

* **Hito 1 — Datos y Modelado (Core):**
  * **Fase 1:** Infraestructura base, repositorio y entorno Docker.
  * **Fase 2:** Ingesta histórica (5 temporadas) e incremental diaria hacia `bronze`.
  * **Fase 3:** Transformación *Point-in-Time* y Feature Store en `silver` y `gold` (dbt + Polars).
  * **Fase 4:** Entrenamiento *Walk-Forward* del Modelo 1 y generación del dataset de Meta-Labeling.
  * **Fase 5:** Entrenamiento del Modelo 2 (Filtro), calibración, evaluación Riesgo-Cobertura y SHAP en MLflow.
* **Hito 2 — Producto Gatekeeper:**
  * **Fase 6:** API REST en FastAPI (`/evaluate-pick`, `/daily-slate`) e interfaz copiloto en Streamlit.
* **Hito 3 — Operación MLOps:**
  * **Fase 7:** Orquestación diaria con Prefect, auditoría matutina automática, monitoreo de *drift* con Evidently AI y CI en GitHub Actions.
