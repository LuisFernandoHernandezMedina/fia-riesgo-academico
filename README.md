# Detección temprana de riesgo de reprobación

Proyecto final de Fundamentos de Inteligencia Artificial. El sistema usa **aprendizaje supervisado (clasificación binaria)** para predecir si un alumno va a reprobar (calificación final < 10/20). Así el docente puede ofrecer tutoría antes de que termine el curso.

- **Beneficiario:** docentes y tutores académicos.
- **Datos:** UCI Student Performance, 649 alumnos reales anonimizados, licencia CC BY 4.0. Ver `docs/diccionario_datos.md`.
- **Modelos:** línea base (clase mayoritaria), regresión logística y Random Forest.
- **Escenarios:**
  - `temprano`: sin calificaciones, para predecir al inicio del curso.
  - `con_parciales`: con G1 y G2, para predecir a mitad del curso.

## Requisitos

- Python 3.10 o superior
- Conexión a internet en la primera ejecución, para descargar el dataset
- matplotlib>=3.10

## Instalación

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
python -m src.train        # descarga los datos, entrena, evalúa y genera reportes
pytest -v                  # casos representativos y casos límite
streamlit run app.py       # demo interactiva
python -m src.predict --escenario temprano --absences 20 --failures 2   # predicción por consola
```

Si la descarga automática falla, baja el zip desde https://archive.ics.uci.edu/dataset/320/student+performance y copia `student-por.csv` en `data/raw/`.

## Metodología

1. Se crea la etiqueta `reprobado = G3 < 10` y se elimina G3.
2. Se hace una partición estratificada 80/20 con `SEED = 42`. El 20 % de prueba **no se usa** para entrenar ni para elegir el modelo.
3. Se aplica validación cruzada estratificada de 5 pliegues sobre el 80 % de entrenamiento. El mejor modelo se elige por F1 en esa validación.
4. Se evalúa una sola vez en el conjunto de prueba con accuracy, precision, recall, F1, ROC-AUC y matriz de confusión.
5. Se analiza el sesgo comparando recall y F1 por `sex` y `address`.

**Por qué F1 y recall:** las clases están desbalanceadas, ya que reprueba una minoría. Una línea base que siempre dice "aprueba" obtiene un accuracy alto y un recall de 0. Además, no detectar a un alumno en riesgo cuesta más que dar una falsa alarma.

## Salidas

| Archivo | Contenido |
|---|---|
| `reports/data_summary.json` | Tamaño, balance de clases y nulos |
| `reports/metrics.csv` | Métricas de validación cruzada y de prueba por escenario y modelo |
| `reports/bias_by_group.csv` | Desempeño por grupo sensible |
| `reports/figures/confusion_*.png` | Matrices de confusión |
| `reports/figures/comparacion_f1.png` | Comparación contra la línea base |
| `reports/figures/importancias_*.png` | Variables más influyentes |
| `reports/test_set_*.csv` | Conjunto de prueba (no visto en el entrenamiento) |
| `models/*.joblib` | Modelos entrenados |

## Estructura

```
├── app.py                 # demo Streamlit
├── src/
│   ├── config.py          # semilla, rutas, escenarios
│   ├── data.py            # carga y preparación
│   ├── models.py          # pipelines (preprocesamiento + modelo)
│   ├── train.py           # entrenamiento, evaluación y reportes
│   └── predict.py         # inferencia
├── tests/test_casos.py    # casos representativos y límite
├── docs/diccionario_datos.md
├── data/raw/              # dataset (se descarga solo)
├── models/  reports/      # generados por train.py
└── requirements.txt
```

## Limitaciones

- Los datos vienen de dos escuelas de Portugal (2005-2006), así que el modelo no se puede generalizar a otro país, nivel o época sin reentrenarlo.
- El dataset es pequeño (649 alumnos), por lo que las métricas tienen varianza; por eso se reporta la desviación estándar de la validación cruzada.
- En el escenario `con_parciales`, G1 y G2 dominan la predicción. Es útil, pero llega más tarde.
- En la demo, las variables que no se capturan se rellenan con valores típicos.

## Uso de herramientas generativas

La estructura inicial del código se generó con asistencia de Claude (Anthropic). El autor revisó el código, lo ejecutó y verificó los resultados.

## Trabajo futuro

- Explicar cada predicción con SHAP.
- Ajustar el umbral de decisión para priorizar el recall.
- Validar con datos institucionales, con autorización y anonimizados.
- Integrarlo como sistema de alertas tempranas para tutores.
