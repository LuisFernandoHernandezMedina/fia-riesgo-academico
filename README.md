# Detección temprana de riesgo de reprobación

Proyecto final de **Fundamentos de Inteligencia Artificial**. Autor: Luis Fernando Hernández Medina.

El sistema usa **aprendizaje supervisado (clasificación binaria)** para predecir si un alumno va a reprobar (calificación final < 10/20). Así el docente puede ofrecer tutoría antes de que termine el curso.

- **Beneficiario:** docentes y tutores académicos.
- **Datos:** [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance). Son 649 alumnos reales anonimizados, de los cuales 100 reprobaron (15.4 %). Licencia CC BY 4.0. Ver el [diccionario de datos](docs/diccionario_datos.md).
- **Modelos:** línea base (clase mayoritaria), regresión logística y Random Forest.
- **Escenarios:**
  - `temprano`: sin calificaciones, para predecir al inicio del curso.
  - `con_parciales`: con G1 y G2, para predecir a mitad del curso.

## Requisitos

- Python 3.10 o superior (probado con 3.13 y 3.14)
- Dependencias en `requirements.txt`. Se pide `matplotlib>=3.10` porque la versión 3.9 entra en un `RecursionError` con Python 3.14.

## Instalación

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
python -m src.train              # entrena, evalúa y genera reportes y modelos (~10 s)
python -m pytest -v              # casos representativos y casos límite
python -m streamlit run app.py   # demo interactiva
python -m src.predict --escenario temprano --absences 20 --failures 2   # predicción por consola
```

> Los modelos (`models/*.joblib`) no se versionan, así que hay que ejecutar `python -m src.train` **antes** de `python -m pytest`, la demo o `src.predict`.

Se usa `python -m` porque en Windows la carpeta de scripts de pip puede no estar en el PATH.

El dataset ya viene incluido en `data/raw/student-por.csv`. Si se borra, `src.train` lo vuelve a descargar con `ucimlrepo`. Si la descarga falla, baja el zip desde la página de UCI y copia `student-por.csv` en `data/raw/`.

## Metodología

1. Se crea la etiqueta `reprobado = G3 < 10` y se elimina G3.
2. Se hace una partición estratificada 80/20 con `SEED = 42`: 519 alumnos para entrenamiento y 130 para prueba, de los cuales 20 reprobaron. El conjunto de prueba **no se usa** para entrenar ni para elegir el modelo.
3. Se aplica validación cruzada estratificada de 5 pliegues sobre el conjunto de entrenamiento. El mejor modelo (sin contar la línea base) se elige por F1 en esa validación.
4. Se evalúa una sola vez en el conjunto de prueba con accuracy, precision, recall, F1, ROC-AUC y matriz de confusión. El umbral de decisión es 0.5.
5. Se analiza el sesgo comparando recall y F1 por `sex` y `address`.

**Por qué F1 y recall:** las clases están desbalanceadas, ya que reprueba solo el 15 %. Una línea base que siempre dice "aprueba" obtiene un accuracy alto y un recall de 0. Además, no detectar a un alumno en riesgo cuesta más que dar una falsa alarma.

## Resultados

Métricas del conjunto de prueba (clase positiva = reprueba). La tabla completa está en `reports/metrics.csv`.

| Escenario | Modelo | CV F1 (± std) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| temprano | baseline | 0.00 | 0.846 | 0.00 | 0.00 | 0.00 | 0.50 |
| temprano | logreg | 0.44 ± 0.05 | 0.769 | 0.35 | 0.60 | 0.44 | 0.78 |
| temprano | **random_forest** ✔ | 0.48 ± 0.09 | 0.838 | 0.48 | 0.60 | 0.53 | 0.82 |
| con_parciales | baseline | 0.00 | 0.846 | 0.00 | 0.00 | 0.00 | 0.50 |
| con_parciales | logreg | 0.72 ± 0.09 | 0.908 | 0.65 | 0.85 | 0.74 | 0.94 |
| con_parciales | **random_forest** ✔ | 0.77 ± 0.08 | 0.862 | 0.53 | 0.85 | 0.65 | 0.95 |

✔ = modelo seleccionado por validación cruzada.

- La línea base tiene 84.6 % de accuracy sin detectar a ningún reprobado, lo que muestra por qué el accuracy no basta como métrica.
- Sin calificaciones, el mejor modelo detecta 12 de los 20 reprobados. Con G1 y G2 detecta 17 de 20.
- En el escenario `con_parciales` la regresión logística obtiene mejor F1 en prueba, pero se mantiene Random Forest porque la elección se hace con validación cruzada y no con el conjunto de prueba. La diferencia entre ambos es menor que la desviación estándar de la validación cruzada.

Capturas de la demo con casos representativos y límite: `docs/evidencia/`.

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
| `models/*.joblib` | Modelos entrenados (se generan localmente, no se versionan) |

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
├── data/raw/              # dataset UCI (incluido)
├── models/                # modelos entrenados (generados)
├── reports/               # métricas y figuras (generadas)
├── requirements.txt
└── pytest.ini
```

## Limitaciones

- Los datos vienen de dos escuelas de Portugal (2005-2006), así que el modelo no se puede generalizar a otro país, nivel o época sin reentrenarlo.
- El dataset es pequeño y el conjunto de prueba tiene solo 20 reprobados, por lo que cada alumno vale 5 puntos de recall. Las métricas tienen varianza alta.
- Sin calificaciones, la precisión es baja: aproximadamente la mitad de las alertas son falsas alarmas.
- En el escenario `con_parciales`, G1 y G2 dominan la predicción. Es útil, pero llega más tarde.
- El umbral de decisión está fijo en 0.5 y no se optimizó.
- En la demo, las variables que no se capturan se rellenan con la moda o la mediana del conjunto de entrenamiento.

## Uso de herramientas generativas

El código, este README y el diccionario de datos se generaron con asistencia de Claude (Anthropic). El autor revisó el código, lo ejecutó en su equipo, corrigió los errores de compatibilidad encontrados y verificó que los resultados fueran reproducibles.

## Trabajo futuro

- Explicar cada predicción con SHAP.
- Ajustar el umbral de decisión con validación cruzada para priorizar el recall.
- Validar con datos institucionales, con autorización y anonimizados.
- Integrarlo como sistema de alertas tempranas para tutores.

## Fuente y licencia de los datos

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licencia CC BY 4.0.

## Video

Explicación del proyecto en inglés: [ver en OneDrive](https://1drv.ms/v/c/243f895f17bcca60/IQABkm0s6aDoRa1JEorEHbQJAVUjLqKkKOjwX_eW5EoIn6M?e=LCfePO)
