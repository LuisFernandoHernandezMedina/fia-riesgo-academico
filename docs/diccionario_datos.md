# Diccionario de datos

**Fuente:** Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
**Licencia:** Creative Commons Attribution 4.0 (CC BY 4.0). Permite el uso académico citando la fuente.
**Archivo usado:** `student-por.csv` (curso de portugués). Separador `;`.
**Origen:** encuestas y registros escolares de dos escuelas secundarias de Portugal (2005-2006). Los datos son **reales** y están **anonimizados**: no hay nombres ni identificadores.
**Artículo original:** Cortez, P. y Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*. FUBUTEC.

| Variable | Tipo | Descripción | Valores |
|---|---|---|---|
| school | categórica | Escuela | GP, MS |
| sex ⚠️ | categórica | Sexo | F, M |
| age | numérica | Edad | 15-22 |
| address ⚠️ | categórica | Zona de residencia | U (urbana), R (rural) |
| famsize | categórica | Tamaño de la familia | LE3 (≤3), GT3 (>3) |
| Pstatus | categórica | Situación de los padres | T (juntos), A (separados) |
| Medu | ordinal | Escolaridad de la madre | 0 ninguna … 4 superior |
| Fedu | ordinal | Escolaridad del padre | 0 ninguna … 4 superior |
| Mjob | categórica | Ocupación de la madre | teacher, health, services, at_home, other |
| Fjob | categórica | Ocupación del padre | igual que Mjob |
| reason | categórica | Motivo para elegir la escuela | home, reputation, course, other |
| guardian | categórica | Tutor | mother, father, other |
| traveltime | ordinal | Tiempo de traslado | 1 (<15 min) … 4 (>1 h) |
| studytime | ordinal | Estudio semanal | 1 (<2 h) … 4 (>10 h) |
| failures | numérica | Materias reprobadas antes | 0-3 (4 = 3 o más) |
| schoolsup | binaria | Apoyo educativo extra de la escuela | yes, no |
| famsup | binaria | Apoyo educativo de la familia | yes, no |
| paid | binaria | Clases particulares pagadas | yes, no |
| activities | binaria | Actividades extracurriculares | yes, no |
| nursery | binaria | Asistió a preescolar | yes, no |
| higher | binaria | Quiere estudiar educación superior | yes, no |
| internet | binaria | Internet en casa | yes, no |
| romantic | binaria | Tiene pareja | yes, no |
| famrel | ordinal | Calidad de las relaciones familiares | 1-5 |
| freetime | ordinal | Tiempo libre | 1-5 |
| goout | ordinal | Salidas con amigos | 1-5 |
| Dalc | ordinal | Consumo de alcohol entre semana | 1-5 |
| Walc | ordinal | Consumo de alcohol en fin de semana | 1-5 |
| health | ordinal | Estado de salud autorreportado | 1-5 |
| absences | numérica | Faltas | 0-93 |
| G1 | numérica | Calificación del 1er periodo | 0-20 |
| G2 | numérica | Calificación del 2do periodo | 0-20 |
| G3 | numérica | Calificación final (solo se usa para crear la etiqueta) | 0-20 |

## Variable objetivo (derivada)

`reprobado = 1 si G3 < 10, 0 en otro caso`. En la escala portuguesa de 0 a 20 se aprueba con 10. Después de crear la etiqueta se elimina G3 para que el modelo no vea la respuesta.

## Información sensible

- ⚠️ `sex` y `address` se usan para medir el sesgo del modelo (`reports/bias_by_group.csv`).
- `Dalc`, `Walc` y `health` son datos autorreportados de carácter personal. Están anonimizados, pero conviene discutir en el informe si es apropiado usarlos en un sistema real.
