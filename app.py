"""Demo interactiva: streamlit run app.py"""
import streamlit as st

from src import config
from src.predict import load_bundle, predict_risk

st.set_page_config(page_title="Riesgo académico", page_icon="🎓")
st.title("Detección temprana de riesgo de reprobación")
st.caption("Prototipo académico. Apoya la decisión del docente; no la sustituye.")

scenario = st.radio(
    "Momento de la predicción", list(config.SCENARIOS),
    format_func=lambda s: {"temprano": "Inicio de curso (sin calificaciones)",
                           "con_parciales": "Con calificaciones parciales (G1, G2)"}[s])

try:
    bundle = load_bundle(scenario)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

d = bundle["defaults"]
with st.form("alumno"):
    c1, c2 = st.columns(2)
    student = {
        "age": c1.number_input("Edad", 15, 22, int(d["age"])),
        "studytime": c1.select_slider("Horas de estudio semanales", [1, 2, 3, 4], int(d["studytime"]),
                                      format_func=lambda v: {1: "<2 h", 2: "2-5 h", 3: "5-10 h", 4: ">10 h"}[v]),
        "failures": c1.number_input("Materias reprobadas antes", 0, 4, int(d["failures"])),
        "absences": c2.number_input("Faltas", 0, 93, int(d["absences"])),
        "goout": c2.slider("Salidas con amigos (1-5)", 1, 5, int(d["goout"])),
        "higher": c2.selectbox("Quiere estudiar educación superior", ["yes", "no"],
                               index=0 if d["higher"] == "yes" else 1,
                               format_func=lambda v: "Sí" if v == "yes" else "No"),
    }
    if scenario == "con_parciales":
        student["G1"] = c1.number_input("Calificación parcial 1 (0-20)", 0, 20, int(d["G1"]))
        student["G2"] = c2.number_input("Calificación parcial 2 (0-20)", 0, 20, int(d["G2"]))
    submitted = st.form_submit_button("Evaluar")

if submitted:
    r = predict_risk(student, scenario)
    st.metric("Probabilidad de reprobar", f"{r['probabilidad_reprobar']:.0%}")
    (st.warning if r["en_riesgo"] else st.success)(
        "En riesgo: sugerir tutoría." if r["en_riesgo"] else "Sin riesgo detectado.")
    st.caption(f"Modelo: {r['modelo']}. Las variables no capturadas usan valores típicos del entrenamiento.")
