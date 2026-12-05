"""Casos representativos y límite. Requiere haber ejecutado `python -m src.train`.

    pytest -v
"""
import pandas as pd
import pytest

from src import config
from src.predict import predict_risk

ALTO_RIESGO = {"failures": 3, "absences": 30, "studytime": 1, "higher": "no", "goout": 5}
BAJO_RIESGO = {"failures": 0, "absences": 0, "studytime": 4, "higher": "yes", "goout": 2}


def test_caso1_alumno_con_alto_riesgo_supera_al_de_bajo_riesgo():
    alto = predict_risk(ALTO_RIESGO, "temprano")["probabilidad_reprobar"]
    bajo = predict_risk(BAJO_RIESGO, "temprano")["probabilidad_reprobar"]
    assert alto > bajo


def test_caso2_parciales_reprobados_indican_riesgo():
    r = predict_risk({**BAJO_RIESGO, "G1": 5, "G2": 4}, "con_parciales")
    assert r["en_riesgo"]


def test_caso3_parciales_altos_indican_bajo_riesgo():
    r = predict_risk({**ALTO_RIESGO, "G1": 18, "G2": 18}, "con_parciales")
    assert not r["en_riesgo"]


@pytest.mark.parametrize("g", [9, 10])
def test_caso_limite_umbral_de_aprobacion(g):
    # Justo en el umbral: solo se exige una probabilidad válida (se reporta en el informe).
    r = predict_risk({"G1": g, "G2": g}, "con_parciales")
    assert 0.0 <= r["probabilidad_reprobar"] <= 1.0


def test_caso_limite_valores_extremos():
    r = predict_risk({"absences": 93, "age": 22, "failures": 4}, "temprano")
    assert 0.0 <= r["probabilidad_reprobar"] <= 1.0


def test_variable_invalida_se_rechaza():
    with pytest.raises(ValueError):
        predict_risk({"G1": 10}, "temprano")  # G1 no existe en el escenario temprano


def test_modelo_supera_linea_base_en_prueba():
    m = pd.read_csv(config.REPORTS_DIR / "metrics.csv")
    for esc, g in m.groupby("escenario"):
        base = g.loc[g.modelo == "baseline", "test_f1"].iloc[0]
        mejor = g.loc[g.modelo != "baseline", "test_f1"].max()
        assert mejor > base, esc
