"""Inferencia sobre un alumno. Las variables que no se envían se rellenan con
la moda/mediana del conjunto de entrenamiento.

    python -m src.predict --escenario temprano --absences 20 --failures 2
"""
import argparse

import joblib
import pandas as pd

from src import config


def load_bundle(scenario: str):
    path = config.MODELS_DIR / f"{scenario}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero: python -m src.train")
    return joblib.load(path)


def predict_risk(student: dict, scenario: str = "temprano") -> dict:
    bundle = load_bundle(scenario)
    unknown = set(student) - set(bundle["columnas"])
    if unknown:
        raise ValueError(f"Variables no válidas para el escenario '{scenario}': {sorted(unknown)}")
    row = {**bundle["defaults"], **student}
    X = pd.DataFrame([row])[bundle["columnas"]]
    proba = float(bundle["model"].predict_proba(X)[0, 1])
    return {"modelo": bundle["nombre"], "probabilidad_reprobar": round(proba, 4),
            "en_riesgo": proba >= 0.5}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--escenario", default="temprano", choices=list(config.SCENARIOS))
    for c in ["age", "studytime", "failures", "absences", "G1", "G2", "goout", "Dalc"]:
        p.add_argument(f"--{c}", type=int)
    args = vars(p.parse_args())
    scenario = args.pop("escenario")
    student = {k: v for k, v in args.items() if v is not None}
    print(predict_risk(student, scenario))


if __name__ == "__main__":
    main()
