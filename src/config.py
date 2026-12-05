"""Configuración central del proyecto. Cambiar aquí, no en los scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw" / "student-por.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Reproducibilidad
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# En el sistema portugués (escala 0-20) se aprueba con 10.
PASS_THRESHOLD = 10
TARGET = "reprobado"

# Calificaciones parciales: definen los dos escenarios del experimento.
PARTIAL_GRADES = ["G1", "G2"]

SCENARIOS = {
    # Predicción temprana: sin ninguna calificación (inicio de curso).
    "temprano": {"exclude": PARTIAL_GRADES},
    # Predicción con parciales: ya se conocen G1 y G2.
    "con_parciales": {"exclude": []},
}

CATEGORICAL = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]

# Variables sensibles para el análisis de sesgo (no se eliminan del modelo
# por defecto; ver informe, sección Ética).
SENSITIVE = ["sex", "address"]
