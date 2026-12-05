"""Definición de los modelos comparados. Todos comparten el mismo preprocesamiento."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def _estimators():
    return {
        # Línea base: siempre predice la clase mayoritaria (aprobado).
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=config.SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=config.SEED,
            n_jobs=-1,
        ),
    }


MODEL_NAMES = list(_estimators().keys())


def build_pipeline(name: str, num_cols, cat_cols) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre), ("clf", _estimators()[name])])
