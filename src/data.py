"""Carga del dataset UCI Student Performance (id 320, licencia CC BY 4.0).

Orden de búsqueda:
1. data/raw/student-por.csv si ya existe (copia local, separador ';').
2. Descarga con `ucimlrepo` y guarda la copia local para las siguientes ejecuciones.
"""
import pandas as pd

from src import config


def _download() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=320)
    features, targets = ds.data.features, ds.data.targets
    extra = targets[[c for c in targets.columns if c not in features.columns]]
    return pd.concat([features, extra], axis=1)


def load_raw() -> pd.DataFrame:
    if config.DATA_RAW.exists():
        return pd.read_csv(config.DATA_RAW, sep=";")
    df = _download()
    config.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_RAW, sep=";", index=False)
    return df


def load_dataset() -> pd.DataFrame:
    """Devuelve el dataset con la etiqueta binaria `reprobado` y sin G3."""
    df = load_raw().copy()
    if "G3" not in df.columns:
        raise ValueError("No se encontró la columna G3 en el dataset.")
    df = df.drop_duplicates()
    df[config.TARGET] = (df["G3"] < config.PASS_THRESHOLD).astype(int)
    return df.drop(columns=["G3"])


def split_xy(df: pd.DataFrame, scenario: str):
    exclude = config.SCENARIOS[scenario]["exclude"]
    X = df.drop(columns=[config.TARGET, *exclude])
    y = df[config.TARGET]
    return X, y


def column_types(X: pd.DataFrame):
    cat = [c for c in X.columns if c in config.CATEGORICAL]
    num = [c for c in X.columns if c not in cat]
    return num, cat
