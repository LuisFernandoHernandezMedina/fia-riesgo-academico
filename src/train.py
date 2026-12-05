"""Entrenamiento y evaluación completa. Ejecutar desde la raíz:

    python -m src.train

Salidas:
- reports/metrics.csv            métricas de validación cruzada y de prueba
- reports/bias_by_group.csv      recall/F1 por grupo sensible (conjunto de prueba)
- reports/data_summary.json      tamaño, balance de clases, nulos
- reports/figures/*.png          matrices de confusión, comparación, importancias
- models/<escenario>.joblib      mejor modelo de cada escenario (elegido por CV)
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, make_scorer,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src import config
from src.data import column_types, load_dataset, split_xy
from src.models import MODEL_NAMES, build_pipeline

np.random.seed(config.SEED)
SELECTION_METRIC = "f1"  # se elige con CV en entrenamiento, nunca con el test


def test_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba) if len(set(y_true)) > 1 else np.nan,
    }


def bias_report(model, X_test, y_test, scenario):
    rows = []
    y_pred = model.predict(X_test)
    for col in config.SENSITIVE:
        if col not in X_test.columns:
            continue
        for grp in sorted(X_test[col].unique()):
            m = (X_test[col] == grp).to_numpy()
            rows.append({
                "escenario": scenario, "variable": col, "grupo": grp,
                "n": int(m.sum()), "reprobados_reales": int(y_test[m].sum()),
                "recall": recall_score(y_test[m], y_pred[m], zero_division=0),
                "f1": f1_score(y_test[m], y_pred[m], zero_division=0),
            })
    return rows


def plot_importances(model, scenario):
    clf = model.named_steps["clf"]
    if not hasattr(clf, "feature_importances_") and not hasattr(clf, "coef_"):
        return
    names = model.named_steps["pre"].get_feature_names_out()
    vals = (clf.feature_importances_ if hasattr(clf, "feature_importances_")
            else np.abs(clf.coef_[0]))
    top = pd.Series(vals, index=names).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    top.plot.barh(ax=ax, color="#4C72B0")
    ax.set_title(f"Variables más influyentes ({scenario})")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"importancias_{scenario}.png", dpi=150)
    plt.close(fig)


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    summary = {
        "filas": len(df), "columnas": df.shape[1] - 1,
        "reprobados": int(df[config.TARGET].sum()),
        "proporcion_reprobados": round(float(df[config.TARGET].mean()), 4),
        "nulos_totales": int(df.isna().sum().sum()),
        "seed": config.SEED, "test_size": config.TEST_SIZE,
    }
    (config.REPORTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print("Datos:", summary)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    metric_rows, bias_rows = [], []

    for scenario in config.SCENARIOS:
        X, y = split_xy(df, scenario)
        num, cat = column_types(X)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED
        )
        # El conjunto de prueba se guarda para que las pruebas/demo usen datos no vistos.
        X_te.assign(**{config.TARGET: y_te}).to_csv(
            config.REPORTS_DIR / f"test_set_{scenario}.csv", index=False)

        fitted, cv_scores = {}, {}
        fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(4 * len(MODEL_NAMES), 4))
        for ax, name in zip(axes, MODEL_NAMES):
            pipe = build_pipeline(name, num, cat)
            cvr = cross_validate(pipe, X_tr, y_tr, cv=cv,
                                 scoring={
                                     "f1": make_scorer(f1_score, zero_division=0),
                                     "recall": make_scorer(recall_score, zero_division=0),
                                     "precision": make_scorer(precision_score, zero_division=0),
                                 })
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_te)
            y_proba = pipe.predict_proba(X_te)[:, 1]
            row = {"escenario": scenario, "modelo": name,
                   "cv_f1_mean": cvr["test_f1"].mean(), "cv_f1_std": cvr["test_f1"].std(),
                   "cv_recall_mean": cvr["test_recall"].mean(),
                   **{f"test_{k}": v for k, v in test_metrics(y_te, y_pred, y_proba).items()}}
            metric_rows.append(row)
            fitted[name], cv_scores[name] = pipe, cvr[f"test_{SELECTION_METRIC}"].mean()
            ConfusionMatrixDisplay.from_predictions(
                y_te, y_pred, display_labels=["Aprueba", "Reprueba"],
                ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(name)
        fig.suptitle(f"Matrices de confusión — escenario: {scenario}")
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / f"confusion_{scenario}.png", dpi=150)
        plt.close(fig)

        best = max((n for n in MODEL_NAMES if n != "baseline"), key=cv_scores.get)
        model = fitted[best]
        joblib.dump({"model": model, "nombre": best, "columnas": list(X.columns),
                     "defaults": {c: (X_tr[c].mode()[0] if c in cat else float(X_tr[c].median()))
                                  for c in X.columns}},
                    config.MODELS_DIR / f"{scenario}.joblib")
        print(f"[{scenario}] mejor modelo por CV-{SELECTION_METRIC}: {best}")
        bias_rows += bias_report(model, X_te, y_te, scenario)
        plot_importances(model, scenario)

    metrics = pd.DataFrame(metric_rows).round(4)
    metrics.to_csv(config.REPORTS_DIR / "metrics.csv", index=False)
    pd.DataFrame(bias_rows).round(4).to_csv(config.REPORTS_DIR / "bias_by_group.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    metrics.pivot(index="modelo", columns="escenario", values="test_f1").plot.bar(ax=ax)
    ax.set_ylabel("F1 en prueba (clase: reprueba)")
    ax.set_title("Comparación contra la línea base")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "comparacion_f1.png", dpi=150)
    plt.close(fig)

    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
