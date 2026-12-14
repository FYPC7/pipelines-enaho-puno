"""Etapa 4 — Búsqueda de hiperparámetros sobre TODO el pipeline y evaluación final en prueba.

La notación paso__parámetro permite buscar a la vez la estrategia del imputador
(prep__num__imp__strategy) y los hiperparámetros del modelo (m__n_neighbors, m__C).
El conjunto de prueba se usa una sola vez, al final.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

from comun import FIGURAS, TABLAS, armar_pipeline, cargar_datos, dividir, validacion


def main():
    _, X, y = cargar_datos()
    X_tr, X_te, y_tr, y_te = dividir(X, y)
    cv = validacion()

    busquedas = {
        "KNN": GridSearchCV(
            armar_pipeline(KNeighborsClassifier(), X),
            {"prep__num__imp__strategy": ["mean", "median"],
             "m__n_neighbors": [5, 15, 25, 45]},
            cv=cv, scoring="roc_auc"),
        "Regresión logística": GridSearchCV(
            armar_pipeline(LogisticRegression(max_iter=2000), X),
            {"prep__num__imp__strategy": ["mean", "median"],
             "m__C": [0.01, 0.1, 1, 10]},
            cv=cv, scoring="roc_auc"),
    }

    filas = []
    for nombre, gs in busquedas.items():
        gs.fit(X_tr, y_tr)
        prob = gs.predict_proba(X_te)[:, 1]
        pred = gs.predict(X_te)
        filas.append({"modelo": nombre, "mejores_parametros": str(gs.best_params_),
                      "AUC_validacion": gs.best_score_,
                      "AUC_prueba": roc_auc_score(y_te, prob),
                      "exactitud_balanceada_prueba": balanced_accuracy_score(y_te, pred)})
        print(f"\n{nombre}: {gs.best_params_}")
        print(f"  AUC validación = {gs.best_score_:.3f} | AUC prueba = {filas[-1]['AUC_prueba']:.3f}")
        print("  Matriz de confusión (filas: real 0/1; columnas: predicho 0/1):")
        print(confusion_matrix(y_te, pred))

    pd.DataFrame(filas).round(3).to_csv(TABLAS / "busqueda_resultados_prueba.csv", index=False)

    # Tabla 2 x 4 como en las diapositivas (imputador x k)
    r = pd.DataFrame(busquedas["KNN"].cv_results_)
    malla = r.pivot_table(index="param_prep__num__imp__strategy",
                          columns="param_m__n_neighbors", values="mean_test_score").round(3)
    malla.to_csv(TABLAS / "busqueda_knn_malla.csv")
    print("\nAUC en validación (KNN) — imputador x k:\n", malla)

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    im = ax.imshow(malla.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(malla.shape[1]), [str(c) for c in malla.columns])
    ax.set_yticks(range(malla.shape[0]), list(malla.index))
    ax.set_xlabel("k vecinos")
    for i in range(malla.shape[0]):
        for j in range(malla.shape[1]):
            ax.text(j, i, f"{malla.values[i, j]:.3f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="AUC")
    fig.tight_layout()
    fig.savefig(FIGURAS / "busqueda_knn.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
