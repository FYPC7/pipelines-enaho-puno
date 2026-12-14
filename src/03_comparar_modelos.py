"""Etapa 3 — Comparación de modelos dentro de un pipeline (validación cruzada solo en entrenamiento).

Pregunta de las diapositivas: ¿el escalado mejora a los modelos basados en distancias?
Los árboles (bosque aleatorio) no lo necesitan; la regresión logística sí se beneficia.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier

from comun import FIGURAS, SEMILLA, TABLAS, armar_pipeline, cargar_datos, dividir, validacion


def main():
    _, X, y = cargar_datos()
    X_tr, _, y_tr, _ = dividir(X, y)
    cv = validacion()

    modelos = {
        "Referencia (sin información)": armar_pipeline(DummyClassifier(strategy="prior"), X),
        "KNN sin escalar": armar_pipeline(KNeighborsClassifier(15), X, escalar=False),
        "KNN con pipeline (escalado)": armar_pipeline(KNeighborsClassifier(15), X),
        "Regresión logística": armar_pipeline(LogisticRegression(max_iter=2000), X),
        "Bosque aleatorio (sin escalar)": armar_pipeline(
            RandomForestClassifier(300, random_state=SEMILLA), X, escalar=False),
    }
    filas = []
    for nombre, modelo in modelos.items():
        r = cross_validate(modelo, X_tr, y_tr, cv=cv,
                           scoring={"auc": "roc_auc", "bal": "balanced_accuracy"})
        filas.append({"modelo": nombre, "AUC": r["test_auc"].mean(),
                      "AUC_desv": r["test_auc"].std(),
                      "exactitud_balanceada": r["test_bal"].mean()})
        print(f"{nombre:34s} AUC = {filas[-1]['AUC']:.3f} ± {filas[-1]['AUC_desv']:.3f}")

    tabla = pd.DataFrame(filas).round(3)
    tabla.to_csv(TABLAS / "comparacion_modelos.csv", index=False)

    dif = tabla.loc[2, "AUC"] - tabla.loc[1, "AUC"]
    print(f"\nEfecto del escalado en KNN: {dif:+.3f} de AUC")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    tabla.iloc[::-1].plot.barh(x="modelo", y="AUC", xerr=tabla.iloc[::-1]["AUC_desv"],
                               ax=ax, legend=False, color="#3b6ea5")
    ax.axvline(0.5, color="gray", ls="--", lw=1)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUC (validación cruzada, 5 pliegues)")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIGURAS / "comparacion_modelos.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
