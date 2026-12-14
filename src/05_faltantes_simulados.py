"""Etapa 5 — Mecanismos de faltantes (MCAR, MAR, MNAR) e imputadores.

Los faltantes reales del Módulo 100 suelen ser pocos. Para comparar imputadores se simulan
faltantes (20 %) en las variables numéricas, con los tres mecanismos de la teoría, y se mide:
  - NRMSE: qué tan cerca queda lo imputado del valor real que se ocultó.
  - AUC: cuánto afecta al modelo (regresión logística dentro del pipeline).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from comun import FIGURAS, SEMILLA, TABLAS, armar_pipeline, cargar_datos

PROP = 0.20
MECANISMOS = ["MCAR", "MAR", "MNAR"]
IMPUTADORES = {
    "Media": SimpleImputer(strategy="mean"),
    "Mediana": SimpleImputer(strategy="median"),
    "Mediana + indicador": SimpleImputer(strategy="median", add_indicator=True),
    "KNN sin escalar": KNNImputer(n_neighbors=5),
    "KNN con escalado": Pipeline([("esc0", StandardScaler()),
                                  ("knn", KNNImputer(n_neighbors=5))]),
    "Iterativa": IterativeImputer(random_state=SEMILLA, max_iter=10),
}


def inyectar(X, columnas, mecanismo, rng):
    """Oculta ~20 % de cada columna numérica.

    MCAR: probabilidad constante.
    MAR : depende de una variable observada (estrato >= 6, normalmente rural; ver diccionario).
    MNAR: depende del propio valor (los valores más altos faltan más).
    """
    Xm = X.copy()
    rural = pd.to_numeric(X["estrato"], errors="coerce").fillna(0).to_numpy() >= 6
    for c in columnas:
        v = X[c].to_numpy(float)
        if mecanismo == "MCAR":
            p = np.full(len(X), 1.0)
        elif mecanismo == "MAR":
            p = np.where(rural, 4.0, 1.0)
        else:
            p = np.where(v > np.nanquantile(v, 0.75), 4.0, 1.0)
        p = np.clip(p * PROP / p.mean(), 0, 0.95)
        Xm.loc[rng.random(len(X)) < p, c] = np.nan
    return Xm


def reconstruir(imp, matriz):
    m = clone(imp)
    z = m.fit_transform(matriz)
    if isinstance(m, Pipeline):
        z = m.named_steps["esc0"].inverse_transform(z)
    return z[:, :matriz.shape[1]]  # descarta columnas indicadoras si las hay


def nrmse(real, imputado, mascara):
    errores = []
    for j in range(real.shape[1]):
        m, sd = mascara[:, j], np.nanstd(real[:, j])
        if m.sum() and sd > 0:
            errores.append(np.sqrt(np.mean((imputado[m, j] - real[m, j]) ** 2)) / sd)
    return float(np.mean(errores))


def main():
    _, X, y = cargar_datos()
    X = X.drop(columns=[c for c in ["hacinamiento"] if c in X.columns])  # derivada de otras
    num = list(X.select_dtypes("number").columns)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEMILLA)

    auc, err = {}, {}
    for mec in ["Datos originales"] + MECANISMOS:
        rng = np.random.default_rng(SEMILLA)
        Xm = X if mec == "Datos originales" else inyectar(X, num, mec, rng)
        real, obs = X[num].to_numpy(float), Xm[num].to_numpy(float)
        mascara = np.isnan(obs) & ~np.isnan(real)
        print(f"\n{mec}: {np.isnan(obs).mean() * 100:.1f} % de celdas numéricas faltantes")
        for nombre, imp in IMPUTADORES.items():
            pipe = armar_pipeline(LogisticRegression(max_iter=2000), Xm, imputador=clone(imp))
            auc[(nombre, mec)] = cross_val_score(pipe, Xm, y, cv=cv, scoring="roc_auc").mean()
            if mec != "Datos originales":
                err[(nombre, mec)] = nrmse(real, reconstruir(imp, obs), mascara)
            print(f"  {nombre:22s} AUC = {auc[(nombre, mec)]:.3f}"
                  + (f" | NRMSE = {err[(nombre, mec)]:.3f}" if (nombre, mec) in err else ""))

    t_auc = pd.Series(auc).unstack().round(3)[["Datos originales"] + MECANISMOS]
    t_err = pd.Series(err).unstack().round(3)[MECANISMOS]
    t_auc.to_csv(TABLAS / "faltantes_simulados_auc.csv")
    t_err.to_csv(TABLAS / "faltantes_simulados_nrmse.csv")
    print("\nAUC:\n", t_auc, "\n\nNRMSE (menor = mejor):\n", t_err)

    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    t_auc.plot.bar(ax=ejes[0], rot=30)
    ejes[0].set_title("AUC por imputador y mecanismo")
    ejes[0].set_ylim(max(0.5, t_auc.values.min() - 0.03), t_auc.values.max() + 0.02)
    t_err.plot.bar(ax=ejes[1], rot=30)
    ejes[1].set_title("NRMSE de lo imputado (menor = mejor)")
    for e in ejes:
        e.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIGURAS / "faltantes_simulados.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
