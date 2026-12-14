"""Etapa 6 — Fuga de información (leakage), tres casos con los datos de Puno.

A) Fuga por la respuesta: usar el gasto del hogar, que es con lo que se DEFINE la pobreza.
B) Fuga por selección de variables: seleccionar con todos los datos y validar después
   (reproduce el Ejemplo 3 de las diapositivas, con las etiquetas reales de pobreza).
C) Fuga por preprocesamiento: imputar y estandarizar con todos los datos antes de validar.
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from comun import TABLAS, armar_pipeline, cargar_datos, validacion


def fuga_por_respuesta(df, X, y):
    X_fuga = X.copy()
    X_fuga["gasto_pc_mensual"] = df["gashog2d"] / (12 * df["mieperho"])  # así se define pobreza
    cv = validacion()
    limpio = cross_val_score(armar_pipeline(LogisticRegression(max_iter=2000), X),
                             X, y, cv=cv, scoring="roc_auc").mean()
    con_fuga = cross_val_score(armar_pipeline(LogisticRegression(max_iter=2000), X_fuga),
                               X_fuga, y, cv=cv, scoring="roc_auc").mean()
    return limpio, con_fuga


def fuga_por_seleccion(y):
    rng = np.random.default_rng(5)
    y = y.to_numpy()
    idx = np.concatenate([rng.choice(np.where(y == k)[0], 25, replace=False) for k in (0, 1)])
    ys = y[idx]
    ruido = rng.normal(size=(50, 5000))  # 5 000 variables sin relación con la pobreza
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    seleccion_global = SelectKBest(f_classif, k=100).fit_transform(ruido, ys)  # INCORRECTO
    con_fuga = cross_val_score(KNeighborsClassifier(1), seleccion_global, ys, cv=cv).mean()
    correcto = cross_val_score(
        make_pipeline(SelectKBest(f_classif, k=100), KNeighborsClassifier(1)),
        ruido, ys, cv=cv).mean()
    return correcto, con_fuga


def fuga_por_preprocesamiento(X, y):
    num = X.select_dtypes("number")
    cv = validacion()
    # INCORRECTO: mediana y escala calculadas con todos los hogares antes de validar
    todo = StandardScaler().fit_transform(num.fillna(num.median()))
    con_fuga = cross_val_score(KNeighborsClassifier(15), todo, y, cv=cv, scoring="roc_auc").mean()
    correcto = cross_val_score(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      KNeighborsClassifier(15)),
        num, y, cv=cv, scoring="roc_auc").mean()
    return correcto, con_fuga


def main():
    df, X, y = cargar_datos()
    a = fuga_por_respuesta(df, X, y)
    b = fuga_por_seleccion(y)
    c = fuga_por_preprocesamiento(X, y)
    tabla = pd.DataFrame({
        "caso": ["A. Fuga por la respuesta (AUC)",
                 "B. Fuga por selección con ruido puro (exactitud)",
                 "C. Fuga por preprocesamiento (AUC)"],
        "correcto": [a[0], b[0], c[0]],
        "con_fuga": [a[1], b[1], c[1]]}).round(3)
    tabla.to_csv(TABLAS / "fuga_informacion.csv", index=False)
    print(tabla.to_string(index=False))
    print("\nA: el gasto 'predice' la pobreza porque la define. B: con ruido puro lo honesto es ~0,5. "
          "C: la diferencia suele ser pequeña, pero el procedimiento es incorrecto igual.")


if __name__ == "__main__":
    main()
