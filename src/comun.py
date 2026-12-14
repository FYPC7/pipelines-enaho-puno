"""Utilidades compartidas: rutas, listas de variables y constructor del pipeline."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- Rutas ----------
RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
PROC = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "reports" / "figuras"
TABLAS = RAIZ / "reports" / "tablas"
ARCHIVO_PROC = PROC / "hogares_puno.csv"
for _carpeta in (RAW, PROC, FIGURAS, TABLAS):
    _carpeta.mkdir(parents=True, exist_ok=True)

# ---------- Parámetros ----------
SEMILLA = 1
COD_PUNO = "21"  # los dos primeros dígitos del UBIGEO identifican el departamento
LLAVE = ["conglome", "vivienda", "hogar"]

# ---------- Variables (en minúsculas; en los CSV del INEI vienen en MAYÚSCULAS) ----------
# Sumaria (módulo 34): llave, ubicación, tamaño del hogar, estrato, respuesta y factor de expansión.
# gashog2d (gasto) se guarda SOLO para demostrar la fuga por la respuesta; no es predictor.
SUMARIA_USO = LLAVE + ["ubigeo", "estrato", "mieperho", "pobreza", "gashog2d", "factor07"]
# Módulo 100 (vivienda y hogar): predictores. Verifica el significado en el diccionario del INEI.
NUM_100 = ["p104", "p104a", "altitud"]
CAT_100 = ["p101", "p102", "p103", "p103a", "p105a", "p110", "p111a", "p1121", "p113a",
           "p1141", "p1142", "p1143", "p1144"]
CAT_TODAS = ["estrato"] + CAT_100
# Columnas del archivo procesado que NO son predictores
NO_PREDICTORAS = LLAVE + ["ubigeo", "pobre", "factor07", "gashog2d"]


def cargar_datos():
    """Devuelve (df completo, X de predictores, y)."""
    columnas = pd.read_csv(ARCHIVO_PROC, nrows=0).columns
    tipos = {c: "object" for c in CAT_TODAS if c in columnas}
    df = pd.read_csv(ARCHIVO_PROC, dtype=tipos)
    X = df.drop(columns=[c for c in NO_PREDICTORAS if c in df.columns])
    return df, X, df["pobre"]


def dividir(X, y):
    """Separa 20 % de prueba, estratificado. La prueba se usa una sola vez al final."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)


def validacion():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def armar_pipeline(modelo, X, escalar=True, imputador=None):
    """Pipeline = ColumnTransformer (rama numérica + rama categórica) + modelo.

    Las columnas numéricas y categóricas se detectan por el tipo de dato de X.
    Todo lo que aprende de los datos (medianas, medias, categorías) queda dentro del
    pipeline y se reajusta en cada pliegue de la validación cruzada.
    """
    num = list(X.select_dtypes("number").columns)
    cat = [c for c in X.columns if c not in num]
    rama_num = Pipeline([
        ("imp", imputador if imputador is not None else SimpleImputer(strategy="median")),
        ("esc", StandardScaler() if escalar else "passthrough"),
    ])
    rama_cat = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.02)),
    ])
    prep = ColumnTransformer([("num", rama_num, num), ("cat", rama_cat, cat)])
    return Pipeline([("prep", prep), ("m", modelo)])
