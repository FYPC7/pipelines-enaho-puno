"""Etapa 1 — Preparación de datos.

Lee Sumaria (módulo 34) y Módulo 100 de la ENAHO 2025, se queda con los hogares de Puno,
une ambas tablas por hogar, crea la respuesta `pobre` y guarda data/processed/hogares_puno.csv.
Los CSV originales se leen como texto y se convierten columna por columna, para no depender
de cómo Excel interprete los decimales.
"""
import sys

import numpy as np
import pandas as pd

from comun import (ARCHIVO_PROC, CAT_100, CAT_TODAS, COD_PUNO, LLAVE, NUM_100, RAW,
                   SUMARIA_USO)


def buscar_archivo(clave):
    candidatos = sorted(p for p in RAW.rglob("*.csv") if clave in p.name.lower())
    if not candidatos:
        sys.exit(f"No encontré un CSV con '{clave}' en {RAW}. Revisa data/raw/LEEME.md")
    print(f"Usando: {candidatos[0].relative_to(RAW.parent.parent)}")
    return candidatos[0]


def leer_csv(ruta, columnas):
    """Lee solo las columnas pedidas (sin importar mayúsculas), todo como texto."""
    with open(ruta, "rb") as f:
        cabecera = f.readline().decode("latin-1")
    sep = max([",", ";", "\t"], key=cabecera.count)
    pedidas = set(columnas)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(ruta, sep=sep, encoding=enc, dtype=str,
                             usecols=lambda c: c.strip().lower() in pedidas)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [c.strip().lower() for c in df.columns]
    decimal = "," if sep == ";" else "."
    return df, decimal


def a_numero(serie, decimal="."):
    s = serie.str.strip()
    if decimal == ",":
        s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def a_codigo(serie, decimal="."):
    """Código numérico -> texto ('1', '2', ...); vacío -> NaN. Así se trata como categoría."""
    n = a_numero(serie, decimal)
    return n.map(lambda x: str(int(x)) if pd.notna(x) else np.nan).astype("object")


def main():
    s, dec_s = leer_csv(buscar_archivo("sumaria"), SUMARIA_USO)
    v, dec_v = leer_csv(buscar_archivo("-100."), LLAVE + NUM_100 + CAT_100)

    faltan = [c for c in SUMARIA_USO if c not in s.columns]
    if faltan:
        sys.exit(f"Faltan columnas en Sumaria: {faltan}. Revisa el diccionario.")
    cat_100 = [c for c in CAT_100 if c in v.columns]
    num_100 = [c for c in NUM_100 if c in v.columns]
    for c in set(CAT_100 + NUM_100) - set(cat_100) - set(num_100):
        print(f"AVISO: '{c}' no está en el Módulo 100; se omite.")

    # --- Sumaria: filtrar Puno y construir la respuesta ---
    ubigeo = a_numero(s["ubigeo"], dec_s).astype("Int64").astype(str).str.zfill(6)
    s = s[ubigeo.str[:2] == COD_PUNO].copy()
    s["ubigeo"] = ubigeo[s.index]
    if s.empty:
        sys.exit("No hay hogares de Puno (UBIGEO que empiece en 21). Revisa los archivos.")
    for c in LLAVE:
        s[c] = a_numero(s[c], dec_s).astype("Int64")
    for c in ["mieperho", "pobreza", "gashog2d", "factor07"]:
        s[c] = a_numero(s[c], dec_s)
    s["estrato"] = a_codigo(s["estrato"], dec_s)

    print("\nPOBREZA (1 = pobre extremo, 2 = pobre no extremo, 3 = no pobre) en Puno:")
    print(s["pobreza"].value_counts(dropna=False).sort_index())
    s = s[s["pobreza"].isin([1, 2, 3])].copy()
    s["pobre"] = s["pobreza"].isin([1, 2]).astype(int)
    s = s.drop(columns="pobreza").drop_duplicates(LLAVE)

    # --- Módulo 100 ---
    for c in LLAVE:
        v[c] = a_numero(v[c], dec_v).astype("Int64")
    for c in num_100:
        v[c] = a_numero(v[c], dec_v)
    for c in cat_100:
        v[c] = a_codigo(v[c], dec_v)
    v = v.drop_duplicates(LLAVE)

    # --- Unión por hogar ---
    df = s.merge(v, on=LLAVE, how="inner", validate="one_to_one")
    print(f"\nHogares de Puno en Sumaria: {len(s)} | con Módulo 100: {len(df)}")

    # --- Variable derivada (por fila, sin parámetros aprendidos: no hay fuga) ---
    df["hacinamiento"] = df["mieperho"] / df["p104a"].clip(lower=1)

    # --- Controles de calidad ---
    if "altitud" in df and df["altitud"].notna().any():
        mediana = df["altitud"].median()
        print(f"Altitud mediana: {mediana:.0f} m (en Puno debe rondar 3 800 m)")
        if not 1000 < mediana < 5000:
            print("ADVERTENCIA: la altitud no es coherente. Probablemente los decimales "
                  "se dañaron (no abras ni guardes los CSV con Excel). Vuelve a extraer el ZIP.")

    cat_uso = [c for c in CAT_TODAS if c in df.columns]
    orden = (LLAVE + ["ubigeo", "pobre", "factor07", "gashog2d", "mieperho"] + num_100
             + ["hacinamiento"] + cat_uso)
    df = df[orden]
    df.to_csv(ARCHIVO_PROC, index=False)

    print(f"\nGuardado: {ARCHIVO_PROC.name} — {df.shape[0]} hogares, {df.shape[1]} columnas")
    print(f"Pobreza sin ponderar: {df['pobre'].mean():.3f}")
    print(f"Pobreza ponderada (factor07): {np.average(df['pobre'], weights=df['factor07']):.3f}")
    print("\nFaltantes por columna (%):")
    print((df.isna().mean() * 100).round(2).sort_values(ascending=False).head(15))


if __name__ == "__main__":
    main()
