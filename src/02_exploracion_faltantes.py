"""Etapa 2 — Exploración: patrón de faltantes (mecanismos) y escalas de las variables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from comun import FIGURAS, TABLAS, cargar_datos


def main():
    df, X, y = cargar_datos()
    print(f"{len(X)} hogares, {X.shape[1]} predictores, pobreza = {y.mean():.3f}")

    # 1) Faltantes por variable
    falt = (X.isna().mean() * 100).round(2).sort_values(ascending=False)
    falt.to_csv(TABLAS / "faltantes_por_variable.csv", header=["porcentaje"])
    filas_incompletas = X.isna().any(axis=1).mean() * 100
    print(f"\nFaltantes por variable (%):\n{falt.head(10)}")
    print(f"\nFilas con al menos un faltante: {filas_incompletas:.1f} % "
          "(es lo que se perdería al analizar solo casos completos)")

    # 2) ¿Faltar se relaciona con otras variables? (pista de MCAR vs MAR)
    filas = []
    for c in X.columns[X.isna().any()]:
        m = X[c].isna()
        filas.append({"variable": c, "n_faltantes": int(m.sum()),
                      "pobreza_si_falta": round(y[m].mean(), 3),
                      "pobreza_si_observado": round(y[~m].mean(), 3)})
    if filas:
        rel = pd.DataFrame(filas)
        rel.to_csv(TABLAS / "faltantes_vs_pobreza.csv", index=False)
        print("\nTasa de pobreza según si la variable falta o no:\n", rel.to_string(index=False))
    else:
        print("\nLos datos reales no tienen faltantes en los predictores: "
              "la Etapa 5 los simula con mecanismos MCAR, MAR y MNAR.")

    # 3) Escalas distintas
    num = X.select_dtypes("number")
    resumen = num.agg(["min", "median", "max", "std"]).T.round(2)
    resumen.to_csv(TABLAS / "escalas_numericas.csv")
    print("\nEscala de las variables numéricas:\n", resumen)

    # 4) Figura
    fig, ax = plt.subplots(figsize=(7, 4))
    falt.head(15)[::-1].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("% de faltantes")
    ax.set_title("Datos faltantes por variable — hogares de Puno, ENAHO 2025")
    fig.tight_layout()
    fig.savefig(FIGURAS / "faltantes.png", dpi=150)
    plt.close(fig)
    print(f"\nFigura guardada en reports/figuras/faltantes.png")


if __name__ == "__main__":
    main()
