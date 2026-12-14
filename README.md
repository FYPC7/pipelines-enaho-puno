# Preprocesamiento con pipelines — Pobreza en hogares de Puno (ENAHO 2025)

Trabajo del curso **Ciencia de Datos 2026-II** (FINESI, UNA Puno).
Autora: Paredes Coaguila, Fiorella Yannet.

## Problema

Predecir si un hogar de Puno es **pobre monetario** (pobreza extremo o no extremo) a partir de
las características de su vivienda y hogar (Módulo 100 de la ENAHO 2025), y mostrar cómo un
**pipeline de scikit-learn** (imputación + escalado + codificación + modelo) evita la
**fuga de información** y permite comparar decisiones de preprocesamiento de forma honesta.

## Datos

| Fuente | Contenido |
|---|---|
| ENAHO 2025, Módulo 34 (Sumaria) | Pobreza del hogar (`pobreza`), tamaño del hogar, estrato, factor de expansión |
| ENAHO 2025, Módulo 100 | Vivienda y hogar: material, hacinamiento, agua, desagüe, alumbrado, combustible, TIC, altitud |

Se unen por `conglome`, `vivienda`, `hogar` y se filtra Puno (UBIGEO que empieza en `21`).
Respuesta: `pobre = 1` si `pobreza` es 1 o 2; `0` si es 3.

**Variables excluidas por fuga** (definen o contienen la respuesta): gasto e ingreso del hogar
(`gashog*`, `ing*`, `inghog*`), líneas de pobreza (`linea`, `linpe`, `lineav`), `pobrezav`,
variables `D*`/`I*` del Módulo 100 (valores monetarios imputados) y `nbi*`.

## Estructura

```
data/raw/            LEEME.md con instrucciones de descarga (CSV originales no versionados)
data/processed/      hogares_puno.csv (hogares de Puno, listo para modelar)
src/comun.py         rutas, variables y constructor del pipeline
src/01_preparar_datos.py        lectura, filtro de Puno, unión, respuesta
src/02_exploracion_faltantes.py faltantes y escalas
src/03_comparar_modelos.py      escalado vs sin escalado, regresión logística, bosque
src/04_busqueda_pipeline.py     GridSearchCV sobre imputador e hiperparámetros + prueba final
src/05_faltantes_simulados.py   MCAR / MAR / MNAR e imputadores
src/06_fuga_informacion.py      tres tipos de fuga con datos reales
reports/tablas, reports/figuras resultados generados
```

## Reproducción

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/FYPC7/pipelines-enaho-puno.git
cd pipelines-enaho-puno
python -m venv .venv
.venv\Scripts\activate          # Windows  (en Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# Opcional: reconstruir hogares_puno.csv desde los CSV del INEI (ver data/raw/LEEME.md)
python src/01_preparar_datos.py

# Análisis (usa data/processed/hogares_puno.csv)
python src/02_exploracion_faltantes.py
python src/03_comparar_modelos.py
python src/04_busqueda_pipeline.py
python src/05_faltantes_simulados.py
python src/06_fuga_informacion.py
```

## Decisiones de diseño

- Todo lo que aprende de los datos (medianas, medias, categorías, escala) está **dentro del pipeline**
  y se reajusta en cada pliegue de la validación cruzada.
- El 20 % de prueba se separa al inicio y se usa una sola vez (etapa 4).
- Categorías raras (< 2 %) se agrupan y las categorías nuevas no producen error.
- `hacinamiento = mieperho / dormitorios` se calcula fila por fila, sin parámetros aprendidos.

## Resultados

_(Se completa después de ejecutar los scripts: tabla de modelos, mejor combinación de la búsqueda,
comparación de imputadores por mecanismo y casos de fuga.)_

## Limitaciones

- No se usan los factores de expansión (`factor07`) en el ajuste; los resultados describen la muestra, no la población.
- Los faltantes de la etapa 5 son simulados; los faltantes reales del Módulo 100 son pocos.
- La pobreza es una medida de gasto: el modelo describe asociación con condiciones de vivienda, no causalidad.

## Referencias

Buitinck et al. (2013); Hastie, Tibshirani y Friedman (2009); Kaufman et al. (2012);
Little y Rubin (2019); van Buuren y Groothuis-Oudshoorn (2011). INEI, ENAHO 2025.
