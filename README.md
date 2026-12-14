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

**Muestra.** 1 079 hogares de Puno (ENAHO 2025); 30,8 % son pobres sin ponderar (31,5 % ponderando por `factor07`).
19 predictores: 5 numéricos y 14 categóricos. El 20 % de los hogares (216) se reservó como prueba.

### 1. Datos faltantes reales

Solo `p113a` tiene faltantes (7 hogares, 0,65 %). Analizar únicamente casos completos habría descartado el 0,6 % de las filas.
Las escalas son muy distintas: la altitud va de 987 a 4 990 m, mientras que los dormitorios van de 0 a 8.

### 2. Comparación de modelos (validación cruzada de 5 pliegues, solo en entrenamiento)

| Modelo (dentro de un pipeline) | AUC |
|---|---|
| Referencia sin información | 0,500 |
| KNN sin escalar | 0,609 ± 0,033 |
| KNN con pipeline (estandarizado) | 0,683 ± 0,033 |
| Regresión logística | 0,695 ± 0,020 |
| Bosque aleatorio (sin escalar) | 0,698 ± 0,056 |

Estandarizar mejora al KNN en 0,074 de AUC, porque la altitud (en metros) dominaba la distancia. El bosque aleatorio, que no necesita escalado,
rinde igual que la regresión logística.

### 3. Búsqueda sobre todo el pipeline y evaluación en prueba

| Modelo | Mejores parámetros | AUC validación | AUC prueba |
|---|---|---|---|
| KNN | k = 45, imputador media | 0,706 | 0,816 |
| Regresión logística | C = 0,01, imputador media | 0,718 | 0,837 |

- En la malla del KNN, media y mediana dan exactamente el mismo AUC (0,649; 0,683; 0,690; 0,706 para k = 5, 15, 25, 45) porque las variables numéricas no tienen faltantes: el imputador no tiene nada que imputar.
- Con el umbral 0,5 los modelos detectan pocos hogares pobres (21 de 66 el KNN y 16 de 66 la regresión) y casi no se equivocan con los no pobres (143 de 150 y 144 de 150). Como solo 31 % de los hogares son pobres, el AUC mide mejor su capacidad de ordenar hogares que la exactitud con un umbral fijo.
- El AUC en prueba es mayor que en validación. Con solo 66 hogares pobres en la prueba, esa estimación es muy variable; la validación cruzada es la referencia más estable.

### 4. Faltantes simulados (20 % en las variables numéricas, regresión logística)

| Imputador | Originales | MCAR | MAR | MNAR |
|---|---|---|---|---|
| Media | 0,721 | 0,695 | 0,701 | 0,692 |
| Mediana | 0,721 | 0,688 | 0,699 | 0,683 |
| Mediana + indicador | 0,721 | 0,694 | 0,700 | 0,691 |
| KNN sin escalar | 0,721 | 0,699 | 0,699 | 0,690 |
| KNN con escalado | 0,721 | 0,695 | 0,699 | 0,690 |
| Iterativa | 0,721 | 0,702 | 0,706 | 0,700 |

Error de imputación (NRMSE, menor es mejor): Iterativa 0,93 (MCAR), 0,93 (MAR), 1,21 (MNAR); media 1,07, 1,05, 1,38; mediana 1,15, 1,09, 1,51.

- Perder datos cuesta entre 2 y 4 puntos de AUC respecto a los datos originales (0,721).
- La imputación iterativa fue la mejor en los tres mecanismos, tanto en AUC como en error de imputación.
- Con MNAR todos los métodos se deterioran: ningún imputador corrige un faltante que depende del propio valor.
- Agregar un indicador de faltante a la mediana recupera parte de la pérdida (0,688 a 0,694 en MCAR).
- La diferencia entre imputadores en AUC es pequeña (menos de 0,02); la diferencia en el error de imputación es más clara.

### 5. Fuga de información

| Caso | Procedimiento correcto | Con fuga |
|---|---|---|
| A. Gasto del hogar como predictor (AUC) | 0,723 | 0,995 |
| B. Selección de variables con ruido puro (exactitud) | 0,580 | 1,000 |
| C. Imputar y estandarizar con todos los datos (AUC) | 0,669 | 0,667 |

- A: el gasto per cápita define la pobreza; incluirlo produce un AUC casi perfecto que no sirve para predecir.
- B: con 50 hogares y 5 000 variables de ruido, seleccionar antes de validar da 1,00; dentro del pipeline el resultado es el esperado para el azar con tan pocos datos.
- C: aquí la diferencia es despreciable porque el preprocesamiento aprende pocos parámetros (medianas y escalas con más de mil hogares). El procedimiento sigue siendo incorrecto, y el pipeline lo evita sin costo.

## Conclusiones

1. Un pipeline convierte el preprocesamiento en parte del modelo: se reajusta en cada pliegue y se aplica igual a datos nuevos.
2. El escalado fue la decisión con mayor efecto medible (+0,074 de AUC en KNN).
3. Los faltantes reales eran casi inexistentes; por eso la elección media/mediana no cambió nada. Al simularlos, la imputación iterativa fue la más robusta.
4. La fuga más grave no es sutil: usar una variable que define la respuesta infla el AUC de 0,72 a 0,99.

## Limitaciones

- No se usan los factores de expansión (`factor07`) en el ajuste; los resultados describen la muestra, no la población.
- Los faltantes de la etapa 5 son simulados; los faltantes reales del Módulo 100 son casi inexistentes (0,65 %).
- El conjunto de prueba tiene solo 66 hogares pobres, por lo que el AUC en prueba es una estimación variable.
- La pobreza es una medida de gasto: el modelo describe asociación con condiciones de vivienda, no causalidad.

## Referencias

Buitinck et al. (2013); Hastie, Tibshirani y Friedman (2009); Kaufman et al. (2012);
Little y Rubin (2019); van Buuren y Groothuis-Oudshoorn (2011). INEI, ENAHO 2025.
