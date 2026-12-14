# Datos originales (ENAHO 2025)

Los archivos originales no se suben al repositorio porque pesan mucho. Para reproducir el análisis:

1. Entrar a la plataforma de microdatos del INEI: https://proyectos.inei.gob.pe/microdatos/
2. Elegir **ENAHO Metodología actualizada → Condiciones de Vida y Pobreza → 2025**.
3. Descargar en formato **CSV** estos dos módulos:
   - **Módulo 34 – Sumaria** (pobreza monetaria del hogar).
   - **Módulo 01 – Características de la vivienda y del hogar** (archivo que termina en `-100`).
4. Descomprimir los ZIP dentro de esta carpeta (`data/raw/`). Los scripts buscan los CSV
   por nombre (`sumaria` y `-100`), incluso dentro de subcarpetas.
5. **No abrir ni guardar los CSV con Excel**: puede dañar los decimales (por ejemplo, la altitud
   2350.55 se convierte en 235055). Se leen directamente con Python.

El archivo procesado de Puno (`data/processed/hogares_puno.csv`) sí está en el repositorio,
por lo que las etapas 2 a 6 se pueden ejecutar sin descargar nada.
