# Tabla comparativa de los 6 modelos (reproducción con dataset de terceros)

- Dataset final: `datos/dataset_tercero_50hz_3sujetos.csv` — 31,131 filas; sujetos finales **`S_01`, `S_02`, `S_03`** (anonimizados: S_01 original; Diegosan→S_02; Vichovas→S_03).
- Exclusión: sujeto original `S_02` (sesiones `session_..._S02.csv`, orientación rotada `ay≈0.97 g` y sin clase `correr`) y clase `quieto` (ausente en todos los sujetos; opcional según enunciado).
- Ventana: 100 muestras (2 s @ 50 Hz), solape 50 %, 608–610 ventanas; 4 clases: caminar, correr, saltar, trotar.
- Protocolo A: split aleatorio 70/15/15 (`random_state=42`).
- Protocolo B: LOSO (Leave-One-Subject-Out) de 3 folds para los 3 modelos ML.
- Verificación C/Python (`prueba_pc`): `RESULTADO: OK, el C reproduce a Python (0 discrepancias)`.

| Modelo | F1 aleatorio (val) | F1 aleatorio (test) | F1 LOSO (macro ± std) | t_inf PC Python (ms/ventana) | t_inf RPi* (ms) | Memoria en disco | Parámetros (.keras) / Flash ESP32 (mini) | t_inf C en PC (µs/ventana) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.955 | — | 0.538 ± 0.126 | 0.0204 | 1.77 | 35.2 KB (.joblib) | — / 14.43 KB | 5 |
| Naive Bayes | 0.943 | — | 0.434 ± 0.070 | 0.0138 | 4.18 | 4.9 KB (.joblib) | — / 1.109 KB | 1 |
| Random Forest | 0.989 | 1.000 | 0.672 ± 0.244 | 0.2509 | 18.96 | 345.8 KB (.joblib) | — / 14.41 KB | 1 |
| CNN-GAF | 0.834 | 0.798 | N/D (no ejecutado LOSO) | 0.7402 | 1.30 | 406.9 KB (.keras) / 37.2 KB (.tflite) | 28,452 / 28.20 KB | 480 |
| LSTM | 0.944 | 0.920 | N/D (no ejecutado LOSO) | 0.7086 | 10.06 | 405.1 KB (.keras) / 58.8 KB (.tflite) | 31,012 / 20.33 KB | 377 |
| CNN+LSTM (Stacking) | 1.000 | 1.000 | N/D (no ejecutado LOSO) | 2.5749 | 11.46 | 408.5 KB (.keras) / 107.4 KB (.tflite) | 65,540 / 6.64 KB | <1 |

\* Tiempos RPi: **reportados en el digest original** (medidos antes de entregar la RPi; no hay hardware disponible para re-medir). Tiempos PC actuales: Python con `time.perf_counter()` sobre ventanas de test; C con `prueba_pc` (modelos mini exportados por `05_entrenar_esp32.py`).

**Evidencia `prueba_pc` (C vs Python, 92 ventanas de test):**

| Modelo | Coincide | dif_max | µs/ventana |
|---|---:|---:|---:|
| Características | 92/92 | 6.76e-07 | 41 |
| Naive Bayes | 92/92 | 0.00e+00 | 1 |
| Árbol | 92/92 | 0.00e+00 | 0 |
| Random Forest | 92/92 | 0.00e+00 | 1 |
| SVM RBF | 92/92 | 0.00e+00 | 5 |
| KNN | 92/92 | 0.00e+00 | 8 |
| Imagen GAF | 92/92 | 0.00e+00 | 2 |
| CNN | 92/92 | 2.80e-06 | 480 |
| LSTM | 92/92 | 5.66e-07 | 377 |
| Stacking | 92/92 | 5.13e-06 | 0 |
| Regresión LSTM | 20/20 | 2.38e-07 | 314 |

**Conclusiones:**
- Split aleatorio: RF y Stacking son los mejores (F1 ≈ 1.00 en test); Naive Bayes el más débil (~0.94).
- LOSO: RF mantiene el mejor F1 (0.672), seguido de SVM (0.538) y NB (0.434). La caída respecto al split aleatorio es esperable con solo 3 sujetos y 40–60 s/clase/sujeto (firma de marcha individual). El digest original (dataset propio, más grande) mencionaba una expectativa teórica de caída de 10–15 % (no medida con Group Split).
- Latencia/memoria: SVM, NB y CNN-GAF son los más rápidos; Stacking el más pesado en inferencia Python (2.57 ms) y con más parámetros (65,540). En C todos son ≤ 480 µs/ventana.