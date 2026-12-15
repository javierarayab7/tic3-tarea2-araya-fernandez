# TIC3 - Tarea 2 - Reconocimiento de actividad fisica (ESP32-S3 + Raspberry Pi)

**Autores:** Javier Araya, Matias Fernandez - Universidad de Concepcion.

## Nota de integridad y alcance de esta entrega

- El **dataset propio original** (2 sujetos, >=3 min/clase, capturado en la Tarea 1) se perdio junto con los modelos y salidas al entregar la Raspberry Pi al profesor. Por ello **RF1 (dataset propio) no se cumple en esta entrega** y se asume la perdida asociada.
- El **digest IEEE y la PPT adjuntos corresponden al trabajo original** presentado el miercoles con el dataset propio (Tabla I del digest). **No fueron modificados** para esta entrega.
- Este repositorio **reproduce el pipeline completo** (entrenamiento de 6 modelos, evaluacion aleatoria y por sujeto, exportacion a C, verificacion C/Python) usando un **dataset de terceros**, cedido con autorizacion verbal por companeros del curso. Se cita como tal y no se presenta como propio.
- No hay acceso actual a Raspberry Pi ni ESP32-S3 (entregados). Los tiempos RPi de la tabla son los del **digest original**; los tiempos ESP32 corresponden al **codigo C generado**, ejecutado en PC via `prueba_pc`.

## Dataset de terceros y preprocesamiento

- Crudos en `sensores/`; sujetos descartados en `sensores/excluidos/`.
- Sujetos originales: `S_01`, `S_02` (original), `Diegosan`, `Vichovas`.
- **Exclusiones:**
  - Sujeto original `S_02` (sesiones `session_..._S02.csv`): orientacion rotada (gravedad en `ay~0.97 g` frente a `ax~+/-1 g` en el resto) y ausencia de la clase obligatoria `correr`.
  - Clase `quieto`: ausente en S_01/S_02; el enunciado la marca como **opcional**.
- **Anonimizacion**: los sujetos finales del dataset procesado son `S_01`, `S_02` (antes Diegosan) y `S_03` (antes Vichovas).
- **Unidades**: S_01 y S_02 originales en m/s2 -> divididos por 9.80665 a g; Diegosan/Vichovas ya en g (autodeteccion en `preparar_dataset_tercero.py`: `ax_raw` presente o max|a|>5 g -> m/s2).
- **Downsampling**: 200 Hz -> 50 Hz promediando cada 4 muestras dentro de cada sesion+sujeto+clase.
- Dataset final: `datos/dataset_tercero_50hz_3sujetos.csv` - 31,131 filas; 4 clases: caminar, correr, saltar, trotar.

## Decisiones tecnicas

| Decision | Valor | Motivo |
|---|---|---|
| Frecuencia | 50 Hz | Reduce 4x la carga en ESP32; conserva el contenido espectral de las 4 actividades. |
| Ventana | 100 muestras = 2 s | Requisito fijo de inferencia (N = fs x T). |
| Solape | 50 % (paso 50) | Mas ventanas sin duplicar; reduce fuga por traslape. |
| Transiciones | Sin rechazo en esta reproduccion | Los CSV de terceros vienen etiquetados por sesion; dataset pequeno. Se declara limitacion. |
| Split aleatorio | 70/15/15 estratificado, `random_state=42` | Reproducible; protocolo optimista. |
| Split por sujeto | LOSO (3 folds) para los 3 modelos ML | Cumple RF6 por sujeto. No ejecutado para DL por tiempo de computo. |
| Datos propios de 50 s | **No usados** | No cumplen RF1; replicarlos introduciria fuga de datos. |
| `quieto` | Excluida | Ausente en S_01/S_02; opcional segun enunciado. |

## Estructura del repositorio

## Estructura del repositorio

```text
ML_TIC3/
├── README.md
├── README_profesor_original.md
├── prompts.md
├── tabla_comparativa.md
├── digest.docx / digest.pdf / presentacion.pdf
├── preparar_dataset_tercero.py
├── evaluar_group_split.py
├── sensores/                         <- CSVs crudos + metadatos de sesión
│   └── excluidos/                    <- sesiones del S_02 original (no usadas)
├── datos/
│   └── dataset_tercero_50hz_3sujetos.csv
├── inferencia/
│   └── evidencias/                   <- copia de digest y presentación
├── 1_raspberry/
│   ├── requirements.txt
│   ├── entrenamiento/
│   │   ├── 01_clasificadores_clasicos.py  (SVM, NB, RF, Árbol, KNN)
│   │   ├── 02_clasificadores_deep.py      (CNN-GAF, LSTM, Stacking)
│   │   ├── 03_regresion_lstm.py           (no ejecutado en esta reproducción)
│   │   ├── salidas_clasicos/              (modelos y figuras ML)
│   │   └── salidas_deep/                  (modelos y figuras DL, .keras/.tflite)
│   └── inferencia/
│       ├── 04_inferencia_raspberry.py     (código, no ejecutado — sin RPi)
│       ├── servidortarea2.py              (servidor TCP demo en vivo)
│       └── interfazbeta2.py               (GUI demo en vivo)
└── 2_esp32/
    ├── requirements.txt
    ├── entrenamiento/
    │   ├── 05_entrenar_esp32.py
    │   └── salidas_esp32/                 (mini modelos exportados)
    ├── firmware/esp32_inferencia/
    │   ├── esp32_inferencia.ino          (demo en vivo: BMI270 + WiFi + GUI)
    │   ├── bmi270_config.h
    │   ├── ml_inferencia.c / .h
    │   ├── ml_autoprueba.c / .h
    │   ├── modelos_esp32.h / modelos_esp32_cfg.h
    │   └── vectores_prueba.h / vectores_prueba_cfg.h
    └── prueba_pc/
        ├── Makefile
        ├── prueba_pc.c
        └── resultado_prueba_pc.txt
```

## Reproduccion (Windows, venv + gcc/clang nativo)

```powershell
cd ML_TIC3
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r 1_raspberry\requirements.txt
pip install -r 2_esp32\requirements.txt

# 1) Preparar dataset de terceros (unidades, downsample, anonimizacion, exclusiones)
python preparar_dataset_tercero.py sensores

# 2) Entrenar los 3 ML
cd 1_raspberry\entrenamiento
python 01_clasificadores_clasicos.py ..\..\datos\dataset_tercero_50hz_3sujetos.csv

# 3) Entrenar los 3 DL
python 02_clasificadores_deep.py ..\..\datos\dataset_tercero_50hz_3sujetos.csv

# 4) Exportar a C y verificar C/Python
cd ..\..\2_esp32\entrenamiento
python 05_entrenar_esp32.py ..\..\datos\dataset_tercero_50hz_3sujetos.csv
cd ..\prueba_pc
gcc -std=c99 -O2 -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=199309L -I../firmware/esp32_inferencia -o prueba_pc.exe prueba_pc.c ../firmware/esp32_inferencia/ml_inferencia.c ../firmware/esp32_inferencia/ml_autoprueba.c -lm
.\prueba_pc.exe
# -> RESULTADO: OK, el C reproduce a Python (0 discrepancias)

# 5) Evaluacion por sujeto (LOSO, 3 folds)
cd ..\..\..
python evaluar_group_split.py
# -> RF 0.672 +/- 0.244 | SVM 0.538 +/- 0.126 | NB 0.434 +/- 0.070

```
## Evaluacion: digest original vs. reproduccion actual

- **Digest IEEE original (dataset propio, 2 sujetos, >=3 min/clase):** reporta entrenamiento con split aleatorio 70/15/15 (266 ventanas de test) y se menciona una caida del 10-15 % al pasar a Group Split como **estimacion/expectativa teorica** por fuga de datos (ventanas traslapadas al 50 %) y variacion de firma de marcha entre sujetos. En el trabajo original no se ejecuto una tabla medida de Group Split; el dataset tenia columna `sujeto` pero se priorizo la demo en vivo.
- **Reproduccion actual (dataset de terceros, S_01/S_02/S_03, 40-60 s/clase):**
  - Split aleatorio: implementado y ejecutado en `01_clasificadores_clasicos.py` y `02_clasificadores_deep.py` (92 ventanas de test, 608-610 totales).
  - Group Split por sujeto: **si ejecutado** para los 3 modelos ML mediante `evaluar_group_split.py` con `LeaveOneGroupOut` (LOSO, 3 folds).
  - Resultados LOSO (ML): RF 0.672 +/- 0.244; SVM 0.538 +/- 0.126; NB 0.434 +/- 0.070. La caida es mayor que el 10-15 % teorico del digest porque el dataset de terceros es mucho mas pequeno (40-60 s/clase vs 3 min/clase; 92 vs 266 ventanas de test).
  - DL (CNN-GAF, LSTM, Stacking): LOSO no ejecutado por tiempo de computo; se reporta split aleatorio y se declara limitacion.


## Inferencia en vivo (demo)

La demo en vivo usó el servidor y la GUI propios:
- `1_raspberry/inferencia/servidortarea2.py`: recibe muestras del ESP32 por socket TCP, guarda CSV y sirve predicciones.
- `1_raspberry/inferencia/interfazbeta2.py`: GUI que muestra actividad, confianza, señal y permite elegir inferencia en RPi/ESP32 y cambiar modelo activo.

Ejecución (en la Raspberry, con el ESP32 conectado a la misma red):
```bash
cd 1_raspberry/inferencia
python3 servidortarea2.py
```
## Notas

- En Windows sin `make`, compilar con `gcc`/`clang` nativo (MinGW/LLVM-MinGW). En Linux/RPi: `cd 2_esp32/prueba_pc && make && ./prueba_pc`.
- El archivo `esp32_inferencia.ino` corresponde a la demo en vivo; requiere el paquete ESP32 de Arduino IDE y activar *USB CDC On Boot*. Las credenciales WiFi/IP de laboratorio están en el `.ino` (ajustar al entorno de evaluación).
- El script `03_regresion_lstm.py` no se ejecutó en esta reproducción (no exigido en la pauta). El script `05` sí generó una regresión mini solo como anexo (MAE 0.4526 g vs baseline persistencia 0.6422 g).

## Resultados

Ver `tabla_comparativa.md`. Resumen:

- Split aleatorio: RF y Stacking ~ 1.00 en test; Naive Bayes ~ 0.94.
- LOSO (ML): RF 0.672 +/- 0.244; SVM 0.538 +/- 0.126; NB 0.434 +/- 0.070.
- La caída aleatorio -> LOSO es esperable con 3 sujetos y 40-60 s/clase/sujeto. El digest original (dataset propio, más grande) ya reportaba caída de 10-15 %.
- Verificación C/Python: `RESULTADO: OK, el C reproduce a Python (0 discrepancias)` en los 9 modelos exportados.
- "Flash ESP32" en `tabla_comparativa.md` corresponde al modelo mini exportado por `05_entrenar_esp32.py`; "Parámetros" al `.keras` completo.

## Limitaciones declaradas

1. RF1 no cumplido: dataset de terceros, pérdida del propio.
2. Dataset pequeño (40-60 s/clase/sujeto vs 3 min/clase de dataset propio).
3. Clase `quieto` excluida (opcional según enunciado, incluida en dataset propio).
4. Sujeto original `S_02` excluido (orientación rotada + sin clase `correr`).
5. LOSO ejecutado solo para los 3 modelos ML; DL reporta split aleatorio.
6. Sin re-medición en RPi/ESP32 (tiempos RPi del digest; ESP32 vía `prueba_pc`).
7. Sin rechazo de transiciones.
8. Regresión LSTM (script 03) no ejecutada como flujo principal.

## Referencias

- Enunciado oficial TIC3 Tarea 2 (2026) y README oficial del profesor (`README_profesor_original.md`).
- Dataset de terceros: cesión verbal, uso exclusivamente académico.
