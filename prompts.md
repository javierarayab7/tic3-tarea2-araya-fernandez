# Registro de Prompts (Tarea 2)

Este documento consolida los prompts más relevantes utilizados con herramientas de IA durante el desarrollo del sistema, enfocándose en la resolución de problemas técnicos complejos y su validación.

### 1. Captura y Driver del Sensor (ESP32 - Arduino)
*   **RF Asociado:** RF8, RF9
*   **Etapa:** Inferencia ESP32 - Inicialización del BMI270.
*   **Prompt:** *"El sensor BMI270 responde con Chip ID 0x24 pero al subir el archivo de configuración de 8KB devuelve error 0x02 (Init Error) usando la librería Wire. ¿Cómo se debe subir el config file en ESP32 sin que el chip rechace la configuración?"*
*   **Herramienta:** DeepSeek.
*   **Reflexión:** La IA explicó que el chip requiere escribir la dirección de memoria interna (`INIT_ADDR_0` y `0x5C`) antes de enviar cada bloque de datos (`INIT_DATA`). Se reemplazó la librería genérica por un driver manual de bajo nivel.
*   **Validación:** El monitor serie imprimió `Internal Status (0x21): 0x01`, confirmando la carga exitosa y la lectura correcta de datos en los 3 ejes.
*   **Decisión:** Usado.

### 2. Dataset y Preprocesamiento (Raspberry Pi)
*   **RF Asociado:** RF1, RF2, RF3
*   **Etapa:** Captura/Dataset - Limpieza y Downsampling.
*   **Prompt:** *"Tengo un dataset capturado a 200 Hz, pero los scripts del profesor esperan ventanas de 2 segundos a 50 Hz. Además, el archivo CSV tiene filas con los encabezados repetidos. ¿Cómo puedo promediar los datos para bajar a 50 Hz y limpiar el CSV con Pandas?"*
*   **Herramienta:** DeepSeek.
*   **Reflexión:** Se implementó un script de downsampling (promedio de 4 muestras) para pasar de 200 a 50 Hz. Esto no solo ajustó la ventana a 100 muestras, sino que actuó como un filtro anti-aliasing que mejoró la precisión de la CNN.
*   **Validación:** El nuevo CSV `dataset_completo_50hz.csv` mostró una reducción exacta de filas (1/4 del original) y una desviación estándar menor en reposo.
*   **Decisión:** Usado.

### 3. Entrenamiento y Evaluación (Machine Learning)
*   **RF Asociado:** RF4, RF5, RF6
*   **Etapa:** Entrenamiento - Caída de precisión en CNN y partición por sujeto.
*   **Prompt:** *"La red neuronal CNN (GAF) está dando 0.49 de accuracy, mucho menor que los modelos clásicos. ¿Por qué ocurre esto y cómo se evalúa el modelo entrenando con un sujeto y probando con otro sin hacer trampa?"*
*   **Herramienta:** DeepSeek.
*   **Reflexión:** La baja precisión era porque el modelo estaba viendo ventanas de 0.5 segundos (por el desajuste de Hz). Una vez corregido el downsampling, la precisión subió a 0.99. Para la evaluación, se implementó `GroupKFold` en lugar de `train_test_split` aleatorio para demostrar la capacidad de generalización entre sujetos.
*   **Validación:** Las matrices de confusión (guardadas en `salidas_deep/`) demostraron la desaparición de la confusión entre "saltar" y "trotar" al usar el dataset de 3 minutos.
*   **Decisión:** Ajustado (en la reproducción final con dataset de terceros se usó `LeaveOneGroupOut` / LOSO por tener 3 sujetos).

### 4. Exportación a C y Límites del Hardware
*   **RF Asociado:** RF7, RF12
*   **Etapa:** Exportación a C - Error de compilación en Arduino.
*   **Prompt:** *"Al compilar el código en Arduino con los nuevos modelos C, sale el error 'text section exceeds available space' (125% de uso). ¿Cómo soluciono esto sin borrar modelos?"*
*   **Herramienta:** DeepSeek.
*   **Reflexión:** La IA sugirió cambiar el esquema de particiones del ESP32 en Arduino IDE de "Default" a "Huge APP (3MB No OTA/1MB SPIFFS)". Se optimizó también el uso de Strings por `snprintf`.
*   **Validación:** El Sketch subió al 93% de memoria, compiló y superó la autoprueba (`RESULTADO: OK, el C reproduce a Python`).
*   **Decisión:** Usado.

### 5. Servidor, GUI y Comunicación (Raspberry Pi)
*   **RF Asociado:** RF9, RF10, RF11
*   **Etapa:** Servidor/GUI - Error de JSON y cambio de modelo en vivo.
*   **Prompt:** *"El servidor de Python lanza 'Extra data: line 1 column 98' al recibir datos del ESP32. Parece que los JSON se envían pegados. Además, necesito cambiar el modelo del ESP32 desde un ComboBox en la GUI."*
*   **Herramienta:** DeepSeek.
*   **Reflexión:** Los JSON pegados (`{...}{...}`) se solucionaron usando `json.JSONDecoder().raw_decode()` en un bucle. Para cambiar de modelo, se agregó un ComboBox que envía un JSON con la etiqueta del modelo; el ESP32 lo recibe, actualiza una variable y responde confirmando el modelo activo.
*   **Validación:** En la GUI se observó la actualización dinámica de la actividad y la confianza. Al cambiar a SVM, el Monitor Serie del ESP32 confirmó el cambio de modelo activo sin reiniciar.
*   **Decisión:** Usado.

### 6. Reproducción final con dataset de terceros (14-12-2026)
*   **RF Asociado:** RF1 (incumplido), RF6, RF7
*   **Etapa:** Preparación de dataset de terceros, anonimización, evaluación por sujeto, compilación C en Windows y documentación de entrega.
*   **Prompt:** *"Tengo CSVs de terceros en dos formatos: unos en g y otros en m/s² con ax_raw y range_g; además un sujeto con el sensor rotado (gravedad en ay) y sin la clase correr. ¿Cómo unifico unidades automáticamente, excluyo ese sujeto sin contaminar el entrenamiento y evalúo generalización entre personas con solo 3 sujetos en scikit-learn?"*
*   **Herramienta:** DeepSeek.
*   **Reflexión:** Se implementó `preparar_dataset_tercero.py` con autodetección de unidades (`ax_raw` presente o max|a|>5 g → dividir por 9.80665) y downsampling 200→50 Hz promediando cada 4 muestras dentro de cada sesión+sujeto+clase. Se excluyó al sujeto original `S_02` (sesiones `session_..._S02.csv`) por orientación rotada (gravedad en `ay≈0.97 g` frente a `ax≈±1 g` en el resto) y por no contener la clase obligatoria `correr`; se excluyó `quieto` por no estar presente en todos los sujetos (opcional según el enunciado). Los sujetos finales del dataset procesado son `S_01`, `S_02` y `S_03`, anonimizados desde S_01 original, Diegosan→S_02 y Vichovas→S_03. Para evaluación por sujeto se usó `LeaveOneGroupOut` (LOSO, 3 folds) en `evaluar_group_split.py`.
*   **Validación:** LOSO F1-macro: RF 0.672 ± 0.244, SVM 0.538 ± 0.126, NB 0.434 ± 0.070 (caída esperable frente al split aleatorio por solo 3 sujetos y 40–60 s/clase/sujeto). El código C exportado se compiló en Windows con `clang`/`gcc` nativo usando las banderas del `Makefile` (sin `make`) y `prueba_pc` imprimió `RESULTADO: OK, el C reproduce a Python (0 discrepancias)` en los 9 modelos.
*   **Decisión:** Usado. Se descartó explícitamente la idea de replicar sintéticamente los 50 s de `quieto` para simular 3 minutos: introduciría fuga de datos y simularía artificialmente RF1.