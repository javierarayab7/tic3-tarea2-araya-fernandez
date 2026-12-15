import socket
import json
import threading
import queue
import tkinter as tk
from tkinter import ttk
from collections import deque
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

IP = "0.0.0.0"
PUERTO = 8080
cola_gui = queue.Queue()
cliente_socket = None

def hilo_servidor():
    global cliente_socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((IP, PUERTO))
    s.listen(1)
    print(f"Servidor escuchando en {PUERTO}...")
    
    while True:
        conn, addr = s.accept()
        cliente_socket = conn # <--- GUARDAMOS LA CONEXIÓN
        print(f"ESP32 conectado desde {addr}")
        buffer = ""
        with conn:
            while True:
                try:
                    data = conn.recv(1024)
                    if not data: break
                    buffer += data.decode('utf-8')
                    while "\n" in buffer:
                        linea, buffer = buffer.split("\n", 1)
                        if not linea.strip(): continue
                        try:
                            decoder = json.JSONDecoder()
                            pos = 0
                            while pos < len(linea):
                                try:
                                    msg, index = decoder.raw_decode(linea[pos:])
                                    cola_gui.put(msg)
                                    pos += index
                                    while pos < len(linea) and linea[pos].isspace():
                                        pos += 1
                                except json.JSONDecodeError:
                                    break
                        except Exception as e:
                            print("Error JSON:", e, linea)
                except ConnectionResetError:
                    print("El ESP32 se desconectó abruptamente.")
                    break
        cliente_socket = None
# --- INTERFAZ GRÁFICA ---
root = tk.Tk()
root.title("Monitoreo Tarea 2 - Inferencia ESP32")
root.geometry("1000x700")
root.configure(bg="#252526")
#root.attributes('-fullscreen', True)


style = ttk.Style()
style.theme_use("clam")
style.configure("TLabel", background="#252526", foreground="#d4d4d4")

# --- PANEL DE ESTADO 
frame_top = tk.Frame(root, bg="#252526") # Fondo oscuro
frame_top.pack(fill="x", padx=10, pady=15)

# Fijamos el ancho (width) para que no se muevan
label_actividad = tk.Label(frame_top, text="Actividad: ---", font=("Arial", 18, "bold"), fg="#00ff00", bg="#252526", width=20, anchor="w")
label_actividad.pack(side="left", padx=10)

label_confianza = tk.Label(frame_top, text="Confianza: --- | Tiempo: --- ms", font=("Arial", 12), fg="#d4d4d4", bg="#252526", width=30, anchor="w")
label_confianza.pack(side="left", padx=10)

# 2. Selector de modelo
tk.Label(frame_top, text="| Modelo:", font=("Arial", 11), fg="#d4d4d4", bg="#252526").pack(side="left", padx=(20, 5))
combo_modelos = ttk.Combobox(frame_top, values=["TODOS", "SVM", "CNN", "LSTM"], state="readonly", width=10, font=("Arial", 11))
combo_modelos.set("TODOS")
combo_modelos.pack(side="left")

# 3. Label que indica qué modelo está usando el ESP32
label_modelo_esp32 = tk.Label(frame_top, text="ESP32 usa: ---", font=("Arial", 12, "italic"), fg="#00d2ff", bg="#252526")
label_modelo_esp32.pack(side="left", padx=20)

# 4. Función del botón de cambio
def enviar_cambio_modelo(event):
    if cliente_socket:
        modelo = combo_modelos.get()
        comando = f'{{"tipo":"CAMBIO_MODELO","modelo":"{modelo}"}}\n'
        cliente_socket.sendall(comando.encode('utf-8'))
        print(f"Comando enviado: {modelo}")

combo_modelos.bind("<<ComboboxSelected>>", enviar_cambio_modelo)

# Gráficos
MAX_PUNTOS = 150
datos = {"ax": deque(maxlen=MAX_PUNTOS), "ay": deque(maxlen=MAX_PUNTOS), "az": deque(maxlen=MAX_PUNTOS)}
figura = Figure(figsize=(6, 4), dpi=100, facecolor='#252526')
eje = figura.add_subplot(111)
eje.set_facecolor('#1e1e1e')
eje.grid(True, linestyle='--', alpha=0.3)
eje.tick_params(colors='#d4d4d4')
lineas = {k: eje.plot([], [], label=k.upper())[0] for k in datos}
eje.legend()
canvas = FigureCanvasTkAgg(figura, master=root)
canvas.get_tk_widget().pack(fill="both", expand=True, padx=10)

def actualizar():
    try:
        while True:
            msg = cola_gui.get_nowait()
            tipo = msg.get("tipo")
            
            if tipo == "DATA":
                datos["ax"].append(msg["ax_g"])
                datos["ay"].append(msg["ay_g"])
                datos["az"].append(msg["az_g"])
                
                for k in datos:
                    lineas[k].set_data(range(len(datos[k])), datos[k])
                eje.relim()
                eje.autoscale_view()
                canvas.draw_idle()
                
            elif tipo == "PREDICTION":
                # Actualizar actividad
                label_actividad.config(text=f"Actividad: {msg['actividad'].upper()}")
                
                # Extraer confianza y tiempo (el .get evita errores si no llega el dato)
                conf = msg.get('confianza', 0) * 100
                tiempo = msg.get('tiempo_ms', 0)
                
                # Actualizar confianza y tiempo en el mismo texto
                label_confianza.config(text=f"Confianza: {conf:.1f}% | Tiempo: {tiempo:.1f} ms")
                
                # Actualizar el modelo que reporta el ESP32
                modelo_esp = msg.get("modelo_activo", "---")
                label_modelo_esp32.config(text=f"ESP32 usa: {modelo_esp}")
    except queue.Empty:
        pass
    root.after(50, actualizar)

threading.Thread(target=hilo_servidor, daemon=True).start()
root.after(50, actualizar)
root.mainloop()
