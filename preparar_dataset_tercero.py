import sys, glob, os, re
import numpy as np
import pandas as pd

G = 9.80665
CARPETA = sys.argv[1] if len(sys.argv) > 1 else "sensores"
archivos = sorted(glob.glob(os.path.join(CARPETA, "*.csv")))
print(f"Encontrados {len(archivos)} CSV en {CARPETA}")
if not archivos:
    sys.exit("No hay CSV. Revisa la ruta de la carpeta.")

def norm_sujeto(s, fname):
    s = str(s).strip()
    if s and s.lower() not in ("nan", "none", ""):
        pass
    else:
        s = os.path.splitext(os.path.basename(fname))[0]
    su = s.upper().replace("_", "")
    if su == "S01": return "S_01"
    if su == "S02": return "S_02"
    return s  # Diegosan, Vichovas, etc.

def norm_label(x):
    x = str(x).strip().lower()
    # homogeneizar sinónimos si aparecen
    alias = {"trote": "trotar", "running": "correr", "jogging": "trotar", "jump": "saltar",
             "static": "quieto", "still": "quieto", "idle": "quieto"}
    return alias.get(x, x)

frames = []
for f in archivos:
    df = pd.read_csv(f)
    cols = {c.lower(): c for c in df.columns}
    # sujeto
    col_s = next((cols[k] for k in ("sujeto","subject","id","persona","user") if k in cols), None)
    df["sujeto"] = [norm_sujeto(v, f) if col_s else norm_sujeto("", f) for v in (df[col_s] if col_s else [""]*len(df))]
    # label
    col_l = next((cols[k] for k in ("label","etiqueta","clase","activity") if k in cols), None)
    if not col_l: print("SIN label:", f); continue
    df["label"] = df[col_l].map(norm_label)
    # ejes
    for c in ("ax","ay","az"):
        if c not in df.columns:
            print("Falta columna", c, "en", f); break
    # timestamp
    col_t = next((cols[k] for k in ("timestamp_ms","timestamp","time","t_ms") if k in cols), None)
    if col_t:
        t = df[col_t]
        if pd.api.types.is_numeric_dtype(t):
            df["timestamp_ms"] = pd.to_numeric(t, errors="coerce")
        else:
            df["timestamp_ms"] = (pd.to_datetime(t, errors="coerce").astype("int64") // 10**6)
    else:
        df["timestamp_ms"] = np.arange(len(df)) * 5.0  # asume 200 Hz
    # Hz por archivo
    dt = np.nanmedian(np.diff(df["timestamp_ms"].values.astype(float)))
    hz = 1000.0/dt if dt and dt > 0 else np.nan
    # Unidades: m/s² si hay raw o magnitud > 5 g
    mag = np.nanmax(np.abs(df[["ax","ay","az"]].to_numpy(dtype=float)))
    conv = ("ax_raw" in cols) or (mag > 5.0)
    if conv:
        for c in ("ax","ay","az"):
            df[c] = pd.to_numeric(df[c], errors="coerce") / G
    df["sesion"] = os.path.splitext(os.path.basename(f))[0]
    print(f"{os.path.basename(f):45s} n={len(df):7d} hz≈{hz:5.1f} conv={'m/s2->g' if conv else 'ya en g':7s} suj={df['sujeto'].value_counts().to_dict()} lbl={df['label'].unique().tolist()}")
    frames.append(df[["sesion","sujeto","label","timestamp_ms","ax","ay","az"]])

full = pd.concat(frames, ignore_index=True).dropna(subset=["ax","ay","az","label"])
print("\n--- Totales por sujeto x label (200 Hz, antes de downsample) ---")
print(full.groupby(["sujeto","label"]).size().unstack(fill_value=0))

print("\n--- Orientación: media de ejes en 'quieto' por sujeto ---")
q = full[full["label"]=="quieto"]
if len(q):
    print(q.groupby("sujeto")[["ax","ay","az"]].mean().round(3))
else:
    print("No hay 'quieto'; revisa otro label estable.")

# Downsample 200->50 Hz (promedio de 4) DENTRO de cada sesión+sujeto+label
def down4(g):
    g = g.reset_index(drop=True)
    return g.groupby(g.index // 4).agg(
        sesion=("sesion","first"), sujeto=("sujeto","first"), label=("label","first"),
        timestamp_ms=("timestamp_ms","first"), ax=("ax","mean"), ay=("ay","mean"), az=("az","mean")
    ).reset_index(drop=True)

out = []
for (ses, suj, lbl), g in full.groupby(["sesion","sujeto","label"], sort=False):
    out.append(down4(g))
ds = pd.concat(out, ignore_index=True)
os.makedirs("datos", exist_ok=True)

# Anonimizacion + exclusion del S_02 original (session_..._S02)
MAP = {"S_01": "S_01", "S_02": "S_EXCLUIDO", "Diegosan": "S_02", "Vichovas": "S_03"}
ds["sujeto"] = ds["sujeto"].replace(MAP)
ds = ds[ds["sujeto"] != "S_EXCLUIDO"].reset_index(drop=True)

ds.to_csv("datos/dataset_tercero_50hz_3sujetos.csv", index=False)
print(f"\nGuardado datos/dataset_tercero_50hz_3sujetos.csv con {len(ds)} filas (50 Hz).")
print("Muestras por sujeto x label a 50 Hz:")
print(ds.groupby(["sujeto","label"]).size().unstack(fill_value=0))