import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("datos/dataset_tercero_50hz_3sujetos.csv")
W, STEP = 100, 50


def features(w):
  feats = []
  for c in ("ax", "ay", "az"):
    x = w[c].values.astype(float)
    feats += [x.mean(), x.std(), x.min(), x.max(), np.sqrt(np.mean(x**2))]
    feats += [np.mean(np.diff(np.sign(x)) != 0)]
    sp = np.abs(np.fft.rfft(x - x.mean()))
    feats += [sp.mean(), sp.std(), sp.max(), float(np.argmax(sp))]
  feats += [
      np.corrcoef(w.ax, w.ay)[0, 1],
      np.corrcoef(w.ax, w.az)[0, 1],
      np.corrcoef(w.ay, w.az)[0, 1],
  ]
  return np.nan_to_num(feats)


X, y, g = [], [], []
for suj, d in df.groupby("sujeto"):
  for lbl, s in d.groupby("label"):
    s = s.reset_index(drop=True)
    for i in range(0, len(s) - W + 1, STEP):
      w = s.iloc[i : i + W]
      X.append(features(w))
      y.append(lbl)
      g.append(suj)

X, y, g = np.array(X), np.array(y), np.array(g)
print("Ventanas:", X.shape, "Sujetos:", np.unique(g))

models = {
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

logo = LeaveOneGroupOut()
for name, m in models.items():
  f1s, accs = [], []
  for tr, te in logo.split(X, y, groups=g):
    m.fit(X[tr], y[tr])
    p = m.predict(X[te])
    f1s.append(f1_score(y[te], p, average="macro"))
    accs.append(accuracy_score(y[te], p))
  print(
      f"{name:15s} LOSO F1-macro={np.mean(f1s):.3f} +/- {np.std(f1s):.3f} "
      f" acc={np.mean(accs):.3f}"
  )