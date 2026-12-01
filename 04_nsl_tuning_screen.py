# NSL-KDD baseline tuning screen (Colab cell). Training folds 0-2 only; the test file is not touched.
# Expected first line: XGB depth 8, no weights = 0.9353 macro-F1. Result file: nsl_round1_check.csv
import os, time, shutil, numpy as np, pandas as pd
from google.colab import drive
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
drive.mount('/content/drive'); D = "/content/drive/MyDrive/phd_data/"

fam = {}
for n in "back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb".split(): fam[n]="DoS"
for n in "ipsweep nmap portsweep satan mscan saint".split(): fam[n]="Probe"
for n in ("ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop").split(): fam[n]="R2L"
for n in "buffer_overflow loadmodule perl rootkit httptunnel ps sqlattack xterm".split(): fam[n]="U2R"
fam["normal"]="Normal"
classes = ["DoS","Normal","Probe","R2L","U2R"]; cid = {c:i for i,c in enumerate(classes)}
tr = pd.read_csv(D+"KDDTrain+.txt", header=None, sep=None, engine="python")
y = tr[41].astype(str).str.strip().map(fam).map(cid).values
X = tr.drop(columns=[41,42]); X.columns = range(X.shape[1])
fold = np.load(D+"nsl_fold_s0.npy"); assert len(X)==len(y)==len(fold)==125973
dev = "cuda" if shutil.which("nvidia-smi") else "cpu"
prep = lambda: ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), [1,2,3])], remainder="passthrough", sparse_threshold=0)
sbal = lambda t: np.sqrt(compute_sample_weight("balanced", t)); bal = lambda t: compute_sample_weight("balanced", t)
xg = lambda: XGBClassifier(objective="multi:softprob", n_estimators=300, learning_rate=0.1, max_depth=8, tree_method="hist", device=dev, random_state=0)
rf = lambda **c: (lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0, **c))

def cv(make, w=None, folds=(0,1,2)):
    yt, yp = [], []
    for k in folds:
        te = fold==k; trn = ~te
        pp = prep().fit(X[trn]); A, B = pp.transform(X[trn]).astype("float32"), pp.transform(X[te]).astype("float32")
        m = make(); m.fit(A, y[trn], **({} if w is None else {"sample_weight": w(y[trn])}))
        yp.append(m.predict(B)); yt.append(y[te])
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    return round(f1_score(yt, yp, average="macro"), 4), np.round(f1_score(yt, yp, average=None, labels=range(5)), 3)

jobs = [("XGB d8 no weights", xg, None), ("XGB d8 sqrt-balanced", xg, sbal), ("XGB d8 balanced", xg, bal),
        ("RF old (sqrt, leaf1, none)", rf(), None),
        ("RF mf0.5 leaf3 bal_sub", rf(max_features=0.5, min_samples_leaf=3, class_weight="balanced_subsample"), None),
        ("RF sqrt leaf1 bal_sub", rf(class_weight="balanced_subsample"), None)]
out = D + "nsl_round1_check.csv"
rows = pd.read_csv(out).values.tolist() if os.path.exists(out) else []
done = {r[0] for r in rows}
for name, make, w in jobs:
    if name in done: continue
    t0 = time.time(); s, pc = cv(make, w); rows.append([name, s, str(list(map(float, pc))), round(time.time()-t0)])
    pd.DataFrame(rows, columns=["setting","macro-F1 folds 0-2","per-class F1","seconds"]).to_csv(out, index=False); print(rows[-1])
