# NSL-KDD: tuned base models, 10-fold grouped OOF probabilities and official-test probabilities (Colab cell).
# Saves per fold so it resumes after a runtime reset. Needs KDDTrain+.txt and KDDTest_Labelled.txt (attack names in column 41).
import os, time, shutil, numpy as np, pandas as pd
from google.colab import drive
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier
drive.mount('/content/drive'); D = "/content/drive/MyDrive/phd_data/"

fam = {}
for n in "back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb".split(): fam[n]="DoS"
for n in "ipsweep nmap portsweep satan mscan saint".split(): fam[n]="Probe"
for n in ("ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop").split(): fam[n]="R2L"
for n in "buffer_overflow loadmodule perl rootkit httptunnel ps sqlattack xterm".split(): fam[n]="U2R"
fam["normal"]="Normal"
classes = ["DoS","Normal","Probe","R2L","U2R"]; cid = {c:i for i,c in enumerate(classes)}
def load(f):
    d = pd.read_csv(D+f, header=None, sep=None, engine="python")
    best, hit = None, 0
    for c in range(d.shape[1]-1, max(d.shape[1]-4, 0), -1):
        h = d[c].astype(str).str.strip().str.lower().map(fam).notna().mean()
        if h > hit: best, hit = c, h
    assert hit > 0.99, f"{f}: no column holds attack names"
    return d.iloc[:, :41].copy(), d[best].astype(str).str.strip().str.lower().map(fam).map(cid).values.astype(int)
X, y = load("KDDTrain+.txt"); Xt, yt = load("KDDTest_Labelled.txt")
fold = np.load(D+"nsl_fold_s0.npy")
tc = np.bincount(yt, minlength=5)
assert len(Xt)==22544 and tc[3]==2752 and tc[4]==200, "test file is not the standard KDDTest+ with attack names"

dev = "cuda" if shutil.which("nvidia-smi") else "cpu"
prep = lambda: ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), [1,2,3])], remainder="passthrough", sparse_threshold=0)
bal = lambda t: compute_sample_weight("balanced", t)
mk_x = lambda: XGBClassifier(objective="multi:softprob", n_estimators=300, learning_rate=0.1, max_depth=8, tree_method="hist", device=dev, random_state=0)
mk_r = lambda s=0: RandomForestClassifier(n_estimators=300, max_features=0.5, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=s)

for name, mk, w in [("xgb_b", mk_x, True), ("rf_t", mk_r, False)]:
    for k in range(10):
        f = D + f"nsl_fold{k}_{name}.npy"
        if os.path.exists(f): continue
        te = fold==k; trn = ~te
        pp = prep().fit(X[trn]); A, B = pp.transform(X[trn]).astype("float32"), pp.transform(X[te]).astype("float32")
        m = mk(); m.fit(A, y[trn], **({"sample_weight": bal(y[trn])} if w else {}))
        np.save(f, m.predict_proba(B).astype("float32"))
    oof = np.zeros((len(X),5), "float32")
    for k in range(10): oof[fold==k] = np.load(D + f"nsl_fold{k}_{name}.npy")
    np.save(D + f"nsl_oof_{name}.npy", oof)
    print(name, "OOF macro-F1:", round(f1_score(y, oof.argmax(1), average="macro"), 4))      # expect 0.9542 / 0.9537

pp = prep().fit(X); A, B = pp.transform(X).astype("float32"), pp.transform(Xt).astype("float32")
f = D+"nsl_test_p_xgb_b.npy"
if not os.path.exists(f):
    m = mk_x(); m.fit(A, y, sample_weight=bal(y)); np.save(f, m.predict_proba(B).astype("float32"))
for s in (0,1,2):
    f = D+f"nsl_test_p_rf_t_s{s}.npy"
    if not os.path.exists(f):
        m = mk_r(s); m.fit(A, y); np.save(f, m.predict_proba(B).astype("float32"))
px = np.load(D+"nsl_test_p_xgb_b.npy"); pr = np.mean([np.load(D+f"nsl_test_p_rf_t_s{s}.npy") for s in (0,1,2)], axis=0)
np.save(D+"nsl_test_y.npy", yt)
for n, p in [("XGB balanced", px), ("RF tuned (3-seed mean)", pr)]:       # expect 0.5416 / 0.4953
    print(n, "test macro-F1:", round(f1_score(yt, p.argmax(1), average="macro"), 4), "acc:", round(accuracy_score(yt, p.argmax(1)), 4))
