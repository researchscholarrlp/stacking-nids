# NSL-KDD: logistic-regression stacks, grouped bootstrap, McNemar (Holm), Normal-weight sweep (Colab cell).
# Uses only saved probabilities from 05_nsl_oof_and_test.py. Result files: nsl_stack_results.csv, nsl_sweep.csv
import numpy as np, pandas as pd
from google.colab import drive
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
drive.mount('/content/drive'); D = "/content/drive/MyDrive/phd_data/"
rng = np.random.default_rng(0)

fam = {}
for n in "back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb".split(): fam[n]="DoS"
for n in "ipsweep nmap portsweep satan mscan saint".split(): fam[n]="Probe"
for n in ("ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop").split(): fam[n]="R2L"
for n in "buffer_overflow loadmodule perl rootkit httptunnel ps sqlattack xterm".split(): fam[n]="U2R"
fam["normal"]="Normal"
classes = ["DoS","Normal","Probe","R2L","U2R"]; cid = {c:i for i,c in enumerate(classes)}
def load(f):
    d = pd.read_csv(D+f, header=None, sep=None, engine="python")
    return d.iloc[:, :41], d[41].astype(str).str.strip().str.lower().map(fam).map(cid).values.astype(int)
X, y = load("KDDTrain+.txt"); Xt, yt = load("KDDTest_Labelled.txt")
fold = np.load(D+"nsl_fold_s0.npy"); assert (yt == np.load(D+"nsl_test_y.npy")).all()
gtr = pd.factorize(pd.util.hash_pandas_object(X, index=False))[0]
gte = pd.factorize(pd.util.hash_pandas_object(Xt, index=False))[0]          # groups of identical rows
oof = {"X": np.load(D+"nsl_oof_xgb_b.npy"), "R": np.load(D+"nsl_oof_rf_t.npy")}
tst = {"X": np.load(D+"nsl_test_p_xgb_b.npy"), "R": np.mean([np.load(D+f"nsl_test_p_rf_t_s{s}.npy") for s in (0,1,2)], axis=0)}
meta = lambda: LogisticRegression(max_iter=3000, C=1.0)
def stack(keys):
    A = np.hstack([oof[k] for k in keys]); T = np.hstack([tst[k] for k in keys]); cvp = np.zeros((len(y), 5))
    for k in range(10):
        m = meta().fit(A[fold!=k], y[fold!=k]); cvp[fold==k] = m.predict_proba(A[fold==k])
    return cvp, meta().fit(A, y).predict_proba(T)
P = {"XGBoost": (oof["X"], tst["X"]), "RF": (oof["R"], tst["R"]), "LR on XGB only": stack(["X"]), "Stack XGB+RF": stack(["X","R"])}

rows = [[n, round(f1_score(y, c.argmax(1), average="macro"),4), round(accuracy_score(y, c.argmax(1)),4),
         round(f1_score(yt, t.argmax(1), average="macro"),4), round(accuracy_score(yt, t.argmax(1)),4)] for n,(c,t) in P.items()]
tab = pd.DataFrame(rows, columns=["model","CV macro-F1","CV acc","test macro-F1","test acc"]); print(tab.to_string(index=False))

def mf1(cm):
    tp = np.diag(cm); p = cm.sum(0); r = cm.sum(1)
    return np.mean(np.where(p+r>0, 2*tp/np.maximum(p+r,1e-12), 0))
def boot(yv, g, pa, pb, B=1000):
    G = g.max()+1; out = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[g]
        out[i] = mf1(np.bincount(yv*5+pa, weights=w, minlength=25).reshape(5,5)) - mf1(np.bincount(yv*5+pb, weights=w, minlength=25).reshape(5,5))
    return np.round(np.percentile(out, [2.5, 97.5]), 4)
for n in ["RF","LR on XGB only","Stack XGB+RF"]:
    print(n, "CV", boot(y,gtr,P[n][0].argmax(1),P["XGBoost"][0].argmax(1)), "test", boot(yt,gte,P[n][1].argmax(1),P["XGBoost"][1].argmax(1)))

ps = []
for n in ["RF","LR on XGB only","Stack XGB+RF"]:
    a = P[n][1].argmax(1)==yt; b = P["XGBoost"][1].argmax(1)==yt
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); ps.append((n, n10, n01, binomtest(n10, n10+n01, 0.5).pvalue if n10+n01 else 1.0))
order = np.argsort([p[3] for p in ps]); holm = {ps[i][0]: min(1.0, ps[i][3]*(3-r)) for r, i in enumerate(order)}
for n, a, b, p in ps: print(f"McNemar {n}: variant-only-right {a}, XGB-only-right {b}, Holm p {holm[n]:.2e}")

def sweep(yv, p, w):
    q = p.copy(); q[:,1] *= w; pr = q.argmax(1)
    return (round(f1_score(yv, pr, average="macro"),4), round(float(((pr!=1)&(yv==1)).sum()/(yv==1).sum()),4), round(float(((pr!=1)&(yv!=1)).sum()/(yv!=1).sum()),4))
srows = []
for n, (c, t) in P.items():
    for w in (0.5,1,2,4,8): srows.append([n, w, *sweep(y,c,w), *sweep(yt,t,w)])
pd.DataFrame(srows, columns=["model","w","cv_f1","cv_fpr","cv_det","test_f1","test_fpr","test_det"]).to_csv(D+"nsl_sweep.csv", index=False)
tab.to_csv(D+"nsl_stack_results.csv", index=False)
