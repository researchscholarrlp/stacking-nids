import numpy as np, pandas as pd
from google.colab import drive
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
drive.mount('/content/drive')
D = "/content/drive/MyDrive/phd_data/"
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
    nm = d[41].astype(str).str.strip().str.lower()
    return d.iloc[:, :41], nm.map(fam).map(cid).values.astype(int), nm.values
X, y, ntr = load("KDDTrain+.txt"); Xt, yt, nte = load("KDDTest_Labelled.txt")
fold = np.load(D+"nsl_fold_s0.npy")
gte = pd.factorize(pd.util.hash_pandas_object(Xt, index=False))[0]
unseen = (yt != 1) & ~np.isin(nte, np.unique(ntr))            # attack names never seen in training
print("unseen-type attack rows in test:", int(unseen.sum()), "of", len(yt), f"({unseen.mean():.3f})")   # old draft: 3,750 (16.6%)

oof = {"X": np.load(D+"nsl_oof_xgb_b.npy"), "R": np.load(D+"nsl_oof_rf_t.npy")}
tst = {"X": np.load(D+"nsl_test_p_xgb_b.npy"),
       "R": np.mean([np.load(D+f"nsl_test_p_rf_t_s{s}.npy") for s in (0,1,2)], axis=0)}
meta = lambda: LogisticRegression(max_iter=3000, C=1.0)
def stack(keys):
    A = np.hstack([oof[k] for k in keys]); T = np.hstack([tst[k] for k in keys]); cvp = np.zeros((len(y), 5))
    for k in range(10):
        m = meta().fit(A[fold!=k], y[fold!=k]); cvp[fold==k] = m.predict_proba(A[fold==k])
    return cvp, meta().fit(A, y).predict_proba(T)
P = {"XGBoost": (oof["X"], tst["X"]), "RF": (oof["R"], tst["R"]),
     "LR on XGB only": stack(["X"]), "Stack XGB+RF": stack(["X","R"])}

W = [0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.7,1.0]
pred = lambda p, w: (lambda q: q.argmax(1))(p * np.array([1,w,1,1,1]))
def det(yv, pr, m): return float((pr[m] != 1).mean())
def line(yv, pr, un):
    return (round(f1_score(yv, pr, average="macro"),4), round(float(((pr!=1)&(yv==1)).sum()/(yv==1).sum()),4),
            round(det(yv, pr, (yv!=1)&~un),4), round(det(yv, pr, un),4))

print("\nCV (out-of-fold) macro-F1 by Normal weight")
chosen, rows = {}, []
for n, (c, t) in P.items():
    cv_ = [f1_score(y, pred(c, w), average="macro") for w in W]
    chosen[n] = W[int(np.argmax(cv_))]
    print(f"{n:16s}", " ".join(f"{w}:{v:.4f}" for w, v in zip(W, cv_)), "-> chosen", chosen[n])

print("\nTEST scored once: macro-F1 / false-alarm rate / seen-attack detection / unseen-attack detection")
for n, (c, t) in P.items():
    r1, rw = line(yt, pred(t,1.0), unseen), line(yt, pred(t,chosen[n]), unseen)
    rows.append([n, 1.0, *r1]); rows.append([n, chosen[n], *rw])
    print(f"{n:16s} w=1     {r1}\n{'':16s} w={chosen[n]:<5} {rw}")

# paired grouped bootstrap on the test, macro-F1
def mf1(cm):
    tp = np.diag(cm); p = cm.sum(0); r = cm.sum(1)
    return np.mean(np.where(p+r>0, 2*tp/np.maximum(p+r,1e-12), 0))
def boot(pa, pb, B=1000):
    G = gte.max()+1; out = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[gte]
        out[i] = mf1(np.bincount(yt*5+pa, weights=w, minlength=25).reshape(5,5)) - mf1(np.bincount(yt*5+pb, weights=w, minlength=25).reshape(5,5))
    return np.round(np.percentile(out, [2.5, 97.5]), 4)
px = pred(P["XGBoost"][1], chosen["XGBoost"])
print("\nBootstrap, test macro-F1: XGBoost at its chosen weight minus ...")
print("  XGBoost raw:", round(f1_score(yt,px,average="macro")-f1_score(yt,pred(P['XGBoost'][1],1.0),average="macro"),4), boot(px, pred(P["XGBoost"][1],1.0)))
for n in ["RF","LR on XGB only","Stack XGB+RF"]:
    pn = pred(P[n][1], chosen[n])
    print(f"  {n} at its chosen weight:", round(f1_score(yt,px,average="macro")-f1_score(yt,pn,average="macro"),4), boot(px, pn))

print("\nTable 7 per class (DoS, Normal, Probe, R2L, U2R), XGBoost: F1 then recall")
for lab, w in [("raw", 1.0), (f"w={chosen['XGBoost']}", chosen["XGBoost"])]:
    pr = pred(P["XGBoost"][1], w)
    print(lab, "F1", np.round(f1_score(yt, pr, average=None, labels=range(5)),3), "recall", np.round(recall_score(yt, pr, average=None, labels=range(5)),3))
pd.DataFrame(rows, columns=["model","w","test_f1","fpr","seen_det","unseen_det"]).to_csv(D+"nsl_weight_results.csv", index=False)
