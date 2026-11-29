#!/usr/bin/env python3
"""Putaran 62 (CPU): referensi acak berimbang era (VE) di bawah nesting ketat, dibandingkan dengan C1, V0, VR putaran 61.
Lihat PRAREGISTRASI_putaran62.md (SHA-256 dicatat sebelum run). Kode C1/V0/VR dan nesting disalin dari round61_nesting_referensi.py.
Pemakaian: CUDA_VISIBLE_DEVICES="" python round62_referensi_era.py --check | --run [njobs]   (keluaran ke hasil62/; ringkasan: round62_ringkas.py)"""
import os, sys, json, time, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ["PYTHONWARNINGS"] = "ignore"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import round28_analisis as A
import evalkit as ek
from round29_sensitivitas import fit_norm
from round56_referensi_acak import ref_random
c17, J, Y, N, BP, ERA, AGE = A.c17, A.J, A.Y, A.N, A.BP, A.ERA, A.AGE
D = A.D_I2; CS = ek.CS; OUT = os.path.join(HERE, "hasil62"); os.makedirs(OUT, exist_ok=True)
VAR = ("C1", "V0", "VR", "VE")
ERAS = np.unique(ERA)   # urutan leksikografis tetap


def ref_era(pool, seed):
    """Subset acak `pool` (tanpa memandang label) dengan jumlah per era = jumlah kontrol per era di `pool`."""
    rng = np.random.default_rng(seed); ctrl = pool[Y[pool] == 0]; out = []
    for e in ERAS:
        need = int((ERA[ctrl] == e).sum())
        if need: out.append(rng.choice(pool[ERA[pool] == e], need, replace=False))
    return np.sort(np.concatenate(out))


def reference(v, fit, f, k=None):
    """Sama dengan putaran 61 untuk V0/VR; VE baru. k=None: referensi luar; k = indeks lipatan dalam: referensi dalam."""
    if v == "V0": return fit[Y[fit] == 0]
    if v == "VR":
        if k is None: return ref_random(fit, f)
        n = int((Y[fit] == 0).sum()); return np.sort(np.random.default_rng(61000 + 10 * f + k).choice(fit, n, replace=False))
    if v == "VE": return ref_era(fit, 62500 + f if k is None else 62000 + 10 * f + k)
    raise ValueError(v)


def adjust(X, v, R):
    if v == "C1": return X
    B, sd = fit_norm(X, D, R); return (X - D @ B) / sd


def nested(X, v, f, tr, te, audit=None):
    """Mode ketat putaran 61: referensi dan scaler dipasang ulang dari pasien latih-dalam; model akhir dengan referensi luar dan scaler luar."""
    score = np.zeros(len(CS))
    for k, (a, b) in enumerate(StratifiedKFold(5).split(tr, Y[tr])):
        ia, ib = tr[a], tr[b]
        R = None if v == "C1" else reference(v, ia, f, k)
        if audit is not None and R is not None:
            audit.append(dict(v=v, f=f, k=k, R=R, ia=ia, ib=ib, te=te))
        F = adjust(X, v, R); G = StandardScaler().fit(F[ia]).transform(F)
        est = LogisticRegression(class_weight="balanced", max_iter=5000, warm_start=True)
        for i, c in enumerate(CS):
            score[i] += roc_auc_score(Y[ib], est.set_params(C=c).fit(G[ia], Y[ia]).decision_function(G[ib]))
    c = CS[int(np.argmax(score))]
    R = None if v == "C1" else reference(v, tr, f)
    if audit is not None and R is not None:
        audit.append(dict(v=v, f=f, k=None, R=R, ia=tr, ib=np.array([], int), te=te))
    F = adjust(X, v, R); G = StandardScaler().fit(F[tr]).transform(F)
    return LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(G[tr], Y[tr]).predict_proba(G[te])[:, 1], float(c)


def fold_job(X, f, tr, te):
    return {v: nested(X, v, f, tr, te) for v in VAR}


def replicate(r, nj):
    Xs = A.shuffle_cols(BP, [np.arange(N)], np.random.default_rng(29100 + r))
    out = Parallel(n_jobs=nj)(delayed(fold_job)(Xs, f, tr, te) for f, (_, _, tr, te) in enumerate(J))
    M = {v: c17.to_matrix(J, [o[v][0] for o in out]) for v in VAR}
    row = dict(rep=r, **{v: c17.pooled_auc(M[v]) for v in VAR}, **{v + "_fold": float(np.mean(c17.fold_aucs(J, M[v]))) for v in VAR})
    return row, {v: np.array([o[v][1] for o in out]) for v in VAR}


def diagnostics():
    """Deskriptif per lipatan luar; kolom 2 desain I2 = MALE (round4.DESIGN)."""
    rows = []
    for f, (_, _, tr, te) in enumerate(J):
        for v in ("V0", "VR", "VE"):
            R = reference(v, tr, f); DR = D[R]; H = DR @ np.linalg.pinv(DR.T @ DR) @ DR.T
            eras = pd.Series(ERA[R]).value_counts().reindex(ERAS).fillna(0)
            rows.append(dict(fold=f, ref=v, n=len(R), min_era=int(eras.min()), max_leverage=float(np.diag(H).max()),
                             frac_epi=float(Y[R].mean()), mean_age=float(np.nanmean(AGE[R])), frac_male=float(D[R, 2].mean())))
    return pd.DataFrame(rows)


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_ve(a):
    R, ia, ib, te = a["R"], a["ia"], a["ib"], a["te"]
    ctrl = ia[Y[ia] == 0]
    assert len(R) == len(ctrl), "ukuran VE != jumlah kontrol"
    assert all((ERA[R] == e).sum() == (ERA[ctrl] == e).sum() for e in ERAS), "hitungan per era VE != kontrol"
    assert set(R) <= set(ia) and not set(R) & set(ib) and not set(R) & set(te), "VE keluar dari himpunan pemasangan"
    assert len(R) < 10 or 0 < Y[R].mean() < 1, "VE tidak memuat kedua kelas"


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "--check"; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 24; t0 = time.time()
    ref61 = pd.read_csv(os.path.join(HERE, "hasil61", "replikasi_ketat.csv")).set_index("rep")
    if m == "--check":
        row, _ = replicate(0, nj)
        for v in ("C1", "V0", "VR"):
            d = abs(row[v] - ref61.loc[0, v]); print(f"ketat {v}: selisih AUC gabungan replikasi 0 terhadap putaran 61 = {d:.2e}"); assert d < 0.005, (v, d)
        audit = []; Xs = A.shuffle_cols(BP, [np.arange(N)], np.random.default_rng(29100))
        for f in (0, 13, 49):
            _, _, tr, te = J[f]; nested(Xs, "VE", f, tr, te, audit)
        for a in audit: check_ve(a)
        dg = diagnostics(); assert (dg[dg.ref == "VE"].min_era.values == dg[dg.ref == "V0"].min_era.values).all()
        print(f"{len(audit)} referensi VE diperiksa (luar dan dalam): ukuran dan hitungan per era = kontrol, di dalam himpunan pemasangan, kedua kelas; "
              f"era terkecil VE = V0 di 50 lipatan luar; {time.time() - t0:.0f} s (AUC VE tidak dicetak)"); sys.exit()
    json.dump(dict(prereg_sha256=sha(os.path.join(HERE, "PRAREGISTRASI_putaran62.md")), code_sha256=sha(__file__), njobs=nj), open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    diagnostics().to_csv(os.path.join(OUT, "diagnostik_desain.csv"), index=False)
    rows, Cs = [], {v: [] for v in VAR}
    for r in range(100):
        row, c = replicate(r, nj); rows.append(row)
        for v in VAR: Cs[v].append(c[v])
        if r % 10 == 9:
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "replikasi_ketat.csv"), index=False); print(f"  ketat {r + 1}/100 ({(time.time() - t0) / 60:.1f} menit)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "replikasi_ketat.csv"), index=False)
    np.savez(os.path.join(OUT, "C_terpilih_ketat.npz"), **{v: np.array(Cs[v]) for v in VAR})
    open(os.path.join(OUT, "SELESAI"), "w").write(time.ctime())
    print(f"selesai {(time.time() - t0) / 60:.1f} menit")
