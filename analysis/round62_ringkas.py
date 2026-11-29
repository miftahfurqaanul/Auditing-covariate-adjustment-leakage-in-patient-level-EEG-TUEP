#!/usr/bin/env python3
"""Putaran 62: ringkasan sesuai PRAREGISTRASI_putaran62.md (di-hash sebelum hasil dilihat). Tidak melatih model."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from scipy import stats
from round49_kalibrasi import decide, THR
O = os.path.join(HERE, "hasil62")
S = pd.read_csv(os.path.join(O, "replikasi_ketat.csv")).set_index("rep").sort_index()
P61 = pd.read_csv(os.path.join(HERE, "hasil61", "replikasi_ketat.csv")).set_index("rep").sort_index()
assert len(S) == 100 and (S.index == P61.index).all()
LAB = {0: "no evidence", 1: "uncertain", 2: "leakage"}
dec = lambda x, rule: LAB[int(decide(np.array([np.mean(x)]), np.array([np.std(x, ddof=1) / np.sqrt(len(x))]), THR[rule]["asli"])[0])]


def ci(d):
    d = 100 * np.asarray(d); t, p = stats.ttest_1samp(d, 0); lo, hi = stats.t.interval(0.95, len(d) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
    return d.mean(), d.std(ddof=1), lo, hi, t, p


rows = []
print("Reproduksi putaran 61 (mode ketat), selisih AUC gabungan maksimum atas 100 replikasi:")
for v in ("C1", "V0", "VR"):
    d = float(np.abs(S[v] - P61[v]).max()); print(f"  {v}: {d:.2e}"); rows.append(dict(kind="reproduksi", name=v, max_abs_diff=d))
print("\nAUC (persen), gabungan dan per lipatan; keputusan R1")
for v in ("C1", "V0", "VR", "VE"):
    print(f"  {v}: gabungan {100 * S[v].mean():.2f}; per lipatan {100 * S[v + '_fold'].mean():.2f}; R1 {dec(S[v], 'R1')}")
    rows.append(dict(kind="AUC", name=v, pooled=100 * S[v].mean(), fold=100 * S[v + "_fold"].mean(), dec_R1=dec(S[v], "R1")))
print("\nKONTRAS UTAMA (dibekukan): V0 - VE")
m, s, lo, hi, t, p = ci(S["V0"] - S["VE"])
print(f"  V0 - VE: {m:+.2f} pp (SD {s:.2f}; 95% CI {lo:+.2f} to {hi:+.2f}); t = {t:.2f}, p = {p:.3g}")
rows.append(dict(kind="primary", name="V0-VE", mean=m, sd=s, lo=lo, hi=hi, t=t, p=p))
print("\nDeskriptif (95% CI berpasangan atas replikasi; R2 bila terhadap C1)")
for a, b in (("VE", "C1"), ("VE", "VR"), ("V0", "C1"), ("V0", "VR"), ("VR", "C1")):
    m, s, lo, hi, t, p = ci(S[a] - S[b]); d2 = dec(S[a] - S[b], "R2") if b == "C1" else "-"
    print(f"  {a} - {b}: {m:+.2f} pp (SD {s:.2f}; {lo:+.2f} to {hi:+.2f}); p = {p:.3g}; R2 {d2}")
    rows.append(dict(kind="contrast", name=f"{a}-{b}", mean=m, sd=s, lo=lo, hi=hi, t=t, p=p, dec_R2=d2))
G = pd.read_csv(os.path.join(O, "diagnostik_desain.csv"))
print("\nDiagnostik desain (rerata [min, maks] atas 50 lipatan luar):")
for v in ("V0", "VR", "VE"):
    g = G[G.ref == v]
    print(f"  {v}: n {g.n.mean():.0f}; era terkecil {g.min_era.mean():.1f} [{g.min_era.min()}, {g.min_era.max()}]; leverage maks {g.max_leverage.mean():.3f} [{g.max_leverage.min():.3f}, {g.max_leverage.max():.3f}]; "
          f"fraksi epilepsi {g.frac_epi.mean():.3f}; usia {g.mean_age.mean():.1f}; laki-laki {g.frac_male.mean():.3f}")
    rows.append(dict(kind="diagnostik", name=v, n=g.n.mean(), min_era=g.min_era.mean(), min_era_lo=g.min_era.min(), min_era_hi=g.min_era.max(),
                     max_leverage=g.max_leverage.mean(), max_leverage_lo=g.max_leverage.min(), max_leverage_hi=g.max_leverage.max(),
                     frac_epi=g.frac_epi.mean(), mean_age=g.mean_age.mean(), frac_male=g.frac_male.mean()))
C = np.load(os.path.join(O, "C_terpilih_ketat.npz"))
print("\nC terpilih, median [min, maks] atas replikasi x lipatan:")
for v in ("C1", "V0", "VR", "VE"): print(f"  {v}: {np.median(C[v]):.3g} [{C[v].min():.3g}, {C[v].max():.3g}]")
pd.DataFrame(rows).to_csv(os.path.join(O, "ringkas.csv"), index=False)
