"""Revisi reviewer #3: bentuk distribusi fitur EEG nyata (TUEP Rohira-window, Emotiv) per transformasi, tingkat jendela dan rata-rata pasien.
Deskriptif; transformasi sama dengan round42_common.make_transform (rank-normal dipasang pada seluruh data karena tujuannya deskriptif)."""
import sys, json, numpy as np
from scipy import stats
AT = "/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg/analisis_tambahan"
sys.path.insert(0, AT); sys.path.insert(0, "/home/miftah_f/RTX-5090/tuep_fresh/code")
import round33_pembanding_v4 as R3, round42_common as C
z = np.load(f"{AT}/hasil50/emotiv_fitur.npz", allow_pickle=True)
COH = {"TUEP": (np.asarray(R3.XR, float), np.asarray(R3.PIDX)), "Emotiv": (np.asarray(z["XR"], float), np.asarray(z["sid"]))}
def pmeans(X, own):
    u, inv = np.unique(own, return_inverse=True); S = np.zeros((len(u), X.shape[1])); np.add.at(S, inv, X); return S / np.bincount(inv)[:, None]
out = {}
for coh, (X, own) in COH.items():
    assert (X > 0).all(), coh
    for t in ("raw", "symlog", "log", "rank"):
        Z = C.make_transform(t, X)(X)
        for lvl, M in (("window", Z), ("patient", pmeans(Z, own))):
            sk = stats.skew(M, axis=0); ku = stats.kurtosis(M, axis=0)          # kurtosis berlebih (Fisher)
            out[f"{coh}|{t}|{lvl}"] = dict(n_units=int(M.shape[0]), n_feat=int(M.shape[1]), skew_q=np.percentile(sk, [25, 50, 75]).tolist(),
                                          kurt_q=np.percentile(ku, [25, 50, 75]).tolist(), frac_abs_skew_gt1=float(np.mean(np.abs(sk) > 1)),
                                          kurt_max=float(ku.max()), absx_max=float(np.abs(M).max()), skew_med=float(np.median(sk)), kurt_med=float(np.median(ku)))
for k, v in out.items():
    print(f"{k:24s} n={v['n_units']:5d} p={v['n_feat']}  skew {v['skew_q'][1]:6.2f} [{v['skew_q'][0]:6.2f},{v['skew_q'][2]:6.2f}]  exkurt {v['kurt_q'][1]:7.2f} [{v['kurt_q'][0]:7.2f},{v['kurt_q'][2]:7.2f}]  |skew|>1 {100*v['frac_abs_skew_gt1']:5.1f}%  kmax {v['kurt_max']:.4g} |x|max {v['absx_max']:.3g}")
json.dump(out, open("/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg/revisi_pakdwi/reviewer_20261106/distribusi_fitur.json", "w"), indent=1)
