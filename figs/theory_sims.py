# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Monte-Carlo and closed-form checks of the theoretical claims in paper.tex.

These are *calculations on synthetic data*, not experiments on VAD benchmarks.
Each section mirrors one proposition in the paper:

  S1  Score fusion: AUC gain of fusing two scores as a function of their correlation.
  S2  Spatial pooling: mean vs. max vs. top-k vs. location-whitened scoring of local anomalies.
  S3  Label leakage: inflation of frame-AUC from VADMamba's per-video, label-chosen stream selection.
  S4  Skip-frame stride: closed-form optimal temporal stride for separating fast from normal motion.
  S5  Chroma conditioning: colourising the *observed* grey frame decorrelates the chroma score
      from the luminance-prediction score, which raises fused AUC.

Run:  uv run --no-project figs/theory_sims.py
Writes figs/theory_*.{pdf,svg} and figs/theory_results.json
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import orx_figstyle as fs  # noqa: E402

RNG = np.random.default_rng(20261125)
RESULTS: dict = {}


# ----------------------------------------------------------------------------- helpers
def auc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie)  (Mann-Whitney), pos = anomalous, higher = more anomalous."""
    s = np.concatenate([neg_scores, pos_scores])
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_labels(scores: np.ndarray, labels: np.ndarray) -> float:
    return auc(scores[labels == 0], scores[labels == 1])


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def phi_inv(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


# ----------------------------------------------------------------------------- S1 fusion
def s1_fusion():
    """Equal-variance Gaussian scores: AUC = Phi(d/sqrt2). Sum of two scores with separation d
    and correlation rho has separation d*sqrt(2/(1+rho))."""
    rhos = np.linspace(0, 1, 41)
    curves = {}
    mc = {}
    for base_auc in (0.80, 0.90):
        d = math.sqrt(2) * phi_inv(base_auc)
        curves[base_auc] = [phi(d * math.sqrt(2 / (1 + r)) / math.sqrt(2)) for r in rhos]
        pts = []
        for r in (0.0, 0.25, 0.5, 0.75, 1.0):
            n = 20000
            cov = np.array([[1, r], [r, 1]])
            neg = RNG.multivariate_normal([0, 0], cov, n).sum(1)
            pos = RNG.multivariate_normal([d, d], cov, n).sum(1)
            pts.append((r, auc(neg, pos)))
        mc[base_auc] = pts
    RESULTS["S1_fusion"] = {
        "formula": "AUC_fused = Phi( d*sqrt(2/(1+rho)) / sqrt(2) ),  d = sqrt(2)*Phi^-1(AUC_single)",
        "analytic": {str(k): {"rho0": v[0], "rho0.5": v[20], "rho1": v[-1]} for k, v in curves.items()},
        "monte_carlo": {str(k): v for k, v in mc.items()},
    }
    return rhos, curves, mc


# ----------------------------------------------------------------------------- S2 pooling
def s2_pooling():
    P = 64  # 8x8 grid of 32-px patches on a 256x256 frame
    delta = 1.5
    n = 3000
    ms = np.array([1, 2, 4, 8, 16, 32, 64])
    out = {"mean": [], "max": [], "top4": []}
    for m in ms:
        neg = RNG.standard_normal((n, P))
        pos = RNG.standard_normal((n, P))
        pos[:, :m] += delta
        for name, f in (
            ("mean", lambda e: e.mean(1)),
            ("max", lambda e: e.max(1)),
            ("top4", lambda e: np.sort(e, 1)[:, -4:].mean(1)),
        ):
            out[name].append(auc(f(neg), f(pos)))
    analytic_mean = [phi(delta * m / math.sqrt(P) / math.sqrt(2)) for m in ms]

    # heteroscedastic background: 25% of locations are 3x noisier (foliage, flicker, specular)
    sig = np.ones(P)
    sig[RNG.choice(P, P // 4, replace=False)] = 3.0
    m = 2
    neg = RNG.standard_normal((n, P)) * sig
    pos = RNG.standard_normal((n, P)) * sig
    loc = RNG.integers(0, P, size=n)
    for j in range(m):
        pos[np.arange(n), (loc + j) % P] += delta * 2
    raw_max = auc(neg.max(1), pos.max(1))
    sig_hat = (RNG.standard_normal((5000, P)) * sig).std(0)  # estimated from *training normal* errors
    white_max = auc((neg / sig_hat).max(1), (pos / sig_hat).max(1))
    raw_mean = auc(neg.mean(1), pos.mean(1))
    RESULTS["S2_pooling"] = {
        "P": P, "delta": delta, "area_fraction": (ms / P).tolist(),
        "auc_mean": out["mean"], "auc_max": out["max"], "auc_top4": out["top4"],
        "auc_mean_analytic": analytic_mean,
        "heteroscedastic": {"m": m, "raw_mean": raw_mean, "raw_max": raw_max, "whitened_max": white_max},
    }
    return ms / P, out, analytic_mean, (raw_mean, raw_max, white_max)


# ----------------------------------------------------------------------------- S3 leakage
def s3_leak(trials: int = 200):
    """Two complementary streams; each video's anomaly is visible to stream p with strength dp and to
    stream r with strength dr (independent). Scores are PSNR-like (high = normal), min-max normalised
    per video and Gaussian-smoothed, exactly as evaluate/metrics.py does."""
    res = {"pred": [], "recon": [], "oracle_per_video": [], "mean_fusion": [], "max_fusion": []}
    for _ in range(trials):
        sc_p, sc_r, labs = [], [], []
        orac, fuse_mean, fuse_max = [], [], []
        for v in range(21):
            L = int(RNG.integers(300, 1200))
            lab = np.zeros(L, int)
            if v >= 2:  # 19 of 21 videos contain an anomaly interval
                a = int(RNG.uniform(0.1, 0.6) * L)
                ln = int(RNG.uniform(0.08, 0.35) * L)
                lab[a:a + ln] = 1
            dp, dr = abs(RNG.normal(1.0, 0.7)), abs(RNG.normal(1.0, 0.7))
            z = RNG.standard_normal((2, L))
            z[1] = 0.3 * z[0] + math.sqrt(1 - 0.09) * z[1]
            p = smooth(z[0], 3) * 1.6 - dp * lab
            r = smooth(z[1], 3) * 1.6 - dr * lab
            norm = lambda x: smooth((x - x.min()) / (x.max() - x.min()), 10)  # noqa: E731
            p, r = norm(p), norm(r)
            sc_p.append(p); sc_r.append(r); labs.append(lab)
            if lab.sum() == 0:
                orac.append(p)
            else:
                ap = auc(-p[lab == 0], -p[lab == 1]); ar = auc(-r[lab == 0], -r[lab == 1])
                orac.append(p if ap >= ar else r)
            fuse_mean.append((p + r) / 2)
            fuse_max.append(np.minimum(p, r))
        y = np.concatenate(labs)
        for key, arr in (("pred", sc_p), ("recon", sc_r), ("oracle_per_video", orac),
                         ("mean_fusion", fuse_mean), ("max_fusion", fuse_max)):
            res[key].append(auc_labels(-np.concatenate(arr), y))
    summ = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in res.items()}
    summ["inflation_oracle_minus_best_single_pp"] = 100 * float(
        np.mean(np.array(res["oracle_per_video"]) - np.maximum(res["pred"], res["recon"])))
    summ["inflation_oracle_minus_mean_fusion_pp"] = 100 * float(
        np.mean(np.array(res["oracle_per_video"]) - np.array(res["mean_fusion"])))
    RESULTS["S3_label_leak"] = summ
    return res


# ----------------------------------------------------------------------------- S4 skip stride
def s4_stride():
    """Texture with Gaussian autocorrelation rho(D)=exp(-D^2/2l^2). Energy of the frame difference at
    displacement D is 2*sig_t^2*(1-rho(D)) + 2*sig_n^2. Separation between anomalous speed va and
    normal speed vn at stride s is  2 sig_t^2 [rho(vn s) - rho(va s)], maximised at
    s* = l*sqrt( 2 ln(va^2/vn^2) / (va^2 - vn^2) )."""
    vn, va = 1.0, 3.0
    s = np.linspace(0.25, 8, 200)
    out = {}
    for ell in (2.0, 4.0, 6.0):
        rho = lambda D: np.exp(-(D ** 2) / (2 * ell ** 2))  # noqa: E731
        out[ell] = rho(vn * s) - rho(va * s)
    sstar = {ell: ell * math.sqrt(2 * math.log(va ** 2 / vn ** 2) / (va ** 2 - vn ** 2)) for ell in out}

    # Monte-Carlo check on a 1-D smooth random texture with l = 4 px
    ell = 4.0
    N = 4096
    xs = np.arange(N)
    k = np.exp(-0.5 * (np.arange(-30, 31) / (ell / math.sqrt(2))) ** 2)
    mc = []
    for st in (1, 2, 3, 4, 6, 8):
        dn, da = [], []
        for _ in range(60):
            tex = np.convolve(RNG.standard_normal(N + 200), k, mode="same")
            tex /= tex.std()
            f = lambda D: np.interp(xs + 100 + D, np.arange(N + 200), tex)  # noqa: E731
            base = f(0)
            dn.append(np.mean((f(vn * st) - base) ** 2))
            da.append(np.mean((f(va * st) - base) ** 2))
        mc.append((st, float(np.mean(da) - np.mean(dn))))
    RESULTS["S4_skip_stride"] = {
        "vn_px_per_frame": vn, "va_px_per_frame": va,
        "s_star_closed_form": {str(k): v for k, v in sstar.items()},
        "monte_carlo_l4_energy_gap": mc,
    }
    return s, out, sstar, mc


# ----------------------------------------------------------------------------- S5 chroma
def s5_chroma(n: int = 4000, app_mean: float = 0.45):
    W, w = 256, 24
    L_contrast, mu_o, tau = 0.5, 0.15, 0.08
    xs = np.arange(W)
    cb = 0.1 * np.sin(xs / 40.0)  # scene-specific background chroma (learnable from normal data)

    def frame(kind):
        x0 = RNG.uniform(40, W - 40 - w)
        if kind == "appearance":  # unusual colour, normal motion
            co, eps_sd = RNG.normal(app_mean, 0.05), 2.0
        elif kind == "motion":  # normal colour, unpredictable motion
            co, eps_sd = RNG.normal(mu_o, tau), 8.0
        else:
            co, eps_sd = RNG.normal(mu_o, tau), 2.0
        xhat = x0 + RNG.normal(0, eps_sd)  # where the temporal predictor places the object
        inside = lambda c: ((xs >= c) & (xs < c + w)).astype(float)  # noqa: E731
        Y = L_contrast * inside(x0) + RNG.normal(0, 0.02, W)
        Yhat = L_contrast * inside(xhat)
        C = cb + co * inside(x0) + RNG.normal(0, 0.02, W)
        # MSE-optimal colouriser paints the conditional-mean chroma mu_o on the object region.
        C_future = cb + mu_o * inside(xhat)  # VADMamba++: region taken from the *predicted* frame
        C_obs = cb + mu_o * inside(x0)  # ours: region taken from the *observed* grey frame
        err_lum = np.mean((Y - Yhat) ** 2)
        err_c_future = np.mean((C - C_future) ** 2)
        err_c_obs = np.mean((C - C_obs) ** 2)
        return err_lum, err_c_future, err_c_obs

    def batch(kind, m):
        return np.array([frame(kind) for _ in range(m)])

    nor_tr = batch("normal", n)  # "training-normal" statistics for z-scoring (no labels used)
    nor = batch("normal", n)
    app = batch("appearance", n // 2)
    mot = batch("motion", n // 2)
    mu, sd = np.log(nor_tr).mean(0), np.log(nor_tr).std(0)
    z = lambda a: (np.log(a) - mu) / sd  # noqa: E731
    out = {}
    anomalies = np.vstack([app, mot])
    for name, ci in (("future_colourisation", 1), ("observed_colourisation", 2)):
        fused_neg = z(nor)[:, 0] + z(nor)[:, ci]
        fused_pos = z(anomalies)[:, 0] + z(anomalies)[:, ci]
        out[name] = {
            "corr_with_lum_on_normal": float(np.corrcoef(np.log(nor[:, 0]), np.log(nor[:, ci]))[0, 1]),
            "auc_chroma_only_appearance": auc(nor[:, ci], app[:, ci]),
            "auc_chroma_only_motion": auc(nor[:, ci], mot[:, ci]),
            "auc_fused_all": auc(fused_neg, fused_pos),
        }
    out["luminance_only_all"] = auc(nor[:, 0], anomalies[:, 0])
    # RGB-MSE-like score: one un-normalised sum, so the numerically small chroma error is swamped
    out["raw_sum_lum_plus_future_chroma"] = auc(nor[:, 0] + nor[:, 1], anomalies[:, 0] + anomalies[:, 1])
    out["chroma_future_only_all"] = auc(nor[:, 1], anomalies[:, 1])
    # Fusion admissibility (Prop. 2): z-sum of scores 1,2 beats the stronger one alone iff
    # d_weak/d_strong > sqrt(2(1+rho)) - 1, with d = sqrt2 * Phi^-1(AUC).
    dY = math.sqrt(2) * phi_inv(out["luminance_only_all"])
    dC = math.sqrt(2) * phi_inv(out["chroma_future_only_all"])
    rho = out["future_colourisation"]["corr_with_lum_on_normal"]
    out["admissibility"] = {
        "d_Y": dY, "d_C": dC, "ratio_weak_over_strong": min(dY, dC) / max(dY, dC),
        "threshold_sqrt(2(1+rho))-1": math.sqrt(2 * (1 + rho)) - 1,
        "predicted_fused_auc_gaussian": phi((dY + dC) / math.sqrt(2 * (1 + rho)) / math.sqrt(2)),
    }
    # three-score fusion; weights w = Sigma^-1 1 estimated on training-normal data only
    Zn_tr = z(nor_tr)
    Sigma = np.cov(Zn_tr.T)
    wts = np.linalg.solve(Sigma, np.ones(3))
    out["three_score_equal"] = auc(z(nor).sum(1), z(anomalies).sum(1))
    out["three_score_sigma_inv"] = auc(z(nor) @ wts, z(anomalies) @ wts)
    out["sigma_inv_weights"] = (wts / wts.sum()).tolist()
    out["normal_corr_matrix"] = np.corrcoef(np.log(nor).T).tolist()
    return out


# ----------------------------------------------------------------------------- figures
def main():
    fs.use_style()
    c = fs.PALETTE

    rhos, curves, mc = s1_fusion()
    xa, pool, analytic_mean, het = s2_pooling()
    leak = s3_leak()
    s, sep, sstar, mc4 = s4_stride()
    RESULTS["S5_chroma_conditioning"] = {
        "salient_colour_anomaly(mean 0.45)": s5_chroma(app_mean=0.45),
        "subtle_colour_anomaly(mean 0.28)": s5_chroma(app_mean=0.28),
    }

    # Figure A: fusion + pooling (2 panels)
    fig, (a1, a2) = fs.figure_grid(1, 2, width=fs.TEXT, ratio=0.42)
    for (base, ys), col in zip(curves.items(), (c["blue"], c["orange"])):
        a1.plot(rhos, ys, color=col, label=f"single-score AUC {base:.2f}")
        r, v = zip(*mc[base])
        a1.plot(r, v, "o", color=col, ms=3.5, mfc="white")
    a1.set_xlabel(r"correlation $\rho$ of the two scores on normal data")
    a1.set_ylabel("AUC of the summed score")
    a1.legend(loc="upper right", fontsize=6.5)
    for key, col, lab in (("mean", c["blue"], "frame mean"), ("top4", c["green"], "top-4 patch mean"),
                          ("max", c["orange"], "max patch")):
        a2.plot(xa, pool[key], "o-", color=col, ms=3, label=lab)
    a2.plot(xa, analytic_mean, "--", color=fs.BASELINE, lw=1, label="mean (closed form)")
    a2.set_xscale("log")
    a2.set_xlabel("anomaly area / frame area")
    a2.set_ylabel("frame-level AUC")
    a2.legend(loc="lower right", fontsize=6.5)
    fs.panel_labels([a1, a2])
    fs.save(fig, os.path.join(HERE, "theory_fusion_pooling"))

    # Figure B: leak + stride (2 panels)
    fig, (b1, b2) = fs.figure_grid(1, 2, width=fs.TEXT, ratio=0.42)
    keys = ["pred", "recon", "mean_fusion", "max_fusion", "oracle_per_video"]
    labels = ["stream A", "stream B", "mean\nfusion", "min-PSNR\nfusion", "per-video\nlabel choice"]
    means = [np.mean(leak[k]) for k in keys]
    sds = [np.std(leak[k]) for k in keys]
    cols = [c["blue"], c["cyan"], c["green"], c["purple"], c["red"]]
    b1.bar(range(5), means, yerr=sds, color=cols, capsize=2, width=0.65)
    b1.set_xticks(range(5), labels, fontsize=6)
    b1.set_ylim(0.5, 1.0)
    b1.set_ylabel("frame-level AUC")
    for ell, col in zip(sep, (c["blue"], c["orange"], c["green"])):
        b2.plot(s, sep[ell], color=col, label=fr"$\ell={ell:.0f}$ px, $s^*={sstar[ell]:.1f}$")
        b2.axvline(sstar[ell], color=col, lw=0.6, ls=":")
    st, gap = zip(*mc4)
    b2.plot(st, np.array(gap) / 2, "o", color=c["orange"], ms=3.5, mfc="white", label=r"Monte Carlo, $\ell=4$")
    b2.set_xlabel("temporal stride $s$ (frames)")
    b2.set_ylabel(r"separation $\rho(v_n s)-\rho(v_a s)$")
    b2.legend(loc="upper right", fontsize=6)
    fs.panel_labels([b1, b2])
    fs.save(fig, os.path.join(HERE, "theory_leak_stride"))

    # Figure C: chroma scoring choices (subtle colour anomalies + motion anomalies)
    r5 = RESULTS["S5_chroma_conditioning"]["subtle_colour_anomaly(mean 0.28)"]
    vals = [r5["luminance_only_all"], r5["chroma_future_only_all"], r5["raw_sum_lum_plus_future_chroma"],
            r5["future_colourisation"]["auc_fused_all"], r5["observed_colourisation"]["auc_fused_all"],
            r5["three_score_equal"], r5["three_score_sigma_inv"]]
    names = ["Y only", "C (future)\nonly", "Y+C raw\n(RGB-MSE)", "z(Y)+z(C)\nfuture",
             "z(Y)+z(C)\nobserved", "3 scores\nequal z", r"3 scores" "\n" r"$\Sigma^{-1}\mathbf{1}$"]
    fig, ax = fs.figure(width=fs.TEXT, ratio=0.36)
    cols = [fs.BASELINE, fs.BASELINE, c["cyan"], c["blue"], c["orange"], c["green"], c["red"]]
    ax.bar(range(len(vals)), vals, color=cols, width=0.65)
    ax.set_xticks(range(len(vals)), names, fontsize=6)
    ax.set_ylim(0.5, 0.85)
    ax.set_ylabel("frame-level AUC")
    fs.save(fig, os.path.join(HERE, "theory_chroma"))

    with open(os.path.join(HERE, "theory_results.json"), "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(json.dumps(RESULTS, indent=2))


if __name__ == "__main__":
    main()
