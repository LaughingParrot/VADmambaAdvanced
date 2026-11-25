"""Calibrated, local, label-free anomaly scoring of the TCG-Mamba extension.

Per window the predicted and true next frames give error maps; they are turned into a handful
of *components* and fused, with every choice made on normal-validation data and the
selection-family pseudo-anomalies (never on test labels).

Components (each optional, see the ``tcg.scoring`` config):

* ``frame``    -- whole-frame MSE (the VADMamba / VADMamba++ explicit score; reference).
* ``topk_y``   -- luminance error on a ``grid x grid`` patch grid, *whitened per location*
  ``z_p = (log e_p - mu_p) / sigma_p`` with statistics of normal frames (E5), then the mean of the
  ``k`` largest ``z_p`` (E4).
* ``topk_c``   -- the same for the chroma error (Cb, Cr) of an RGB target (A5). Dropped
  automatically when the targets carry no chroma (grey datasets such as UCSD Ped2).
* ``region_y`` / ``region_c`` -- moving regions (connected components of motion energy above a
  per-scene quantile of normal motion, boxes grown by ``region_margin``): the largest mean
  whitened error inside a region (E6). Frames without a region fall back to the fine-grid top-k.
* ``latent``   -- mean of the ``k`` largest token-to-code distances of the VQ bottleneck (E2).
* ``joint``    -- reconstruction error of a small appearance+motion autoencoder over regions (E7);
  see :class:`JointScorer` (needs codec motion vectors).

Fusion: every component is z-scored with its per-scene mean and standard deviation on normal
frames and the admitted components are **summed with equal weights** (E8). Components are
admitted greedily by the fusion-admissibility rule of the paper (Prop. 2): a component with
separation ``d_c`` joins a fused score with separation ``d_f`` only if
``d_c / d_f > sqrt(2 (1 + rho)) - 1`` (``rho`` = their correlation on normal frames), with
``d = sqrt(2) * Phi^{-1}(AUC)`` measured on the pseudo-anomalies.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

EPS = 1e-8
GREY_BGR = (0.114, 0.587, 0.299)
COMPONENTS = ("frame", "topk_y", "topk_c", "region_y", "region_c", "latent", "joint")


# --------------------------------------------------------------------------- maps
def luma_chroma(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(B, 3|1, H, W)`` in [-1, 1] (BGR) -> luma ``(B, 1, H, W)`` and chroma ``(B, 2, H, W)`` in [0, 1] units."""
    x = (x.float() + 1) / 2
    if x.shape[1] == 1:
        return x, None
    b, g, r = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = GREY_BGR[0] * b + GREY_BGR[1] * g + GREY_BGR[2] * r
    return y, torch.cat([0.564 * (b - y), 0.713 * (r - y)], dim=1)


def window_maps(pred: torch.Tensor, target: torch.Tensor, last_frame: torch.Tensor,
                latent_distance: torch.Tensor, grid: int, fine_grid: int,
                motion_target: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Per-window error and motion maps (all ``float32``, batch first)."""
    yp, cp = luma_chroma(pred)
    yt, ct = luma_chroma(target)
    yl, _ = luma_chroma(last_frame)
    e_y = (yp - yt) ** 2
    maps = {
        "mse": ((pred.float() - target.float()) ** 2).flatten(1).mean(1) / 4,  # in [0, 1] units, as PSNR uses
        "ey_c": F.adaptive_avg_pool2d(e_y, grid)[:, 0],
        "ey_f": F.adaptive_avg_pool2d(e_y, fine_grid)[:, 0],
        "latent": latent_distance.flatten(1).float(),
    }
    if cp is not None:
        e_c = ((cp - ct) ** 2).sum(1, keepdim=True)
        maps["ec_c"] = F.adaptive_avg_pool2d(e_c, grid)[:, 0]
        maps["ec_f"] = F.adaptive_avg_pool2d(e_c, fine_grid)[:, 0]
        maps["chroma_var"] = ct.flatten(1).var(1)
    if motion_target is not None:
        mag = motion_target.float().norm(dim=1, keepdim=True)
        maps["motion"] = F.adaptive_avg_pool2d(mag, fine_grid)[:, 0]
    else:  # temporal-difference energy of the observed frames (no learned model)
        maps["motion"] = F.adaptive_avg_pool2d((yt - yl).abs(), fine_grid)[:, 0]
    return maps


def to_numpy(maps: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {k: v.detach().float().cpu().numpy() for k, v in maps.items()}


def concat_maps(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


# ----------------------------------------------------------------------- helpers
def topk_mean(values: np.ndarray, k: int) -> np.ndarray:
    """Mean of the ``k`` largest entries of every row of ``(N, M)``."""
    k = max(1, min(k, values.shape[1]))
    return np.partition(values, values.shape[1] - k, axis=1)[:, -k:].mean(1)


def separation(auc: float) -> float:
    """``d = sqrt(2) Phi^{-1}(AUC)`` of the equal-variance Gaussian model, clipped away from 0 and 1."""
    return math.sqrt(2) * float(norm.ppf(min(max(auc, 1e-4), 1 - 1e-4)))


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC with anomalies as the positive class (NaN with a single class)."""
    labels = np.asarray(labels).reshape(-1)
    if np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64).reshape(-1)))


def regions_from_motion(motion: np.ndarray, threshold: float, margin: float, min_cells: int) -> list[tuple]:
    """Boxes ``(y0, y1, x0, x1)`` of connected motion components of a ``(G, G)`` map, grown by ``margin``."""
    labelled, n = ndimage.label(motion > threshold)
    boxes = []
    g = motion.shape[0]
    for k, sl in enumerate(ndimage.find_objects(labelled), start=1):
        if sl is None or (labelled[sl] == k).sum() < min_cells:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        gy, gx = (y1 - y0) * margin / 2, (x1 - x0) * margin / 2
        boxes.append((max(0, int(math.floor(y0 - gy))), min(g, int(math.ceil(y1 + gy))),
                      max(0, int(math.floor(x0 - gx))), min(g, int(math.ceil(x1 + gx)))))
    return boxes


# -------------------------------------------------------------------- joint score
class JointAE(nn.Module):
    """``in -> 128 -> 32 -> 128 -> in`` MLP autoencoder (about 27k parameters for ``in = 72``)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(),
                                 nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, dim))

    def forward(self, x):
        return self.net(x)


def region_features(feat1: torch.Tensor, motion_vec: torch.Tensor, boxes: list[tuple], fine_grid: int,
                    bins: int = 8, mv_scale: float = 32.0) -> np.ndarray:
    """Per region: mean stage-1 feature (C) + magnitude-weighted 8-bin motion orientation histogram (E7).

    ``feat1: (h, w, C)`` of one frame; ``motion_vec: (2, h_m, w_m)`` codec vectors of the target frame.
    """
    h, w, _ = feat1.shape
    mvh, mvw = motion_vec.shape[1:]
    rows = []
    for y0, y1, x0, x1 in boxes:
        fy0, fy1 = y0 * h // fine_grid, max(y0 * h // fine_grid + 1, y1 * h // fine_grid)
        fx0, fx1 = x0 * w // fine_grid, max(x0 * w // fine_grid + 1, x1 * w // fine_grid)
        app = feat1[fy0:fy1, fx0:fx1].reshape(-1, feat1.shape[-1]).mean(0)
        my0, my1 = y0 * mvh // fine_grid, max(y0 * mvh // fine_grid + 1, y1 * mvh // fine_grid)
        mx0, mx1 = x0 * mvw // fine_grid, max(x0 * mvw // fine_grid + 1, x1 * mvw // fine_grid)
        v = motion_vec[:, my0:my1, mx0:mx1].reshape(2, -1)
        mag = v.norm(dim=0)
        ang = torch.atan2(v[1], v[0])
        idx = ((ang + math.pi) / (2 * math.pi) * bins).long().clamp(0, bins - 1)
        hist = torch.zeros(bins, device=v.device).index_add_(0, idx, mag) / max(1, mag.numel()) / mv_scale
        rows.append(torch.cat([app.float(), hist]))
    return torch.stack(rows).cpu().numpy() if rows else np.zeros((0, feat1.shape[-1] + bins), np.float32)


class JointScorer:
    """Trains :class:`JointAE` on normal regions; scores a frame by its worst region's reconstruction error."""

    def __init__(self, dim: int, epochs: int = 50, lr: float = 1e-3, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.ae = JointAE(dim)
        self.epochs, self.lr = epochs, lr
        self.mu = np.zeros(dim, np.float32)
        self.sd = np.ones(dim, np.float32)

    def fit(self, feats: np.ndarray) -> None:
        if len(feats) < 8:
            raise ValueError(f"Joint score needs normal regions to train on, found {len(feats)}")
        self.mu, self.sd = feats.mean(0), feats.std(0) + 1e-6
        x = torch.from_numpy((feats - self.mu) / self.sd).float()
        opt = torch.optim.Adam(self.ae.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            for i in torch.randperm(len(x)).split(256):
                opt.zero_grad()
                F.mse_loss(self.ae(x[i]), x[i]).backward()
                opt.step()
        self.ae.eval()

    @torch.no_grad()
    def score(self, feats: np.ndarray) -> float:
        """Largest per-region error of one frame (NaN without regions)."""
        if len(feats) == 0:
            return float("nan")
        x = torch.from_numpy((feats - self.mu) / self.sd).float()
        return float(((self.ae(x) - x) ** 2).mean(1).max())

    def state(self) -> dict:
        return {"mu": self.mu, "sd": self.sd, "state_dict": {k: v.numpy() for k, v in self.ae.state_dict().items()}}

    @classmethod
    def from_state(cls, state: dict) -> JointScorer:
        obj = cls(len(state["mu"]))
        obj.mu, obj.sd = np.asarray(state["mu"]), np.asarray(state["sd"])
        obj.ae.load_state_dict({k: torch.as_tensor(v) for k, v in state["state_dict"].items()})
        obj.ae.eval()
        return obj


# --------------------------------------------------------------------- calibration
@dataclass
class Calibration:
    """Everything the test-time scorer needs, fitted on normal-validation data only."""

    scoring: dict
    scenes: list[str] = field(default_factory=list)
    cell_stats: dict = field(default_factory=dict)  # (scene, map) -> (mu, sd) arrays
    motion_threshold: dict = field(default_factory=dict)  # scene -> float
    chroma: bool = True
    k: dict = field(default_factory=dict)  # component -> chosen k
    comp_stats: dict = field(default_factory=dict)  # (scene, component) -> (mean, std)
    admitted: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    joint: JointScorer | None = None

    # ------------------------------------------------------------- fitting
    def fit_cells(self, maps: dict[str, np.ndarray], scenes: np.ndarray) -> None:
        """Per-scene, per-location log-error statistics (E5) and motion thresholds (E6)."""
        sc = self.scoring
        self.chroma = "ec_c" in maps and float(np.mean(maps.get("chroma_var", np.zeros(1)))) > sc["chroma_min_var"]
        self.scenes = sorted(set(scenes.tolist()))
        groups = {s: scenes == s for s in self.scenes} | {"__all__": np.ones(len(scenes), bool)}
        for s, sel in groups.items():
            if not sel.any():
                continue
            for name in ("ey_c", "ey_f") + (("ec_c", "ec_f") if self.chroma else ()):
                lg = np.log(maps[name][sel] + EPS)
                self.cell_stats[(s, name)] = (lg.mean(0), np.maximum(lg.std(0), sc["min_std"]))
            self.motion_threshold[s] = float(np.quantile(maps["motion"][sel], sc["region_quantile"]))

    def _stat(self, table: dict, scene: str, name: str):
        return table.get((scene, name), table.get(("__all__", name)))

    def whiten(self, maps: dict, scenes: np.ndarray, name: str) -> np.ndarray:
        out = np.empty_like(maps[name])
        for s in np.unique(scenes):
            sel = scenes == s
            mu, sd = self._stat(self.cell_stats, s, name)
            out[sel] = (np.log(maps[name][sel] + EPS) - mu) / sd
        return out

    def raw_components(self, maps: dict, scenes: np.ndarray, k_options: dict | None = None,
                       joint: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Component values; with ``k_options`` every candidate ``k`` is returned as ``name@k``."""
        sc = self.scoring
        n = len(maps["mse"])
        comps: dict[str, np.ndarray] = {}
        if sc["use_frame"]:
            comps["frame"] = np.log(maps["mse"] + EPS)
        chans = [("y", "ey")] + ([("c", "ec")] if self.chroma else [])
        ks = k_options or {}
        for tag, prefix in chans:
            z_c = self.whiten(maps, scenes, f"{prefix}_c").reshape(n, -1)
            z_f = self.whiten(maps, scenes, f"{prefix}_f")
            if sc["use_topk"]:
                for k in ks.get("topk", [self.k.get(f"topk_{tag}", sc["topk"])]):
                    comps[f"topk_{tag}" + (f"@{k}" if k_options else "")] = topk_mean(z_c, k)
            if sc["use_regions"]:
                fb_k = sc["region_fallback_k"]
                vals = topk_mean(z_f.reshape(n, -1), fb_k)
                for i in range(n):
                    thr = self.motion_threshold.get(scenes[i], self.motion_threshold.get("__all__"))
                    boxes = regions_from_motion(maps["motion"][i], thr, sc["region_margin"], sc["region_min_cells"])
                    if boxes:
                        vals[i] = max(float(z_f[i, y0:y1, x0:x1].mean()) for y0, y1, x0, x1 in boxes)
                comps[f"region_{tag}"] = vals
        if sc["use_latent"]:
            for k in ks.get("latent", [self.k.get("latent", sc["latent_k"])]):
                comps["latent" + (f"@{k}" if k_options else "")] = topk_mean(maps["latent"], k)
        if joint is not None:
            comps["joint"] = joint
        return comps

    def fit_component_stats(self, comps: dict[str, np.ndarray], scenes: np.ndarray) -> None:
        for name, v in comps.items():
            for s in list(np.unique(scenes)) + ["__all__"]:
                sel = scenes == s if s != "__all__" else np.ones(len(v), bool)
                vals = v[sel][np.isfinite(v[sel])]
                if len(vals):
                    self.comp_stats[(s, name)] = (float(vals.mean()), float(max(vals.std(), 1e-6)))

    def zscore(self, comps: dict[str, np.ndarray], scenes: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for name, v in comps.items():
            z = np.empty(len(v), dtype=np.float64)
            for s in np.unique(scenes):
                sel = scenes == s
                mu, sd = self._stat(self.comp_stats, s, name)
                z[sel] = (v[sel] - mu) / sd
            out[name] = np.where(np.isfinite(z), z, 0.0)  # a missing value is "as normal as average"
        return out

    def select(self, z_select: dict[str, np.ndarray], pseudo_labels: np.ndarray, normal_mask: np.ndarray) -> None:
        """Choose ``k`` per component and the admitted set on the pseudo-anomaly selection set."""
        sc = self.scoring
        report: dict = {"pseudo_auc": {}, "candidates": {}}
        best: dict[str, tuple[float, str]] = {}
        for name, v in z_select.items():
            auc = safe_auc(pseudo_labels, v)
            report["candidates"][name] = auc
            base = name.split("@")[0]
            if np.isfinite(auc) and (base not in best or auc > best[base][0]):
                best[base] = (auc, name)
        for base, (_, name) in best.items():
            if "@" in name:
                self.k[base] = int(name.split("@")[1])
        chosen = {base: z_select[name] for base, (_, name) in best.items()}
        aucs = {base: best[base][0] for base in chosen}
        report["pseudo_auc"] = aucs
        order = [b for b in sorted(aucs, key=aucs.get, reverse=True) if b in sc["components"]]
        if not order:
            raise RuntimeError("No scoring component enabled")
        admitted = [order[0]]
        fused = chosen[order[0]].copy()
        gates = []
        for cand in order[1:]:
            d_f = separation(safe_auc(pseudo_labels, fused))
            d_c = separation(aucs[cand])
            rho = float(np.corrcoef(fused[normal_mask], chosen[cand][normal_mask])[0, 1])
            threshold = math.sqrt(2 * (1 + rho)) - 1
            ok = sc["admissibility"] is False or (d_f > 0 and d_c / d_f > threshold)
            new = fused + chosen[cand]
            gates.append({"component": cand, "d_fused": d_f, "d_candidate": d_c, "rho": rho,
                          "threshold": threshold, "ratio": d_c / d_f if d_f else float("nan"), "admitted": ok,
                          "pseudo_auc_if_added": safe_auc(pseudo_labels, new)})
            if ok:
                admitted.append(cand)
                fused = new
        report["gates"] = gates
        report["fused_pseudo_auc"] = safe_auc(pseudo_labels, fused)
        self.admitted = admitted
        self.report = report

    # ------------------------------------------------------------- scoring
    def fuse(self, z: dict[str, np.ndarray]) -> np.ndarray:
        return np.sum([z[name] for name in self.admitted], axis=0)

    def score(self, maps: dict, scenes: np.ndarray, joint: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Anomaly score (higher = more anomalous) of every window plus each component's z-score."""
        z = self.zscore(self.raw_components(maps, scenes, joint=joint), scenes)
        z["fused"] = self.fuse(z)
        return z

    # ---------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {
            "scoring": self.scoring, "scenes": self.scenes, "chroma": self.chroma, "k": self.k,
            "admitted": self.admitted, "report": self.report,
            "cell_stats": {f"{s}|{n}": [mu.tolist(), sd.tolist()] for (s, n), (mu, sd) in self.cell_stats.items()},
            "motion_threshold": self.motion_threshold,
            "comp_stats": {f"{s}|{n}": list(v) for (s, n), v in self.comp_stats.items()},
            "joint": None if self.joint is None else {
                k: (v.tolist() if isinstance(v, np.ndarray) else {kk: vv.tolist() for kk, vv in v.items()})
                for k, v in self.joint.state().items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> Calibration:
        obj = cls(scoring=d["scoring"], scenes=d["scenes"], chroma=d["chroma"], k=d["k"],
                  admitted=d["admitted"], report=d.get("report", {}), motion_threshold=d["motion_threshold"])
        obj.cell_stats = {tuple(key.split("|", 1)): (np.asarray(v[0]), np.asarray(v[1]))
                          for key, v in d["cell_stats"].items()}
        obj.comp_stats = {tuple(key.split("|", 1)): tuple(v) for key, v in d["comp_stats"].items()}
        if d.get("joint"):
            j = d["joint"]
            obj.joint = JointScorer.from_state({"mu": np.asarray(j["mu"], np.float32),
                                                "sd": np.asarray(j["sd"], np.float32),
                                                "state_dict": {k: np.asarray(v, np.float32)
                                                               for k, v in j["state_dict"].items()}})
        return obj


# ---------------------------------------------------------------- video-level AUC
def causal_smooth(scores: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average using only past frames (a deployable alternative to the
    non-causal per-video min-max + Gaussian smoothing of the standard protocol)."""
    out = np.empty_like(scores, dtype=np.float64)
    acc = scores[0]
    for i, s in enumerate(scores):
        acc = alpha * s + (1 - alpha) * acc if i else s
        out[i] = acc
    return out


def video_level_aucs(per_video_scores: list[np.ndarray], per_video_labels: list[np.ndarray],
                     causal_alpha: float = 0.3) -> dict[str, float]:
    """Micro (pooled), macro (per-video mean) and causal AUCs of anomaly scores (higher = anomalous).

    ``micro``/``macro`` use the standard protocol: per-video min-max normalisation and Gaussian
    smoothing (sigma 10), as for VADMamba. ``causal`` uses the calibrated scores with causal smoothing.
    """
    from .metrics import clip_scores

    normal = [clip_scores(-s) for s in per_video_scores]  # clip_scores expects "high = normal"
    labels = np.concatenate(per_video_labels)
    micro = safe_auc(labels, -np.concatenate(normal))
    per_video = [safe_auc(y, -n) for n, y in zip(normal, per_video_labels, strict=True)]
    per_video = [a for a in per_video if np.isfinite(a)]
    causal = safe_auc(labels, np.concatenate([causal_smooth(s, causal_alpha) for s in per_video_scores]))
    return {"micro": micro, "macro": float(np.mean(per_video)) if per_video else float("nan"), "causal": causal}


def group_by_video(values: np.ndarray, videos: np.ndarray) -> dict[int, np.ndarray]:
    out: dict[int, list] = defaultdict(list)
    for v, x in zip(videos.tolist(), values.tolist(), strict=True):
        out[v].append(x)
    return {k: np.asarray(v) for k, v in out.items()}


__all__ = [
    "COMPONENTS",
    "Calibration",
    "JointAE",
    "JointScorer",
    "causal_smooth",
    "concat_maps",
    "group_by_video",
    "luma_chroma",
    "region_features",
    "regions_from_motion",
    "safe_auc",
    "separation",
    "to_numpy",
    "topk_mean",
    "video_level_aucs",
    "window_maps",
]
