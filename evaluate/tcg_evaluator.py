"""Runs TCG-Mamba over a split and turns its outputs into calibrated scores and AUCs.

Label use, explicitly:
  * normal-validation windows (held-out *training* frames, P5) fit every statistic;
  * selection-family pseudo-anomalies (built from those windows) choose ``k`` and the admitted
    components;
  * test labels are only used to *report* AUC, never to choose anything.
"""

from __future__ import annotations

import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils import data

from .calibrated_scoring import (
    Calibration,
    JointScorer,
    concat_maps,
    group_by_video,
    region_features,
    regions_from_motion,
    safe_auc,
    to_numpy,
    video_level_aucs,
    window_maps,
)


def make_loader(dataset, cfg, shuffle=False, batch_size=None, drop_last=False, device=None):
    workers = cfg.get("num_workers_test", 0) if not shuffle else cfg.num_workers
    return data.DataLoader(dataset, batch_size=batch_size or cfg.test_batch_size, shuffle=shuffle,
                           num_workers=workers, drop_last=drop_last,
                           pin_memory=device is not None and device.type == "cuda",
                           persistent_workers=workers > 0)


def _tile_starts(size: int, tile: int, stride: int) -> list[int]:
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] != size - tile:
        starts.append(size - tile)
    return starts


@torch.no_grad()
def predict(model, batch: dict, cfg, device: torch.device, use_amp: bool = False) -> dict[str, torch.Tensor]:
    """Model outputs on full frames: one pass (``inference: full``) or overlapping tiles (``sliding``)."""
    t = cfg.tcg
    frames = batch["frames"].to(device, non_blocking=True)
    motion = batch.get("motion")
    motion = motion.to(device) if motion is not None else None
    autocast = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    b, _, _, h, w = frames.shape
    crop = t.get("crop_size")
    if t.get("inference", "full") != "sliding" or not crop or crop >= min(h, w):
        with autocast:
            return model(frames, torch.zeros(b, 2, device=device), motion)
    stride = max(model.bottleneck_stride, crop // 2)
    acc: dict[str, torch.Tensor] = {}
    cnt: dict[str, torch.Tensor] = {}
    for y0 in _tile_starts(h, crop, stride):
        for x0 in _tile_starts(w, crop, stride):
            origin = torch.tensor([[x0, y0]], device=device, dtype=torch.float32).expand(b, 2)
            mv = motion[..., y0 // 8:(y0 + crop) // 8, x0 // 8:(x0 + crop) // 8] if motion is not None else None
            with autocast:
                out = model(frames[..., y0:y0 + crop, x0:x0 + crop], origin, mv)
            for key, scale, last in (("pred", 1, False), ("latent_distance", model.bottleneck_stride, False),
                                     ("feat1", 4, True)):
                v = out[key].float()
                if key not in acc:
                    shape = list(v.shape)
                    if last:
                        shape[1], shape[2] = h // scale, w // scale
                    else:
                        shape[-2], shape[-1] = h // scale, w // scale
                    acc[key] = torch.zeros(shape, device=device)
                    cnt[key] = torch.zeros(shape, device=device)
                sy, sx, ty, tx = y0 // scale, x0 // scale, crop // scale, crop // scale
                if last:
                    acc[key][:, sy:sy + ty, sx:sx + tx] += v
                    cnt[key][:, sy:sy + ty, sx:sx + tx] += 1
                else:
                    acc[key][..., sy:sy + ty, sx:sx + tx] += v
                    cnt[key][..., sy:sy + ty, sx:sx + tx] += 1
    return {k: acc[k] / cnt[k] for k in acc}


class TCGRunner:
    """Collects score maps of a loader; fits a :class:`Calibration`; scores a test split."""

    def __init__(self, model, cfg, device: torch.device) -> None:
        self.model, self.cfg, self.device = model, cfg, device
        self.sc = cfg.tcg["scoring"]
        self.use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"

    @torch.no_grad()
    def collect(self, loader, calibration: Calibration | None = None, joint_features: bool = False) -> dict:
        """Maps of every window plus bookkeeping; joint features / joint scores when requested."""
        dataset = getattr(loader.dataset, "base", loader.dataset)
        scene_names = list(dataset.scenes)  # each dataset numbers its own scenes
        was_training = self.model.training
        self.model.eval()
        chunks, scenes, videos, idx, plabels, pkinds = [], [], [], [], [], []
        joint_rows: list[np.ndarray] = []
        joint_scores: list[float] = []
        start, n_frames = time.time(), 0
        try:
            for batch in loader:
                out = predict(self.model, batch, self.cfg, self.device, self.use_amp)
                target = batch["target"].to(self.device)
                last = batch["frames"][:, -1].to(self.device)
                motion_t = batch.get("motion_target")
                motion_t = motion_t.to(self.device) if motion_t is not None else None
                maps = to_numpy(window_maps(out["pred"], target, last, out["latent_distance"], self.sc["grid"],
                                            self.sc["fine_grid"], motion_t))
                chunks.append(maps)
                names = [scene_names[int(s)] for s in batch["scene"]]
                scenes.extend(names)
                videos.extend(int(v) for v in batch["video"])
                idx.extend(int(i) for i in batch["target_index"])
                if "pseudo_label" in batch:
                    plabels.extend(int(v) for v in batch["pseudo_label"])
                    pkinds.extend(int(v) for v in batch["pseudo_kind"])
                if (joint_features or (calibration and calibration.joint)) and motion_t is not None:
                    for i in range(len(names)):
                        thr = calibration.motion_threshold.get(names[i], calibration.motion_threshold["__all__"])
                        boxes = regions_from_motion(maps["motion"][i], thr, self.sc["region_margin"],
                                                    self.sc["region_min_cells"])
                        feats = region_features(out["feat1"][i].float(), motion_t[i], boxes, self.sc["fine_grid"])
                        if joint_features:
                            joint_rows.append(feats)
                        else:
                            joint_scores.append(calibration.joint.score(feats))
                n_frames += len(names)
        finally:
            self.model.train(was_training)
        elapsed = time.time() - start
        result = {"maps": concat_maps(chunks), "scenes": np.asarray(scenes), "videos": np.asarray(videos),
                  "target_index": np.asarray(idx), "fps": n_frames / max(elapsed, 1e-9)}
        if plabels:
            result["pseudo_label"], result["pseudo_kind"] = np.asarray(plabels), np.asarray(pkinds)
        if joint_features:
            result["joint_features"] = np.concatenate(joint_rows) if joint_rows else np.zeros((0, 1))
        if joint_scores:
            result["joint"] = np.asarray(joint_scores)
        return result

    def fit_calibration(self, calib_loader, select_loader) -> Calibration:
        """Label-free calibration: statistics on normal windows, choices on pseudo-anomalies."""
        sc = self.sc
        cal = Calibration(scoring=dict(sc))
        calib = self.collect(calib_loader)
        cal.fit_cells(calib["maps"], calib["scenes"])
        use_joint = sc["use_joint"] and "joint" in sc["components"] and bool(self.cfg.tcg.get("motion_vector_dir"))
        joint_calib = None
        if use_joint:
            rows = self.collect(calib_loader, cal, joint_features=True)["joint_features"]
            cal.joint = JointScorer(rows.shape[1], epochs=sc["joint_epochs"], seed=self.cfg.seed)
            cal.joint.fit(rows)
            joint_calib = self.collect(calib_loader, cal)["joint"]
        k_opts = {"topk": sc["topk_options"], "latent": sc["latent_k_options"]}
        comps_calib = cal.raw_components(calib["maps"], calib["scenes"], k_opts, joint=joint_calib)
        cal.fit_component_stats(comps_calib, calib["scenes"])

        sel = self.collect(select_loader, cal if use_joint else None)
        comps_sel = cal.raw_components(sel["maps"], sel["scenes"], k_opts, joint=sel.get("joint"))
        z_sel = cal.zscore(comps_sel, sel["scenes"])
        cal.select(z_sel, sel["pseudo_label"], sel["pseudo_label"] == 0)
        # component statistics again with the chosen k (names without the "@k" suffix)
        cal.fit_component_stats(cal.raw_components(calib["maps"], calib["scenes"], joint=joint_calib),
                                calib["scenes"])
        fused = cal.score(sel["maps"], sel["scenes"], joint=sel.get("joint"))["fused"]
        cal.report["pseudo_auc_by_kind"] = {
            kind: safe_auc(sel["pseudo_label"][m], fused[m])
            for kind, m in (("motion", np.isin(sel["pseudo_kind"], [0, 1]) & self._paired(sel, 1)),
                            ("appearance", np.isin(sel["pseudo_kind"], [0, 2]) & self._paired(sel, 2)))}
        cal.report["normal_val_mse"] = float(np.mean(calib["maps"]["mse"]))
        cal.report["normal_val_mse_cv"] = float(np.std(calib["maps"]["mse"]) / max(np.mean(calib["maps"]["mse"]),
                                                                                   1e-12))
        return cal

    @staticmethod
    def _paired(sel: dict, kind: int) -> np.ndarray:
        """Windows whose anomalous twin has ``kind`` (normal item ``2i`` pairs with ``2i+1``)."""
        k = sel["pseudo_kind"]
        twin = np.repeat(k.reshape(-1, 2)[:, 1], 2) if len(k) % 2 == 0 else k
        return twin == kind

    def evaluate(self, test_loader, clip_labels: list[np.ndarray], calibration: Calibration) -> dict:
        """Test AUCs (micro / macro / causal) of the fused score and of every component (reporting only)."""
        res = self.collect(test_loader, calibration)
        z = calibration.score(res["maps"], res["scenes"], joint=res.get("joint"))
        n_videos = len(clip_labels)
        report: dict = {"fps": res["fps"], "admitted": list(calibration.admitted), "components": {}}
        for name, values in z.items():
            by_video = group_by_video(values, res["videos"])
            scores = [by_video.get(v, np.zeros(0)) for v in range(n_videos)]
            keep = [i for i in range(n_videos) if len(scores[i])]
            for i in keep:
                if len(scores[i]) != len(clip_labels[i]):
                    raise ValueError(f"video {i}: {len(scores[i])} scores for {len(clip_labels[i])} labels")
            aucs = video_level_aucs([scores[i] for i in keep], [clip_labels[i] for i in keep],
                                    self.sc["causal_alpha"])
            if name == "fused":
                report.update(aucs)
                report["scores"] = {i: scores[i] for i in keep}
            else:
                report["components"][name] = aucs
        return report


__all__ = ["TCGRunner", "make_loader", "predict"]
