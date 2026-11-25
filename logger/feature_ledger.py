"""Feature ledger: records which features each run used and what each feature did to performance.

Nothing in this module lists the features by name. A run's *feature set* is read from its
configuration: every key of the dataset profile, nested keys flattened to dotted names
(``tcg.stem_strides``, ``tcg.scoring.use_regions``, ...). A feature added, renamed or removed in the
config is therefore picked up without touching this file. Only keys that cannot change a result
are left out (I/O paths, worker counts, GPU ids, resume flags); path-valued keys are reduced to
whether they are set, so ``tcg.motion_vector_dir`` counts as "motion vectors on/off".

Every run appends records to ``<exp_dir>/<dataset>/feature_ledger.jsonl``:

* ``eval``  -- one per label-free evaluation during training (normal-val error, pseudo-anomaly AUC, ...);
* ``train`` -- the selected (best pseudo-AUC) evaluation of a finished training run;
* ``test``  -- the test report of ``EvaluateTCG.py`` (fused and per-component AUC, throughput).

:func:`attribute` turns the ledger into per-feature effects: runs with identical features but
different seeds are pooled (mean, s.d., n), and every pair of feature sets that differ in exactly
one key gives one measured effect of changing that key. Features absent from older records are
compared as ``<absent>``, so the ledger keeps working when features are added later.

Test AUC is stored and reported for the record only. Nothing here chooses a model or a setting.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

LEDGER_NAME = "feature_ledger.jsonl"
ABSENT = "<absent>"

# Keys that cannot change a result: dropped from the feature set.
IGNORED_KEYS = frozenset({
    "exp_dir", "dataset_path", "dataset_type", "labels_path", "gt_dir", "gt_mismatch", "inherit",
    "gpus", "num_workers", "num_workers_test", "test_batch_size", "resume", "allow_pickle",
    "vram_cache", "seed",
})
# Keys whose value is a location: only "set or not" is a feature.
PATH_SUFFIXES = ("_dir", "_path", "_weights", "_file")

# Metrics where lower is better; everything else is treated as higher-is-better.
LOWER_IS_BETTER = ("mse", "loss", "seconds", "vram", "cv")

# Metrics shown first in reports, when present.
HEADLINE = ("pseudo_auc", "val_mse", "val_mse_cv", "test_micro", "test_macro", "test_causal", "fps")


# --------------------------------------------------------------------------- feature extraction
def _is_path_key(key: str) -> bool:
    leaf = key.rsplit(".", 1)[-1]
    return leaf.endswith(PATH_SUFFIXES) or leaf in ("pretrained_pred", "pretrained_recon")


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}, "c": [1, 2]}`` -> ``{"a.b": 1, "c": [1, 2]}`` (lists are leaf values)."""
    out: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def extract_features(config: Mapping[str, Any]) -> dict[str, Any]:
    """Feature set of a run: every result-relevant config key, flattened and normalised."""
    features = {}
    for key, value in flatten(config).items():
        if key.split(".", 1)[0] in IGNORED_KEYS or key.rsplit(".", 1)[-1] in IGNORED_KEYS:
            continue
        if _is_path_key(key):
            value = bool(value)
        features[key] = value
    return dict(sorted(features.items()))


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def signature(features: Mapping[str, Any]) -> str:
    """Stable identity of a feature set (used to pool seeds)."""
    return _canon(dict(sorted(features.items())))


def diff_features(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Keys whose value differs from ``a`` to ``b``; a key missing on one side is ``<absent>``."""
    out = {}
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, ABSENT), b.get(key, ABSENT)
        if _canon(va) != _canon(vb):
            out[key] = (va, vb)
    return out


def numeric_metrics(record: Mapping[str, Any]) -> dict[str, float]:
    """Finite numbers of a (possibly nested) metric dict, flattened to dotted names."""
    out = {}
    for key, value in flatten(record).items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            out[key] = float(value)
    return out


def higher_is_better(metric: str) -> bool:
    return not any(tag in metric for tag in LOWER_IS_BETTER)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


# --------------------------------------------------------------------------- the ledger
class FeatureLedger:
    """Appends feature-tagged metric records of one run to the dataset's shared ledger."""

    def __init__(self, cfg, run_name: str, path: str | None = None) -> None:
        config = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
        self.dataset = str(config.get("dataset_type", "unknown"))
        self.run_name = run_name
        self.seed = config.get("seed")
        self.features = extract_features(config)
        self.path = path or os.path.join(config.get("exp_dir", "experiments"), self.dataset, LEDGER_NAME)
        self.commit = _git_commit()

    def log(self, kind: str, metrics: Mapping[str, Any], **extra: Any) -> dict:
        """Append one record. ``metrics`` may be nested; non-numeric extras go in ``extra``."""
        record = {
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "dataset": self.dataset, "run": self.run_name, "seed": self.seed, "commit": self.commit,
            "kind": kind, "signature": signature(self.features), "features": self.features,
            "metrics": numeric_metrics(metrics), **extra,
        }
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        return record

    def describe(self, kind: str = "train") -> str:
        """Text for the run log: how this run's features differ from the nearest earlier run."""
        records = [r for r in load(self.path) if r.get("kind") == kind and r.get("run") != self.run_name]
        lines = [f"Feature ledger: {self.path} ({len(self.features)} features tracked)"]
        if not records:
            lines.append("  no earlier run of this kind to compare with")
            return "\n".join(lines)
        nearest = min(records, key=lambda r: len(diff_features(r["features"], self.features)))
        changes = diff_features(nearest["features"], self.features)
        lines.append(f"  nearest earlier run: {nearest['run']} (seed {nearest.get('seed')}), "
                     f"{len(changes)} feature(s) differ")
        for key, (old, new) in changes.items():
            lines.append(f"    {key}: {_canon(old)} -> {_canon(new)}")
        return "\n".join(lines)


def load(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- attribution
def _stats(values: list[float]) -> tuple[float, float, int]:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else float("nan")
    return mean, sd, n


def pool(records: Iterable[Mapping]) -> list[dict]:
    """Group records by feature set; one entry per set with per-metric mean, s.d. and n (seeds).

    Several records of one run and seed (e.g. repeated evaluations) keep only the latest.
    """
    latest: dict[tuple, Mapping] = {}
    first_seen: dict[str, int] = {}
    for i, r in enumerate(records):
        latest[(r["signature"], r.get("run"), r.get("seed"))] = r
        first_seen.setdefault(r["signature"], i)
    groups: dict[str, dict] = {}
    for r in latest.values():
        g = groups.setdefault(r["signature"], {"features": r["features"], "runs": [], "values": defaultdict(list),
                                               "order": first_seen[r["signature"]]})
        g["runs"].append(f"{r.get('run')}@{r.get('seed')}")
        for m, v in r["metrics"].items():
            g["values"][m].append(v)
    out = []
    for sig, g in groups.items():
        out.append({"signature": sig, "features": g["features"], "runs": sorted(g["runs"]), "order": g["order"],
                    "metrics": {m: _stats(v) for m, v in g["values"].items()}})
    return sorted(out, key=lambda g: g["order"])


def attribute(records: Iterable[Mapping], kind: str = "train") -> dict[str, list[dict]]:
    """Per-feature effects from every pair of pooled runs that differ in exactly one feature.

    Returns ``{feature_key: [effect, ...]}``; each effect has ``from``/``to`` values, the runs on
    each side, and per-metric ``delta`` (to minus from; "from" is the feature set logged first), both sides' n, and the s.e. of the delta
    when both sides have repeated seeds (``nan`` otherwise).
    """
    groups = pool(r for r in records if r.get("kind") == kind)
    effects: dict[str, list[dict]] = defaultdict(list)
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            changes = diff_features(a["features"], b["features"])
            if len(changes) != 1:
                continue
            (key, (va, vb)), = changes.items()
            # groups are in ledger order: the earlier feature set is the reference, the later one the change
            src, dst = a, b
            deltas = {}
            for m in set(src["metrics"]) & set(dst["metrics"]):
                ma, sa, na = src["metrics"][m]
                mb, sb, nb = dst["metrics"][m]
                se = math.sqrt(sa * sa / na + sb * sb / nb) if na > 1 and nb > 1 else float("nan")
                deltas[m] = {"delta": mb - ma, "se": se, "n_from": na, "n_to": nb}
            effects[key].append({"from": src["features"].get(key, ABSENT), "to": dst["features"].get(key, ABSENT),
                                 "runs_from": src["runs"], "runs_to": dst["runs"], "metrics": deltas})
    return dict(effects)


def _fmt(v: float) -> str:
    return "nan" if v != v else f"{v:+.4f}"


def format_report(records: list[Mapping], kind: str = "train", metrics: tuple[str, ...] = ()) -> str:
    """Human-readable feature table plus one-feature effects; ``metrics`` limits the columns."""
    records = [r for r in records if r.get("kind") == kind]
    if not records:
        return f"No '{kind}' records in the ledger."
    groups = pool(records)
    groups.sort(key=lambda g: g["order"])
    available = sorted({m for g in groups for m in g["metrics"]})
    shown = [m for m in (metrics or HEADLINE) if m in available] or available[:6]
    varying = sorted({k for g in groups for h in groups for k in diff_features(g["features"], h["features"])})

    lines = [f"== {len(groups)} feature set(s), {len(records)} '{kind}' record(s); "
             f"{len(varying)} feature(s) vary across runs =="]
    for g in groups:
        setting = ", ".join(f"{k}={_canon(g['features'].get(k, ABSENT))}" for k in varying) or "(all identical)"
        vals = " | ".join(f"{m} {g['metrics'][m][0]:.4f}"
                          + (f" +/- {g['metrics'][m][1]:.4f}" if g['metrics'][m][2] > 1 else "")
                          + f" (n={g['metrics'][m][2]})" for m in shown if m in g["metrics"])
        lines.append(f"  [{', '.join(g['runs'])}] {setting}\n      {vals}")

    effects = attribute(records, kind)
    lines.append("== one-feature effects (pairs of feature sets differing in exactly one key) ==")
    if not effects:
        lines.append("  none yet: run variants that change one feature at a time")
    for key in sorted(effects):
        for e in effects[key]:
            lines.append(f"  {key}: {_canon(e['from'])} -> {_canon(e['to'])}  "
                         f"({', '.join(e['runs_from'])} vs {', '.join(e['runs_to'])})")
            for m in shown:
                if m in e["metrics"]:
                    d = e["metrics"][m]
                    good = (d["delta"] > 0) == higher_is_better(m)
                    sig = "" if d["se"] != d["se"] else (" *" if abs(d["delta"]) > 1.96 * d["se"] else " (within noise)")
                    lines.append(f"      {m:14s} {_fmt(d['delta'])} se {_fmt(d['se'])} "
                                 f"n {d['n_from']}/{d['n_to']} {'better' if good else 'worse'}{sig}")
    lines.append("Test AUC entries are for reporting only; choices use label-free metrics (pseudo_auc, val_mse).")
    return "\n".join(lines)


__all__ = ["ABSENT", "LEDGER_NAME", "FeatureLedger", "attribute", "diff_features", "extract_features",
           "flatten", "format_report", "load", "numeric_metrics", "pool", "signature"]
