"""CPU-only integrity checks shared by the extension evaluators and the aggregator."""
from __future__ import annotations

import math
from pathlib import Path

from src.common import ROOT, lines, read, sha

EXT = ROOT / "extensions"


def check_boolq(path: Path, summary: dict, source: list[dict] | None = None) -> None:
    """A stale summary must never turn an incomplete prediction file into a cache hit."""
    sample = EXT / "data/boolq/validation_1000.jsonl"
    source = lines(sample) if source is None else source
    expected = read(EXT / "data/boolq/manifest.json")["sample_n"]
    records = lines(path)
    if (len(source) != expected or len({r["id"] for r in source}) != expected
            or len(records) != expected or summary["n"] != expected or summary["skipped_long"]):
        raise ValueError(f"{path}: expected {expected} distinct items, got {len(records)} records")
    for name, file in (("predictions_sha256", path), ("sample_sha256", sample)):
        if name in summary and summary[name] != sha(file):
            raise ValueError(f"{file}: {name} mismatch")

    hits = {"G": 0, "P": 0}
    valid = {"G": 0, "P": 0}
    residuals = {k: [0.0] * 15 for k in hits}
    for item, rec in zip(source, records, strict=True):
        if (item["id"], item["label_id"]) != (rec["id"], rec["label_id"]):
            raise ValueError(f"{path}: ID or label mismatch at {item['id']}")
        a, b = rec["p_scores"]
        u, v = math.exp(a - max(a, b)), math.exp(b - max(a, b))
        probs = [u / (u + v), v / (u + v)]
        g = {"1]": 0, "2]": 1}.get(rec["g_raw"], -1)
        p = int(b > a)
        if (rec["g_pred"] != g or rec["g_valid"] != (g >= 0) or rec["p_pred"] != p
                or len(rec["p_probs"]) != 2
                or not all(math.isclose(x, y, abs_tol=1e-10) for x, y in zip(rec["p_probs"], probs))
                or not math.isclose(rec["p_conf"], probs[p], abs_tol=1e-10)):
            raise ValueError(f"{path}: decision mismatch at {item['id']}")
        for key, pred in (("G", g), ("P", p)):
            conf = rec[key.lower() + "_conf"]
            if not 0 <= conf <= 1:
                raise ValueError(f"{path}: invalid confidence at {item['id']}")
            hit = int(pred == item["label_id"])
            hits[key] += hit
            valid[key] += int(pred >= 0)
            residuals[key][min(int(conf * 15), 14)] += hit - conf
    for key, count in hits.items():
        metrics = dict(correct=count, acc=count / expected, valid_rate=valid[key] / expected,
                       ece=sum(map(abs, residuals[key])) / expected)
        for field, value in metrics.items():
            if not math.isclose(value, summary[key][field], rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"{path}: inconsistent {key}.{field}")
    if not math.isclose(sum(r["latency_ms"] for r in records) / expected, summary["mean_ms"],
                        rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{path}: inconsistent latency")


def kl_record(arm, item, positions):
    """Keep the three full-vocabulary KL values in gold suffix order, in nats."""
    if len(positions) != 3 or not all(math.isfinite(x) and x >= -1e-5 for x in positions):
        raise ValueError(f"invalid KL for {arm} {item['id']}: {positions}")
    return dict(arm=arm, id=item["id"], label_id=item["label_id"], label_name=item["label_name"],
                text_sha256=item["sha256"], kl_pos=positions, kl_total=sum(positions))


def validate_kl_records(records, arm, items, *, partial=False):
    if len(records) > len(items) or (not partial and len(records) != len(items)):
        raise ValueError(f"{arm} has {len(records)}/{len(items)} KL records")
    for item, row in zip(items, records):
        if row != kl_record(arm, item, row["kl_pos"]):
            raise ValueError(f"wrong item, label or KL total in {arm} at {item['id']}")


def summarize_kl(path, arm, items):
    import numpy as np
    records = lines(path)
    validate_kl_records(records, arm, items)
    if len({r["id"] for r in records}) != len(items):
        raise ValueError(f"duplicate IDs in {path}")
    pos = np.asarray([r["kl_pos"] for r in records], dtype=np.float64)
    total = pos.sum(axis=1)
    return dict(n=len(items), n_classes=len({r["label_id"] for r in records}), kl_type="reverse",
                unit="nats", scope="full_split", positions=["first_digit", "second_digit", "bracket"],
                conditioning="gold_suffix_prefix", vocabulary="full",
                mean_total_kl=float(total.mean()), mean_pos_kl=pos.mean(axis=0).tolist(),
                p50_total_kl=float(np.median(total)), p95_total_kl=float(np.percentile(total, 95)),
                records=path.relative_to(ROOT).as_posix(), records_sha256=sha(path))
