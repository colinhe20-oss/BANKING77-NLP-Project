"""Download and prepare official google/boolq validation split for cross-task retention eval."""
from __future__ import annotations
import json
import random
import urllib.request
from pathlib import Path
from src.common import ROOT, save, save_lines, sha, sha_bytes, announce

BOOLQ_DIR = ROOT / "extensions/data/boolq"
BOOLQ_RAW = BOOLQ_DIR / "validation-00000-of-00001.parquet"


def fetch_and_prepare(n_eval: int = 1000, sample_seed: int = 2026) -> dict:
    import pyarrow.parquet as pq

    BOOLQ_DIR.mkdir(parents=True, exist_ok=True)
    meta_url = "https://huggingface.co/api/datasets/google/boolq"
    with urllib.request.urlopen(meta_url, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    revision = meta["sha"]

    url = f"https://huggingface.co/datasets/google/boolq/resolve/{revision}/data/validation-00000-of-00001.parquet"
    if not BOOLQ_RAW.exists():
        announce(phase="boolq_download", url=url)
        urllib.request.urlretrieve(url, BOOLQ_RAW)

    file_sha = sha(BOOLQ_RAW)
    table = pq.read_table(BOOLQ_RAW)
    rows_raw = table.to_pylist()
    assert len(rows_raw) == 3270, f"unexpected boolq val size: {len(rows_raw)}"

    all_rows = []
    for i, r in enumerate(rows_raw):
        ans = bool(r["answer"])
        all_rows.append(dict(
            id=f"boolq_val:{i:05d}",
            row=i,
            question=r["question"],
            passage=r["passage"],
            label_id=1 if ans else 0,  # 0=No ([1]), 1=Yes ([2])
            label_name="yes" if ans else "no",
            sha256=sha_bytes((r["question"] + "\n" + r["passage"]).encode("utf-8")),
        ))

    # Stratified sample of n_eval examples (preserving Yes/No ratio)
    rng = random.Random(sample_seed)
    by_label = {0: [r for r in all_rows if r["label_id"] == 0],
                1: [r for r in all_rows if r["label_id"] == 1]}
    n0 = round(n_eval * len(by_label[0]) / len(all_rows))
    n1 = n_eval - n0
    rng.shuffle(by_label[0])
    rng.shuffle(by_label[1])
    sampled = sorted(by_label[0][:n0] + by_label[1][:n1], key=lambda r: r["row"])
    assert len(sampled) == n_eval

    save_lines(BOOLQ_DIR / "validation_full.jsonl", all_rows)
    save_lines(BOOLQ_DIR / "validation_1000.jsonl", sampled)
    manifest = dict(
        repo="google/boolq",
        revision=revision,
        file="data/validation-00000-of-00001.parquet",
        sha256=file_sha,
        full_n=len(all_rows),
        full_pos=len(by_label[1]),
        full_neg=len(by_label[0]),
        sample_n=len(sampled),
        sample_pos=n1,
        sample_neg=n0,
        sample_seed=sample_seed,
        mapping=[
            dict(code="1", label_id=0, label_name="no", display="No"),
            dict(code="2", label_id=1, label_name="yes", display="Yes"),
        ],
    )
    save(BOOLQ_DIR / "manifest.json", manifest)
    announce(phase="boolq_ready", **manifest)
    return manifest


if __name__ == "__main__":
    fetch_and_prepare()
