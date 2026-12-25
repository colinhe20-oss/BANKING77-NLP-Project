"""Prepare Stage-2 seed initializations, shuffled orders, and val-based HN weights.

Never writes to any Stage-1 locked directory (initial/, data/, locks/, runs/, results/).
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json
import torch
from src.common import ROOT, DATA, CONFIG, LABELS, read, lines, save, save_lines, sha, hashes, announce
from src.data import ordered
from src.model import base_model, set_seed, store_adapter, cleanup

EXT = ROOT / "extensions"
EXT_DATA = EXT / "data"
EXT_INIT = EXT / "initial"


def make_seed_data(seed: int) -> dict:
    EXT_DATA.mkdir(parents=True, exist_ok=True)
    dst = EXT_DATA / f"selected_seed_{seed}.jsonl"
    if dst.exists():
        rows = lines(dst)
        return dict(seed=seed, path=str(dst.relative_to(ROOT).as_posix()), n=len(rows), sha256=sha(dst))
    train = lines(DATA / "train.jsonl")
    # train.jsonl is already ordered with seed 42; shuffle deterministically with `seed`.
    rows = ordered(train, seed)
    assert len(rows) == 9003 and {r["label_id"] for r in rows} == set(LABELS)
    save_lines(dst, rows, immutable=True)
    return dict(seed=seed, path=str(dst.relative_to(ROOT).as_posix()), n=len(rows), sha256=sha(dst))


def make_seed_init(seed: int, device: str = "cpu") -> dict:
    from peft import LoraConfig, get_peft_model
    path = EXT_INIT / f"seed_{seed}"
    stamp = EXT_INIT / f"init_seed_{seed}.json"
    if stamp.exists():
        return read(stamp)
    cfg = read(CONFIG / "experiment.json")
    set_seed(seed)
    model = base_model(device=device, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32)
    set_seed(seed)
    model = get_peft_model(model, LoraConfig(**cfg["lora"]))
    train_params = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(train_params) == 4 * model.config.num_hidden_layers
    assert all(torch.count_nonzero(p).item() == 0 for n, p in model.named_parameters() if "lora_B" in n)
    path.mkdir(parents=True, exist_ok=True)
    store_adapter(model, path)
    info = dict(
        seed=seed,
        lora=cfg["lora"],
        files=hashes(path.glob("*")),
        adapter_sha256=sha(path / "adapter_model.safetensors"),
        trainable_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    save(stamp, info, immutable=True)
    del model
    cleanup()
    return info


def make_hn_confusion_weights(top_k: int = 15, hard_weight: float = 2.0) -> dict:
    """Derive class weights STRICTLY from Stage-1 T-P VALIDATION errors (never test!)."""
    EXT_DATA.mkdir(parents=True, exist_ok=True)
    dst = EXT_DATA / "hn_confusion_weights.json"
    val_path = ROOT / "runs/T/validation/P.jsonl"
    assert val_path.is_file(), f"missing {val_path}"
    val_recs = lines(val_path)
    assert len(val_recs) == 1000

    errors = Counter()
    totals = Counter()
    pair_errors = Counter()
    for r in val_recs:
        y = r["label_id"]
        p = r["pred"]
        totals[y] += 1
        if p != y:
            errors[y] += 1
            pair_errors[(y, p)] += 1

    ranked = sorted(LABELS, key=lambda c: (-errors[c], c))
    hard_classes = sorted(ranked[:top_k])
    hard_set = set(hard_classes)

    train = lines(DATA / "selected.jsonl")
    raw_w = [hard_weight if r["label_id"] in hard_set else 1.0 for r in train]
    mean_w = sum(raw_w) / len(raw_w)
    norm_w = {r["id"]: w / mean_w for r, w in zip(train, raw_w)}

    mapping = {m["label_id"]: m["label_name"] for m in read(DATA / "mapping.json")}
    info = dict(
        source=str(val_path.relative_to(ROOT).as_posix()),
        source_sha256=sha(val_path),
        note="Computed strictly from validation split; test split never read.",
        top_k=top_k,
        hard_weight_raw=hard_weight,
        mean_raw_weight=mean_w,
        hard_classes=[
            dict(
                label_id=c,
                label_name=mapping[c],
                val_errors=errors[c],
                val_total=totals[c],
                norm_weight=hard_weight / mean_w,
            )
            for c in hard_classes
        ],
        top_confused_pairs=[
            dict(truth=mapping[a], pred=mapping[b], count=cnt)
            for (a, b), cnt in pair_errors.most_common(15)
        ],
        weights=norm_w,
    )
    save(dst, info, immutable=False)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-init", action="store_true")
    args = ap.parse_args()

    ext_cfg = read(EXT / "config.json")
    for seed in ext_cfg["multiseed"]["new_seeds"]:
        d = make_seed_data(seed)
        announce(phase="ext_seed_data", **d)
        if not args.skip_init:
            i = make_seed_init(seed, device=args.device)
            announce(phase="ext_seed_init", seed=seed, adapter_sha256=i["adapter_sha256"])

    hn = ext_cfg["arms"]["HN_C"]
    w = make_hn_confusion_weights(top_k=hn["hn_top_k"], hard_weight=hn["hn_weight"])
    announce(
        phase="ext_hn_weights",
        top_k=w["top_k"],
        n_hard_classes=len(w["hard_classes"]),
        mean_raw_weight=w["mean_raw_weight"],
        hard_sample_count=sum(1 for v in w["weights"].values() if v > 1.0),
    )


if __name__ == "__main__":
    main()
