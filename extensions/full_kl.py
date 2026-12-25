"""Full BANKING77 test KL audit. Run python -m extensions.full_kl --batch-size 4.

No G/P decoding, fitting, or model weight writes. All adapters see identical
right-padded gold paths. The frozen model is evaluated once per batch.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

from src.common import ROOT, DATA, MODEL, CONFIG, announce, dump, hashes, lines, read, save, sha, write
from src.data import Prompt
from src.model import base_model, cleanup, device_report
from src.training import encoded, logits_for
from extensions.eval import load_banking_split, resolve_adapter
from extensions.losses import token_kl_from_logits
from extensions.records import EXT, kl_record, summarize_kl, validate_kl_records

ARMS = ("S_s42", "T_s42", "H_s42", "KL005", "KL020", "KL050", "HN_M", "HN_F", "HN_C")
OUT = EXT / "results" / "kl_full_test"


def inputs(items, paths, batch_size):
    source = read(CONFIG / "sources.json")["model"]
    data_sha = sha(DATA / "test.jsonl")
    if (data_sha != read(ROOT / "checks/test_data.json")["sha256"]
            or [r["id"] for r in items] != [f"test:{i:05d}" for i in range(3080)]
            or Counter(r["label_id"] for r in items) != {k: 40 for k in range(77)}):
        raise ValueError("Expected the unchanged 3080-item, 77-class official test split")
    files = [CONFIG / "experiment.json", CONFIG / "sources.json", DATA / "mapping.json",
             DATA / "tokens.json", MODEL / "model.safetensors", MODEL / "config.json",
             MODEL / "tokenizer.json", MODEL / "tokenizer_config.json",
             ROOT / "src/training.py", ROOT / "src/model.py", ROOT / "src/data.py",
             EXT / "losses.py", EXT / "records.py", EXT / "eval.py", Path(__file__).resolve()]
    for arm, path in paths.items():
        train = read(path.parent / "training.json")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            f = path / name
            if sha(f) != train["files"][f.relative_to(ROOT).as_posix()]:
                raise ValueError(f"changed adapter: {arm} {f}")
            files.append(f)
        if train["seed"] != 42 or train["n"] != 9003 or train["updates"] != 563:
            raise ValueError(f"wrong training run: {arm}")
    fingerprints = hashes(files)
    if fingerprints["assets/qwen/model.safetensors"] != source["files"]["model.safetensors"]["sha256"]:
        raise ValueError("incorrect base weights")
    return dict(arms=list(ARMS), model=source["repo"], revision=source["revision"],
                split="test", n=len(items), test_sha256=data_sha, batch_size=batch_size,
                device=device_report(), dtype="float32", tf32=False, merged=False,
                formula="sum_t KL(student || frozen base), full vocabulary, gold suffix prefixes, nats",
                files=fingerprints)


def adapter_model(base, paths):
    first = ARMS[0]
    model = PeftModel.from_pretrained(base, str(paths[first]), adapter_name=first,
                                     is_trainable=False, local_files_only=True)
    for arm in ARMS[1:]:
        model.load_adapter(str(paths[arm]), adapter_name=arm, is_trainable=False,
                           local_files_only=True)
    model.eval().requires_grad_(False)
    for arm, path in paths.items():
        original = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        active = get_peft_model_state_dict(model, adapter_name=arm, save_embedding_layers=False)
        if original.keys() != active.keys() or not all(torch.equal(active[k].cpu(), v)
                                                      for k, v in original.items()):
            raise RuntimeError(f"{arm}: loaded LoRA parameters do not match the stored adapter")
    return model


def select(model, arm):
    model.set_adapter(arm)
    model.eval().requires_grad_(False)
    if model.active_adapters != [arm] or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError(f"expected exactly one frozen active adapter: {arm}")


@torch.inference_mode()
def legacy_logits(lm, prompt, sample):
    # Independent, single-item slice from the original extension implementation.
    _, prefix, label = sample
    seq = prefix + prompt.suffixes[label][:-1]
    start = len(prefix) - 1
    ids = torch.tensor([seq], dtype=torch.long, device="cuda")
    hidden = lm.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    return lm.lm_head(hidden[:, start:start + prompt.max_new]).float()


@torch.inference_mode()
def check_parity(model, prompt, samples, bare_logits, bare_batch):
    """Validate shared-reference, adapter choice, padding and vocabulary math."""
    with model.disable_adapter():
        reference = logits_for(model, prompt, samples, "cuda")[0]
    diff = float((reference - bare_batch).abs().max())
    if diff > 1e-5:
        raise RuntimeError(f"disabled adapter differs from bare base by {diff}")
    errors = {}
    for arm in ARMS:
        select(model, arm)
        batch = logits_for(model, prompt, samples, "cuda")[0]
        estimate = token_kl_from_logits(batch, reference)
        logits = torch.cat([legacy_logits(model.get_base_model(), prompt, s) for s in samples])
        log_p = logits.double().log_softmax(-1)
        log_q = bare_logits.double().log_softmax(-1)
        expected = torch.nn.functional.kl_div(log_q, log_p, log_target=True, reduction="none").sum(-1)
        errors[arm] = (estimate.double() - expected).abs().amax(0).tolist()
        if not torch.isfinite(expected).all() or not torch.allclose(
                estimate.double(), expected, atol=5e-4, rtol=1e-4):
            raise RuntimeError(f"batched vs single-item KL check failed: {arm} {errors[arm]}")
    return dict(ids=[s[0] for s in samples], disabled_vs_bare_max_abs_logit=diff,
                max_abs_kl_errors_by_position=errors, single_reference="unbatched FP32 logits + FP64 KL",
                atol=5e-4, rtol=1e-4, passed=True)


@torch.inference_mode()
def evaluate_batch(model, prompt, samples, pending):
    with model.disable_adapter():
        reference = logits_for(model, prompt, samples, "cuda")[0]
    values = {}
    for arm in pending:
        select(model, arm)
        student = logits_for(model, prompt, samples, "cuda")[0]
        values[arm] = token_kl_from_logits(student, reference, kl_type="reverse")
    return {a: v.cpu().tolist() for a, v in values.items()}

def partial(arm):
    return OUT / f"{arm}.jsonl.working"


def target(arm):
    return OUT / f"{arm}.jsonl"


def resume_offsets(items):
    offsets = {}
    for arm in ARMS:
        p = target(arm)
        if p.exists():
            validate_kl_records(lines(p), arm, items)
            offsets[arm] = len(items)
            continue
        p = partial(arm)
        if not p.exists():
            offsets[arm] = 0
            continue
        raw = p.read_bytes()
        # Preserve a torn last write, then continue only after the last complete line.
        if raw and not raw.endswith(b"\n"):
            end = raw.rfind(b"\n") + 1
            p.with_suffix(f".torn_{time.time_ns()}").write_bytes(raw[end:])
            with p.open("r+b") as f:
                f.truncate(end)
        rows = lines(p)
        validate_kl_records(rows, arm, items, partial=True)
        offsets[arm] = len(rows)
    return offsets


def run_batches(model, prompt, samples, items, batch_size, offsets):
    begin = min(offsets.values()) // batch_size * batch_size
    initial = sum(offsets.values())
    total = len(items) * len(ARMS)
    t0 = time.monotonic()
    with ExitStack() as stack:
        handles = {a: stack.enter_context(partial(a).open("a", encoding="utf-8", newline="\n"))
                   for a in ARMS if offsets[a] < len(items)}
        for start in range(begin, len(items), batch_size):
            end = min(len(items), start + batch_size)
            pending = [a for a in ARMS if offsets[a] < end]
            values = evaluate_batch(model, prompt, samples[start:end], pending)
            for a in pending:
                h = handles[a]
                for i in range(offsets[a], end):
                    rec = kl_record(a, items[i], values[a][i - start])
                    h.write(dump(rec) + "\n")
                h.flush()
                offsets[a] = end
            done = sum(offsets.values())
            if start == begin or end % 100 < batch_size or end == len(items):
                for h in handles.values():
                    os.fsync(h.fileno())
                elapsed = time.monotonic() - t0
                announce(phase="full_kl", done=done, total=total, items=min(offsets.values()),
                         elapsed_s=round(elapsed, 1),
                         eta_s=round(elapsed * (total - done) / max(1, done - initial)),
                         peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20))
    for a in ARMS:
        if not target(a).is_file():
            validate_kl_records(lines(partial(a)), a, items)
            partial(a).replace(target(a))


def finish(items, plan):
    summaries = {}
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["arm", "n", "n_classes", "mean_total_kl", "mean_first_digit_kl",
                     "mean_second_digit_kl", "mean_bracket_kl", "p50_total_kl", "p95_total_kl"])
    for arm in ARMS:
        summary = summarize_kl(target(arm), arm, items)
        path = resolve_adapter(arm)[0] / "adapter_model.safetensors"
        summary.update(adapter_sha256=sha(path), test_sha256=plan["test_sha256"],
                       protocol_sha256=sha(OUT / "protocol.json"))
        summaries[arm] = summary
        writer.writerow([arm, summary["n"], summary["n_classes"], summary["mean_total_kl"],
                         *summary["mean_pos_kl"], summary["p50_total_kl"], summary["p95_total_kl"]])
    write(OUT / "summary.csv", buf.getvalue(), immutable=True)
    save(OUT / "summary.json", summaries, immutable=True)
    announce(phase="full_kl_complete", records=sum(v["n"] for v in summaries.values()),
             means={k: v["mean_total_kl"] for k, v in summaries.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    batch_size = args.batch_size
    if batch_size < 1:
        ap.error("batch size must be positive")
    items, _ = load_banking_split("test")
    paths = {a: resolve_adapter(a)[0] for a in ARMS}
    plan = inputs(items, paths, batch_size)
    protocol = OUT / "protocol.json"
    if protocol.exists() and read(protocol) != plan:
        raise ValueError("Run configuration or source inputs changed. Refusing to mix records.")
    offsets = resume_offsets(items)
    if not protocol.exists() and sum(offsets.values()):
        raise RuntimeError("Unbound records present")
    if min(offsets.values()) == len(items):
        for a in ARMS:
            if not target(a).exists():
                partial(a).replace(target(a))
        finish(items, plan)
        return
    prompt = Prompt()
    samples = encoded(items, prompt)
    probe_ix = [0, 3010, 3060, 3079]
    probe = [samples[i] for i in probe_ix]
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    base = base_model(device="cuda", dtype=torch.float32)
    if torch.backends.cuda.matmul.allow_tf32 or next(base.parameters()).dtype != torch.float32:
        raise RuntimeError("Expected FP32 inference without TF32")
    with torch.inference_mode():
        bare = torch.cat([legacy_logits(base, prompt, s) for s in probe])
        bare_batch = logits_for(base, prompt, probe, "cuda")[0]
    model = adapter_model(base, paths)
    check = check_parity(model, prompt, probe, bare, bare_batch)
    del bare, bare_batch
    save(protocol, plan, immutable=True)
    if not (OUT / "parity.json").is_file():
        save(OUT / "parity.json", check, immutable=True)
    announce(phase="full_kl_parity", **check, offsets=offsets)
    run_batches(model, prompt, samples, items, batch_size, offsets)
    del model, base
    cleanup()
    finish(items, plan)


if __name__ == "__main__":
    main()
