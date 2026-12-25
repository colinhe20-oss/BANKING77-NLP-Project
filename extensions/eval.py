"""Evaluate Stage-1 and Stage-2 adapters on BANKING77 (val/test + KL drift) and BoolQ."""
from __future__ import annotations
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.common import ROOT, DATA, CONFIG, read, lines, save, save_lines, dump, sha, announce, now
from src.data import Prompt, get_tokenizer
from src.model import adapter_load, cleanup, device_report
from src.infer import Predictor, synchronize
from src.metrics import metrics, paired
from extensions.losses import token_kl_from_logits
from extensions.records import check_boolq, kl_record, summarize_kl

EXT = ROOT / "extensions"
EXT_DATA = EXT / "data"
EXT_RUNS = EXT / "runs"


BOOLQ_HEADER = (
    "Read the passage and answer the question with Yes or No.\n"
    "Reply only with the single-digit identifier in square brackets.\n\n"
    "Options\n[1] No\n[2] Yes\n\nPassage\n"
)
ANSWER_PREFIX = "Best answer: ["


def resolve_adapter(arm: str) -> tuple[Path | None, str]:
    """Return (adapter_dir_or_None_for_base, out_dir_name)."""
    if arm == "B":
        return None, "B"
    if arm in ("S", "T", "H", "S_s42", "T_s42", "H_s42"):
        short = arm[0]
        p = ROOT / "runs" / short / "adapter"
        assert p.is_dir(), f"missing Stage-1 adapter {p}"
        return p, f"{short}_s42"
    p = EXT_RUNS / arm / "adapter"
    assert p.is_dir(), f"missing Stage-2 adapter {p}"
    return p, arm


def load_banking_split(split: str):
    if split == "validation":
        rows = lines(DATA / "validation.jsonl")
    elif split == "test":
        rows = lines(DATA / "test.jsonl")
    else:
        raise ValueError(split)
    expected = {r["id"]: r["label_id"] for r in rows}
    return rows, expected


@torch.inference_mode()
def compute_kl_drift(model, prompt, rows, device, *, arm, record_path) -> dict:
    """Measure exact per-position KL(p_theta || p_base) along gold suffix positions."""
    kls = []
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    width = prompt.max_new
    for r in rows:
        prefix = prompt.encode(r["text"])
        y = r["label_id"]
        seq = prefix + prompt.suffixes[y][:-1]
        ids = torch.tensor([seq], dtype=torch.long, device=device)
        idx = len(prefix) - 1

        h_s = lm.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        z_s = lm.lm_head(h_s[:, idx : idx + width]).float()
        with model.disable_adapter():
            h_r = lm.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
            z_r = lm.lm_head(h_r[:, idx : idx + width]).float()
        kl_pos = token_kl_from_logits(z_s, z_r, kl_type="reverse")[0].cpu().tolist()
        kls.append(kl_record(arm, r, kl_pos))
    save_lines(record_path, kls)
    return summarize_kl(record_path, arm, rows)


def eval_banking(arm: str, split: str, eval_kl: bool = True, modes: str = "GP", force: bool = False):
    adapter_path, out_name = resolve_adapter(arm)
    out_dir = EXT_RUNS / out_name / split
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not force:
        if eval_kl and adapter_path is not None and split == "test":
            old = read(summary_path).get("kl_drift", {})
            if not old.get("records") or old.get("n") != read(CONFIG / "experiment.json")["n_test"]:
                raise RuntimeError(f"{out_name}: missing full test KL records, rerun KL before reuse")
            path = ROOT / old["records"]
            if sha(path) != old["records_sha256"]:
                raise RuntimeError(f"{out_name}: KL record hash mismatch")
        announce(phase="ext_eval_skip_done", arm=out_name, split=split)
        return

    rows, expected = load_banking_split(split)
    cfg = read(CONFIG / "experiment.json")
    cleanup()
    model = adapter_load(adapter_path, trainable=False, device="cuda", dtype=torch.float32)
    prompt = Prompt()
    engine = Predictor(model, prompt, chunk=cfg["branch_chunk"])

    # Warmup
    warm_ids = set(read(DATA / "pilot_ids.json")["warmup"])
    warm = [r for r in lines(DATA / "train.jsonl") if r["id"] in warm_ids][:20]
    for mode in modes:
        for r in warm:
            engine.predict(r, mode)

    preds = {}
    table = {}
    for mode in modes:
        dest = out_dir / f"{mode}.jsonl"
        recs = []
        t0 = time.perf_counter()
        with dest.open("w", encoding="utf-8", newline="\n") as f:
            for i, r in enumerate(rows):
                rec = engine.predict(r, mode)
                rec["run_id"] = f"ext-{split}-{out_name}-{mode}"
                rec["conf_definition"] = (
                    "generated_sequence_full_vocab" if mode == "G" else "chosen_class_77way_global"
                )
                f.write(dump(rec) + "\n")
                recs.append(rec)
                if (i + 1) % 500 == 0 or i + 1 == len(rows):
                    announce(phase="ext_eval", arm=out_name, split=split, mode=mode, done=i + 1, n=len(rows))
        preds[mode] = recs
        table[mode] = metrics(recs, expected, mode)
        table[mode]["wall_s"] = time.perf_counter() - t0

    if "G" in preds and "P" in preds:
        table["pair"] = paired(preds["G"], preds["P"], expected)

    if eval_kl and adapter_path is not None:
        table["kl_drift"] = compute_kl_drift(model, prompt, rows, next(model.parameters()).device,
                                             arm=out_name, record_path=out_dir / "kl_drift.jsonl")
        announce(phase="ext_kl_drift", arm=out_name, split=split, **table["kl_drift"])
    elif adapter_path is None:
        table["kl_drift"] = dict(n=0, kl_type="reverse", mean_total_kl=0.0, mean_pos_kl=[0.0, 0.0, 0.0])

    table["arm"] = out_name
    table["split"] = split
    table["device"] = device_report()
    table["adapter_sha256"] = sha(adapter_path / "adapter_model.safetensors") if adapter_path else "base"
    table["completed"] = now()
    save(summary_path, table)
    brief = {m: dict(acc=round(table[m]["accuracy"] * 100, 2), f1=round(table[m]["macro_f1"] * 100, 2),
                     ece=round(table[m]["ece"] * 100, 2), ms=round(table[m]["latency_mean_ms"], 1),
                     valid=round(table[m]["valid_rate"] * 100, 2)) for m in modes}
    announce(phase="ext_eval_done", arm=out_name, split=split, **brief)
    del engine, model
    cleanup()


class BoolQPrompt:
    def __init__(self):
        self.tok = get_tokenizer()
        self.strings = ["1]", "2]"]
        self.suffixes = [self.tok.encode(s, add_special_tokens=False) for s in self.strings]
        assert all(len(s) == 2 for s in self.suffixes) and self.suffixes[0] != self.suffixes[1]
        assert self.suffixes[0][1] == self.suffixes[1][1] == self.tok.encode("]", add_special_tokens=False)[0]
        self.eos = read(ROOT / "assets/qwen/generation_config.json")["eos_token_id"]
        self.stop_ids = set(self.eos if isinstance(self.eos, list) else [self.eos])
        self.max_new = 2

    def render(self, passage: str, question: str) -> str:
        content = f"{BOOLQ_HEADER}{passage}\n\nQuestion\n{question}"
        return self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + ANSWER_PREFIX

    def encode(self, passage: str, question: str) -> list[int]:
        return self.tok.encode(self.render(passage, question), add_special_tokens=False)


@torch.inference_mode()
def eval_boolq(arm: str, force: bool = False):
    adapter_path, out_name = resolve_adapter(arm)
    out_dir = EXT_RUNS / out_name / "boolq"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not force:
        check_boolq(out_dir / "preds.jsonl", read(summary_path))
        announce(phase="boolq_skip_done", arm=out_name)
        return

    rows = lines(EXT_DATA / "boolq/validation_1000.jsonl")
    cleanup()
    model = adapter_load(adapter_path, trainable=False, device="cuda", dtype=torch.float32)
    bp = BoolQPrompt()
    device = next(model.parameters()).device
    digit_ids = torch.tensor([bp.suffixes[0][0], bp.suffixes[1][0]], dtype=torch.long, device=device)
    close_id = bp.suffixes[0][1]

    recs = []
    skipped = 0
    g_correct = p_correct = g_valid = 0
    g_confs = []; p_confs = []; g_ok = []; p_ok = []; lats = []

    dest = out_dir / "preds.jsonl"
    working = dest.with_suffix(".jsonl.working")
    with working.open("w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows):
            prefix = bp.encode(r["passage"], r["question"])
            if len(prefix) + 2 > 1536:
                skipped += 1
                continue
            synchronize(device)
            t0 = time.perf_counter_ns()

            # G: unmasked greedy (max 2 tokens)
            x = torch.tensor([prefix], dtype=torch.long, device=device)
            g_ids = []; g_lps = []; cache = None
            for _ in range(2):
                out = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                z = out.logits[0, -1].float()
                val, tok = z.max(0)
                lp = float((val - z.logsumexp(0)).item())
                tid = int(tok.item())
                g_ids.append(tid); g_lps.append(lp)
                if tid in bp.stop_ids or "]" in bp.tok.decode([tid], skip_special_tokens=False):
                    break
                x = tok.view(1, 1)
            raw = bp.tok.decode(g_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            g_pred = 0 if raw == "1]" else (1 if raw == "2]" else -1)
            g_conf = math.exp(sum(g_lps))

            # P: exact full-vocab scores for 1] and 2]
            pre = model(input_ids=torch.tensor([prefix], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1)
            z0 = pre.logits[0, -1].float()
            lp0 = z0.log_softmax(-1)
            scores = []
            for k in range(2):
                pre.past_key_values.crop(len(prefix))
                d_tok = digit_ids[k].view(1, 1)
                o1 = model(input_ids=d_tok, past_key_values=pre.past_key_values, use_cache=True, logits_to_keep=1)
                z1 = o1.logits[0, -1].float()
                lp1 = z1.log_softmax(-1)[close_id]
                scores.append(float((lp0[digit_ids[k]] + lp1).item()))
            sc_t = torch.tensor(scores, dtype=torch.float64)
            probs = torch.softmax(sc_t, dim=0).tolist()
            p_pred = 0 if probs[0] >= probs[1] else 1
            p_conf = probs[p_pred]

            synchronize(device)
            lat_ms = (time.perf_counter_ns() - t0) / 1e6

            y = r["label_id"]
            g_valid += int(g_pred >= 0)
            g_correct += int(g_pred == y)
            p_correct += int(p_pred == y)
            g_ok.append(int(g_pred == y)); p_ok.append(int(p_pred == y))
            g_confs.append(g_conf); p_confs.append(p_conf); lats.append(lat_ms)

            rec = dict(
                id=r["id"], label_id=y, prefix_tokens=len(prefix),
                g_pred=g_pred, g_valid=(g_pred >= 0), g_raw=raw, g_conf=g_conf,
                p_pred=p_pred, p_conf=p_conf, p_probs=probs, p_scores=scores,
                latency_ms=lat_ms,
            )
            f.write(dump(rec) + "\n")
            recs.append(rec)
            if (i + 1) % 250 == 0 or i + 1 == len(rows):
                announce(phase="boolq_eval", arm=out_name, done=i + 1, n=len(rows))

    def ece15(oks, confs):
        bins = [[] for _ in range(15)]
        for ok, c in zip(oks, confs):
            idx = 14 if c >= 1.0 else int(max(0.0, c) * 15)
            bins[idx].append(ok - c)
        return sum(abs(sum(b)) for b in bins if b) / len(oks)

    n = len(recs)
    summary = dict(
        arm=out_name,
        n=n,
        skipped_long=skipped,
        sample_sha256=sha(EXT_DATA / "boolq/validation_1000.jsonl"),
        predictions_sha256=sha(working),
        model_sha256=sha(ROOT / "assets/qwen/model.safetensors"),
        adapter_sha256=sha(adapter_path / "adapter_model.safetensors") if adapter_path else "base",
        G=dict(acc=g_correct / n, correct=g_correct, valid_rate=g_valid / n, ece=ece15(g_ok, g_confs)),
        P=dict(acc=p_correct / n, correct=p_correct, valid_rate=1.0, ece=ece15(p_ok, p_confs)),
        mean_ms=float(np.mean(lats)),
        device=device_report(),
        completed=now(),
    )
    check_boolq(working, summary, rows)
    working.replace(dest)
    save(summary_path, summary)
    announce(
        phase="boolq_done",
        arm=out_name,
        n=n,
        G_acc=round(summary["G"]["acc"] * 100, 2),
        G_valid=round(summary["G"]["valid_rate"] * 100, 2),
        P_acc=round(summary["P"]["acc"] * 100, 2),
        P_ece=round(summary["P"]["ece"] * 100, 2),
    )
    del model
    cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--splits", nargs="+", default=["validation"], choices=["validation", "test", "boolq"])
    ap.add_argument("--no-kl", action="store_true")
    ap.add_argument("--modes", default="GP")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for arm in args.arms:
        for sp in args.splits:
            if sp == "boolq":
                eval_boolq(arm, force=args.force)
            else:
                eval_banking(arm, sp, eval_kl=not args.no_kl, modes=args.modes, force=args.force)


if __name__ == "__main__":
    main()
