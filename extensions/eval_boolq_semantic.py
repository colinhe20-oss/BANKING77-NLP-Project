"""Semantic BoolQ evaluator using natural Yes/No tokens (and balanced AUROC/F1) to avoid [1]/[2] digit bias."""
from __future__ import annotations
import argparse
import math
import time
import numpy as np
import torch
from src.common import ROOT, read, lines, save, dump, announce, now
from src.data import get_tokenizer
from src.model import adapter_load, cleanup, device_report
from src.infer import synchronize
from extensions.eval import resolve_adapter

EXT = ROOT / "extensions"
EXT_DATA = EXT / "data"
EXT_RUNS = EXT / "runs"


def make_prompt(tok, passage: str, question: str) -> str:
    content = (
        "Read the passage and answer the question strictly with Yes or No.\n\n"
        f"Passage:\n{passage}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    return tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ) + " "


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact rank-based Mann-Whitney U
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Handle ties conservatively via average rank
    uniq, inv, cnt = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(cnt > 1):
        sum_r = np.bincount(inv, weights=ranks)
        ranks = (sum_r / cnt)[inv]
    u = ranks[y_true == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def macro_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in (0, 1):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else (2 * tp / denom))
    return float(np.mean(f1s))


@torch.inference_mode()
def eval_arm_semantic(arm: str, force: bool = False):
    adapter_path, out_name = resolve_adapter(arm)
    out_dir = EXT_RUNS / out_name / "boolq_sem"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not force:
        announce(phase="boolq_sem_skip", arm=out_name)
        return

    rows = lines(EXT_DATA / "boolq/validation_1000.jsonl")
    tok = get_tokenizer()
    yes_ids = tok.encode("Yes", add_special_tokens=False)
    no_ids = tok.encode("No", add_special_tokens=False)
    assert len(yes_ids) == 1 and len(no_ids) == 1, (yes_ids, no_ids)
    yes_id, no_id = yes_ids[0], no_ids[0]
    # Also check leading-space variants in case template ends without space
    yes_sp = tok.encode(" Yes", add_special_tokens=False)
    no_sp = tok.encode(" No", add_special_tokens=False)

    cleanup()
    model = adapter_load(adapter_path, trainable=False, device="cuda", dtype=torch.float32)
    device = next(model.parameters()).device

    ys = []; preds = []; p_yes_list = []; mass_list = []; g_ok = []; g_valid = []
    with (out_dir / "preds.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows):
            text = make_prompt(tok, r["passage"], r["question"]).rstrip(" ")
            ids = tok.encode(text, add_special_tokens=False)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, use_cache=False, logits_to_keep=1)
            z = out.logits[0, -1].float()
            lp = z.log_softmax(-1)
            # Use max/logsumexp over ("Yes", " Yes") and ("No", " No")? Use exact single-token "Yes" vs "No" first
            lp_no = float(lp[no_id].item())
            lp_yes = float(lp[yes_id].item())
            p_yes = float(torch.softmax(torch.tensor([lp_no, lp_yes], dtype=torch.float64), dim=0)[1].item())
            mass = float(math.exp(lp_no) + math.exp(lp_yes))
            pred = 1 if lp_yes >= lp_no else 0

            top_id = int(z.argmax().item())
            top_str = tok.decode([top_id], skip_special_tokens=False)
            top_clean = top_str.strip().lower()
            valid = top_clean in ("yes", "no")
            g_pred = 1 if top_clean == "yes" else (0 if top_clean == "no" else -1)

            y = r["label_id"]
            ys.append(y); preds.append(pred); p_yes_list.append(p_yes); mass_list.append(mass)
            g_ok.append(int(g_pred == y)); g_valid.append(int(valid))
            f.write(dump(dict(
                id=r["id"], label_id=y, pred=pred, p_yes=p_yes, yes_no_mass=mass,
                top_str=top_str, g_pred=g_pred, g_valid=valid, lp_yes=lp_yes, lp_no=lp_no,
            )) + "\n")

    y_arr = np.array(ys)
    p_arr = np.array(preds)
    s_arr = np.array(p_yes_list)
    summary = dict(
        arm=out_name,
        n=len(ys),
        yes_id=yes_id,
        no_id=no_id,
        acc=float(np.mean(p_arr == y_arr)),
        macro_f1=macro_f1_binary(y_arr, p_arr),
        auroc=auroc(y_arr, s_arr),
        pred_yes_rate=float(np.mean(p_arr == 1)),
        mean_yes_no_mass=float(np.mean(mass_list)),
        greedy_valid_rate=float(np.mean(g_valid)),
        greedy_acc=float(np.mean(g_ok)),
        completed=now(),
        device=device_report(),
    )
    save(summary_path, summary)
    announce(
        phase="boolq_sem_done",
        arm=out_name,
        acc=round(summary["acc"] * 100, 2),
        f1=round(summary["macro_f1"] * 100, 2),
        auroc=round(summary["auroc"] * 100, 2),
        yes_rate=round(summary["pred_yes_rate"] * 100, 1),
        yn_mass=round(summary["mean_yes_no_mass"] * 100, 2),
        g_valid=round(summary["greedy_valid_rate"] * 100, 2),
    )
    del model
    cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for arm in args.arms:
        eval_arm_semantic(arm, force=args.force)


if __name__ == "__main__":
    main()
