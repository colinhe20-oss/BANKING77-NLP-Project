"""Aggregate experiment results. Use --sync-full-kl after python -m extensions.full_kl."""
from __future__ import annotations
import argparse
import csv
import io
import numpy as np
from src.common import ROOT, DATA, read, lines, save, sha, validate_hashes, write
from extensions.records import check_boolq, summarize_kl

EXT = ROOT / "extensions"
EXT_RUNS = EXT / "runs"
EXT_RESULTS = EXT / "results"
STAGE1_ADAPTERS = ("S_s42", "T_s42", "H_s42")
STAGE1_KL = EXT_RESULTS / "stage1_kl_drift.json"


def check_test_kl(arm, drift):
    if not drift.get("records"):
        raise ValueError(f"{arm}: test KL has no per-item records. Run full_kl and analyze --sync-full-kl.")
    test_file = DATA / "test.jsonl"
    actual = summarize_kl(ROOT / drift["records"], arm, lines(test_file))
    if any(drift.get(k) != v for k, v in actual.items()):
        raise ValueError(f"{arm}: test KL summary disagrees with per-item records")
    if "test_sha256" in drift and sha(test_file) != drift["test_sha256"]:
        raise ValueError(f"{arm}: test split has changed")
    run = ROOT / "runs" / arm[0] if arm in STAGE1_ADAPTERS else EXT_RUNS / arm
    if "adapter_sha256" in drift and sha(run / "adapter/adapter_model.safetensors") != drift["adapter_sha256"]:
        raise ValueError(f"{arm}: KL was measured with another adapter")
    if "protocol" in drift and sha(ROOT / drift["protocol"]) != drift["protocol_sha256"]:
        raise ValueError(f"{arm}: KL protocol has changed")


def sync_full_kl():
    """Validate all nine sets before replacing only the test KL fields."""
    folder = EXT_RESULTS / "kl_full_test"
    path = folder / "protocol.json"
    if not (folder / "summary.json").is_file():
        raise ValueError("Full test KL is incomplete. Finish python -m extensions.full_kl before syncing.")
    plan = read(path)
    summaries = read(folder / "summary.json")
    expected = {*STAGE1_ADAPTERS, "KL005", "KL020", "KL050", "HN_M", "HN_F", "HN_C"}
    if (set(plan["arms"]) != expected or set(summaries) != expected or plan["split"] != "test"
            or plan["n"] != 3080 or plan["test_sha256"] != read(ROOT / "checks/test_data.json")["sha256"]
            or not read(folder / "parity.json")["passed"]):
        raise ValueError("Invalid full KL run or incomplete arm coverage")
    validate_hashes(plan["files"])
    updates = {STAGE1_KL: read(STAGE1_KL) if STAGE1_KL.is_file() else {}}
    for arm, summary in summaries.items():
        drift = dict(summary, protocol=path.relative_to(ROOT).as_posix(), device=plan["device"]["name"])
        if (drift["n"] != plan["n"] or drift["n_classes"] != 77 or not drift.get("adapter_sha256")
                or drift["test_sha256"] != plan["test_sha256"]
                or ROOT / drift["records"] != folder / f"{arm}.jsonl"):
            raise ValueError(f"{arm}: unexpected test data or KL file")
        check_test_kl(arm, drift)
        if arm in STAGE1_ADAPTERS:
            updates[STAGE1_KL].setdefault(arm, {})["test"] = drift
        else:
            p = EXT_RUNS / arm / "test/summary.json"
            s = read(p)
            if s["arm"] != arm or s["split"] != "test" or s["adapter_sha256"] != drift["adapter_sha256"]:
                raise ValueError(f"{arm}: incompatible classification run")
            updates[p] = dict(s, kl_drift=drift)
    for p, result in updates.items():
        if not p.is_file() or result != read(p):
            save(p, result)


def load_summary(arm: str, split: str):
    """Load summary.json from Stage-1 (seed 42) or Stage-2 extensions."""
    p_ext = EXT_RUNS / arm / split / "summary.json"
    stage1 = arm == "B" or arm in STAGE1_ADAPTERS
    if split == "boolq":
        if not p_ext.is_file():
            return None
        s = read(p_ext)
        check_boolq(p_ext.with_name("preds.jsonl"), s)
        return s

    path = ROOT / "runs" / arm[0] / split / "summary.json" if stage1 else p_ext
    if not path.is_file():
        return None
    s = read(path)
    if stage1 and arm != "B":
        # Stage-1 classification files are archived. Their KL lives separately.
        drift = read(STAGE1_KL).get(arm, {}).get(split) if STAGE1_KL.is_file() else None
        if drift is None and p_ext.is_file():
            drift = read(p_ext).get("kl_drift")
        if drift is not None:
            s["kl_drift"] = drift

    if split == "test" and arm != "B" and "kl_drift" in s:
        check_test_kl(arm, s["kl_drift"])
    return s


def paired_bootstrap(rows_a, rows_b, n_boot=10000, seed=2026):
    y = np.array([r["label_id"] for r in rows_a])
    ok_a = np.array([r["pred"] == r["label_id"] for r in rows_a], dtype=np.int8)
    ok_b = np.array([r["pred"] == r["label_id"] for r in rows_b], dtype=np.int8)
    diff = (ok_a - ok_b).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(
        delta=float(diff.mean()),
        lo=float(lo),
        hi=float(hi),
        wins=int(((ok_a == 1) & (ok_b == 0)).sum()),
        losses=int(((ok_a == 0) & (ok_b == 1)).sum()),
        ties=int((ok_a == ok_b).sum()),
    )


def load_p_jsonl(arm: str, split: str):
    if arm in ("B", "S_s42", "T_s42", "H_s42"):
        p = ROOT / "runs" / arm[0] / split / "P.jsonl"
    else:
        p = EXT_RUNS / arm / split / "P.jsonl"
    return lines(p) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sync-full-kl", action="store_true",
                    help="Check the completed full test KL run and update experiment summaries.")
    args = ap.parse_args()
    EXT_RESULTS.mkdir(parents=True, exist_ok=True)
    if args.sync_full_kl:
        sync_full_kl()

    all_arms = ["B", "S_s42", "T_s42", "H_s42",
                "S_s43", "T_s43", "H_s43",
                "S_s44", "T_s44", "H_s44",
                "KL005", "KL020", "KL050",
                "HN_M", "HN_F", "HN_C"]

    summary_rows = []
    for arm in all_arms:
        sv = load_summary(arm, "validation")
        st = load_summary(arm, "test")
        sb = load_summary(arm, "boolq")
        if sv is None and st is None:
            continue
        row = dict(arm=arm)
        for tag, s in (("val", sv), ("test", st)):
            if s is None:
                continue
            for mode in ("G", "P"):
                if mode in s:
                    row[f"{tag}_{mode}_acc"] = s[mode]["accuracy"] * 100
                    row[f"{tag}_{mode}_f1"] = s[mode]["macro_f1"] * 100
                    row[f"{tag}_{mode}_ece"] = s[mode]["ece"] * 100
                    row[f"{tag}_{mode}_valid"] = s[mode]["valid_rate"] * 100
                    row[f"{tag}_{mode}_ms"] = s[mode]["latency_mean_ms"]
            if "kl_drift" in s:
                row[f"{tag}_kl_drift"] = s["kl_drift"]["mean_total_kl"]
                row[f"{tag}_kl_n"] = s["kl_drift"]["n"]
                if "n_classes" in s["kl_drift"]:
                    row[f"{tag}_kl_classes"] = s["kl_drift"]["n_classes"]
        if sb is not None:
            row["boolq_n"] = sb["n"]
            row["boolq_G_acc"] = sb["G"]["acc"] * 100
            row["boolq_G_valid"] = sb["G"]["valid_rate"] * 100
            row["boolq_P_acc"] = sb["P"]["acc"] * 100
            row["boolq_P_ece"] = sb["P"]["ece"] * 100
        summary_rows.append(row)

    # Multi-seed aggregation
    multiseed = {}
    for base in ("S", "T", "H"):
        vals_t = [r["test_P_acc"] for r in summary_rows if r["arm"] in (f"{base}_s42", f"{base}_s43", f"{base}_s44") and "test_P_acc" in r]
        f1s_t = [r["test_P_f1"] for r in summary_rows if r["arm"] in (f"{base}_s42", f"{base}_s43", f"{base}_s44") and "test_P_f1" in r]
        eces_t = [r["test_P_ece"] for r in summary_rows if r["arm"] in (f"{base}_s42", f"{base}_s43", f"{base}_s44") and "test_P_ece" in r]
        g_accs = [r["test_G_acc"] for r in summary_rows if r["arm"] in (f"{base}_s42", f"{base}_s43", f"{base}_s44") and "test_G_acc" in r]
        if vals_t:
            multiseed[base] = dict(
                n_seeds=len(vals_t),
                test_P_acc_list=vals_t,
                test_P_acc_mean=float(np.mean(vals_t)),
                test_P_acc_std=float(np.std(vals_t, ddof=1)) if len(vals_t) > 1 else 0.0,
                test_P_f1_mean=float(np.mean(f1s_t)),
                test_P_f1_std=float(np.std(f1s_t, ddof=1)) if len(f1s_t) > 1 else 0.0,
                test_P_ece_mean=float(np.mean(eces_t)),
                test_P_ece_std=float(np.std(eces_t, ddof=1)) if len(eces_t) > 1 else 0.0,
                test_G_acc_mean=float(np.mean(g_accs)),
                test_G_acc_std=float(np.std(g_accs, ddof=1)) if len(g_accs) > 1 else 0.0,
            )

    # Paired bootstrap vs T_s42 on test
    t42_rows = load_p_jsonl("T_s42", "test")
    paired_vs_t42 = {}
    if t42_rows is not None:
        for arm in ("S_s42", "H_s42", "KL005", "KL020", "KL050", "HN_M", "HN_F", "HN_C"):
            r_arm = load_p_jsonl(arm, "test")
            if r_arm is not None:
                paired_vs_t42[arm] = paired_bootstrap(r_arm, t42_rows)

    # Hard-class (top-15 val-confused classes) accuracy comparison
    hard_eval = {}
    hw_path = EXT / "data/hn_confusion_weights.json"
    if hw_path.is_file() and t42_rows is not None:
        hard_ids = {c["label_id"] for c in read(hw_path)["hard_classes"]}
        for arm in ("S_s42", "T_s42", "H_s42", "KL005", "KL020", "KL050", "HN_M", "HN_F", "HN_C"):
            r_arm = load_p_jsonl(arm, "test")
            if r_arm is None:
                continue
            hard_ok = [x["pred"] == x["label_id"] for x in r_arm if x["label_id"] in hard_ids]
            easy_ok = [x["pred"] == x["label_id"] for x in r_arm if x["label_id"] not in hard_ids]
            hard_eval[arm] = dict(
                hard_n=len(hard_ok),
                hard_acc=float(np.mean(hard_ok)) * 100,
                easy_n=len(easy_ok),
                easy_acc=float(np.mean(easy_ok)) * 100,
            )

    out = dict(rows=summary_rows, multiseed=multiseed, paired_vs_T_s42=paired_vs_t42, hard_vs_easy=hard_eval)
    save(EXT_RESULTS / "summary.json", out)

    # Write CSV
    if summary_rows:
        keys = sorted({k for r in summary_rows for k in r})
        f = io.StringIO(newline="")
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary_rows)
        write(EXT_RESULTS / "summary.csv", "\ufeff" + f.getvalue())

    # Print quick markdown table
    print("| Arm | Val P-Acc | Test P-Acc | Test P-F1 | Test P-ECE | KL Drift | BoolQ P-Acc | BoolQ G-Valid |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        fmt = lambda k, d=2: f"{r[k]:.{d}f}" if k in r else "—"
        print(
            f"| {r['arm']} | {fmt('val_P_acc')} | {fmt('test_P_acc')} | {fmt('test_P_f1')} | "
            f"{fmt('test_P_ece')} | {fmt('test_kl_drift', 3)} | {fmt('boolq_P_acc')} | {fmt('boolq_G_valid')} |"
        )
    if multiseed:
        print("\nMulti-seed summary (Test P):")
        for k, v in multiseed.items():
            print(f"  {k} (n={v['n_seeds']}): Acc = {v['test_P_acc_mean']:.2f} ± {v['test_P_acc_std']:.2f}%, "
                  f"F1 = {v['test_P_f1_mean']:.2f} ± {v['test_P_f1_std']:.2f}%, "
                  f"ECE = {v['test_P_ece_mean']:.2f} ± {v['test_P_ece_std']:.2f}%")


if __name__ == "__main__":
    main()
