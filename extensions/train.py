"""Resumable Stage-2 trainer supporting multi-seed, KL anchoring, and hard-negative arms."""
from __future__ import annotations
import argparse
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from src.common import ROOT, DATA, CONFIG, read, lines, save, dump, sha, hashes, announce, now
from src.data import Prompt
from src.tree import Tree
from src.model import adapter_load, store_adapter, set_seed, cleanup, device_report
from src.training import encoded, logits_for, lr_for
from src.infer import synchronize
from extensions.losses import extended_loss

EXT = ROOT / "extensions"
EXT_CFG = EXT / "config.json"
EXT_DATA = EXT / "data"
EXT_INIT = EXT / "initial"
EXT_RUNS = EXT / "runs"


def init_adapter_path(seed: int) -> Path:
    if seed == 42:
        return ROOT / "initial"
    return EXT_INIT / f"seed_{seed}"


def order_data_path(seed: int) -> Path:
    if seed == 42:
        return DATA / "selected.jsonl"
    return EXT_DATA / f"selected_seed_{seed}.jsonl"


def train_arm(arm: str, micro: int | None = None, max_steps: int | None = None, tag: str | None = None):
    cfg = read(CONFIG / "experiment.json")
    ext_cfg = read(EXT_CFG)
    if arm not in ext_cfg["arms"]:
        raise ValueError(f"unknown arm: {arm}; choices={list(ext_cfg['arms'])}")
    spec = ext_cfg["arms"][arm]
    seed = spec["seed"]
    beta = spec["beta"]
    kl_lambda = spec.get("kl_lambda", 0.0)
    kl_type = spec.get("kl_type", "reverse")
    hn_mode = spec.get("hn_mode")
    hn_alpha = spec.get("hn_alpha", 0.5)
    hn_margin = spec.get("hn_margin", 1.0)
    hn_gamma = spec.get("hn_gamma", 1.0)
    eff_micro = micro or ext_cfg["micro_batch_default"]

    run_name = arm if tag is None else f"{arm}_{tag}"
    out_dir = EXT_RUNS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "training.json").exists() and max_steps is None:
        announce(phase="ext_train_skip_done", arm=run_name)
        return

    init_path = init_adapter_path(seed)
    data_path = order_data_path(seed)
    assert init_path.is_dir(), f"missing init adapter: {init_path}"
    assert data_path.is_file(), f"missing training order: {data_path}"

    rows = lines(data_path)
    prompt = Prompt()
    samples = encoded(rows, prompt)

    weight_map = None
    if hn_mode == "confusion_weight":
        w_info = read(EXT_DATA / "hn_confusion_weights.json")
        weight_map = w_info["weights"]

    eff_batch = ext_cfg["effective_batch"]
    total = math.ceil(len(samples) / eff_batch)
    stop_step = min(total, max_steps) if max_steps is not None else total

    cleanup()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model = adapter_load(init_path, trainable=True, device="cuda")
    tree = Tree(prompt.suffixes, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    init_sha = sha(init_path / "adapter_model.safetensors")
    set_seed(seed)

    ident = dict(
        arm=arm,
        run_name=run_name,
        spec=spec,
        seed=seed,
        init_sha256=init_sha,
        order_sha256=sha(data_path),
        micro_batch=eff_micro,
        effective_batch=eff_batch,
        total_updates=total,
        device=device_report(),
        ext_config_sha256=sha(EXT_CFG),
    )
    if max_steps is None:
        save(out_dir / "identity.json", ident, immutable=True)

    ckpt = out_dir / "resume.pt"
    history = []
    if ckpt.exists() and max_steps is None:
        from peft import set_peft_model_state_dict
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["identity"]["arm"] == arm and state["identity"]["init_sha256"] == init_sha
        assert state["identity"]["order_sha256"] == ident["order_sha256"]
        res = set_peft_model_state_dict(model, state["adapter"])
        if res.unexpected_keys or any("lora_" in k for k in res.missing_keys):
            raise ValueError("adapter key mismatch")
        optim.load_state_dict(state["optimizer"])
        random.setstate(state["python_rng"])
        nr = state["numpy_rng"]
        np.random.set_state((nr[0], np.asarray(nr[1], np.uint32), *nr[2:]))
        torch.set_rng_state(state["torch_cpu"])
        torch.cuda.set_rng_state(state["torch_gpu"])
        history = state["history"]
        assert state["step"] == len(history)

    log = out_dir / "updates.jsonl"
    if log.exists() and max_steps is None:
        log.replace(out_dir / f"updates_before_resume_{time.time_ns()}.jsonl")

    announce(
        phase="ext_train_start",
        arm=run_name,
        resume=len(history),
        total=stop_step,
        micro=eff_micro,
        kl_lambda=kl_lambda,
        hn_mode=hn_mode,
        device=ident["device"]["name"],
    )

    t0 = time.perf_counter()
    log_fh = log.open("w" if max_steps is not None else "x", encoding="utf-8", newline="\n")
    try:
        for rec in history:
            log_fh.write(dump(rec) + "\n")
        for k in range(len(history), stop_step):
            batch = samples[k * eff_batch : (k + 1) * eff_batch]
            step = k + 1
            lr = lr_for(step, total, cfg)
            for group in optim.param_groups:
                group["lr"] = lr
            optim.zero_grad(set_to_none=True)
            model.train()

            acc = {key: [] for key in ("loss", "base", "tree", "legal", "kl", "hn", "weight")}
            gold_ms = []

            synchronize(device)
            ts = time.perf_counter()
            for j in range(0, len(batch), eff_micro):
                part = batch[j : j + eff_micro]
                ref_z = None
                if kl_lambda > 0.0:
                    with torch.no_grad(), model.disable_adapter():
                        ref_z, _ = logits_for(model, prompt, part, device)
                z, y = logits_for(model, prompt, part, device)
                sw = None
                if weight_map is not None:
                    sw = torch.tensor([weight_map[x[0]] for x in part], dtype=torch.float32, device=device)
                loss, aux = extended_loss(
                    z, y, tree,
                    beta=beta,
                    ref_logits=ref_z,
                    kl_lambda=kl_lambda,
                    kl_type=kl_type,
                    hn_mode=hn_mode,
                    hn_alpha=hn_alpha,
                    hn_margin=hn_margin,
                    hn_gamma=hn_gamma,
                    sample_weights=sw,
                )
                (loss * (len(part) / len(batch))).backward()
                for key in acc:
                    acc[key].append(aux[key])
                gold_ms.append(aux["gold_m"])
                del z, ref_z, loss, aux

            norm = torch.nn.utils.clip_grad_norm_(trainable, cfg["max_grad_norm"], error_if_nonfinite=True)
            if step == 1:
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in trainable):
                    raise RuntimeError("missing or nonfinite LoRA gradients")
                if not norm > 0:
                    raise RuntimeError("zero gradient")
                if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                    raise RuntimeError("base model gradient")
            optim.step()
            synchronize(device)
            seconds = time.perf_counter() - ts

            rec = dict(
                step=step,
                n=len(batch),
                lr=lr,
                loss=float(torch.cat(acc["loss"]).mean().item()),
                base=float(torch.cat(acc["base"]).mean().item()),
                tree=float(torch.cat(acc["tree"]).mean().item()),
                legal=float(torch.cat(acc["legal"]).mean().item()),
                kl=float(torch.cat(acc["kl"]).mean().item()),
                hn=float(torch.cat(acc["hn"]).mean().item()),
                weight=float(torch.cat(acc["weight"]).mean().item()),
                gold_m=torch.cat(gold_ms).mean(0).tolist(),
                grad_norm=float(norm),
                seconds=seconds,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                ids=[x[0] for x in batch],
                utc=now(),
            )
            history.append(rec)
            log_fh.write(dump(rec) + "\n")
            log_fh.flush()

            if max_steps is None and (step % 50 == 0 or step == total):
                from peft import get_peft_model_state_dict
                state = dict(
                    adapter={kk: vv.detach().cpu() for kk, vv in get_peft_model_state_dict(model).items()},
                    optimizer=optim.state_dict(),
                    step=step,
                    identity=ident,
                    history=history,
                    torch_cpu=torch.get_rng_state(),
                    torch_gpu=torch.cuda.get_rng_state(),
                    python_rng=random.getstate(),
                    numpy_rng=(lambda x: [x[0], x[1].tolist(), *x[2:]])(np.random.get_state()),
                )
                tmp = ckpt.with_suffix(".writing")
                torch.save(state, tmp)
                tmp.replace(ckpt)

            if step <= 3 or step % 40 == 0 or step == stop_step:
                recent = history[-20:]
                announce(
                    phase="ext_train",
                    arm=run_name,
                    step=step,
                    total=stop_step,
                    loss=round(float(np.mean([v["loss"] for v in recent])), 4),
                    tree=round(float(np.mean([v["tree"] for v in recent])), 4),
                    kl=round(float(np.mean([v["kl"] for v in recent])), 4),
                    hn=round(float(np.mean([v["hn"] for v in recent])), 4),
                    s_per_upd=round(float(np.mean([v["seconds"] for v in recent])), 3),
                    peak_MiB=round(rec["peak_MiB"], 1),
                )
    finally:
        log_fh.close()

    elapsed = time.perf_counter() - t0
    if max_steps is None:
        assert [i for h in history for i in h["ids"]] == [r["id"] for r in rows]
        store_adapter(model, out_dir / "adapter")
        summary = dict(
            **ident,
            files=hashes([*list((out_dir / "adapter").glob("*")), log, out_dir / "identity.json"]),
            completed=now(),
            updates=len(history),
            n=sum(r["n"] for r in history),
            last_batch=history[-1]["n"],
            compute_s=sum(r["seconds"] for r in history),
            wall_s=elapsed,
            peak_MiB=max(r["peak_MiB"] for r in history),
            mean_first20_loss=float(np.mean([r["loss"] for r in history[:20]])),
            mean_last20_loss=float(np.mean([r["loss"] for r in history[-20:]])),
            mean_last20_tree=float(np.mean([r["tree"] for r in history[-20:]])),
            mean_last20_kl=float(np.mean([r["kl"] for r in history[-20:]])),
        )
        save(out_dir / "training.json", summary, immutable=True)
        announce(
            phase="ext_trained",
            arm=run_name,
            updates=len(history),
            compute_min=round(summary["compute_s"] / 60, 2),
            peak_MiB=round(summary["peak_MiB"], 1),
        )
    del model
    cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    for arm in args.arms:
        train_arm(arm, micro=args.micro, max_steps=args.max_steps, tag=args.tag)


if __name__ == "__main__":
    main()
