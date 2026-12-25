"""Extended tree-factorized losses: KL anchoring and hard-negative training."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def extended_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tree,
    beta: float = 0.0,
    ref_logits: torch.Tensor | None = None,
    kl_lambda: float = 0.0,
    kl_type: str = "reverse",
    hn_mode: str | None = None,
    hn_alpha: float = 0.5,
    hn_margin: float = 1.0,
    hn_gamma: float = 1.0,
    sample_weights: torch.Tensor | None = None,
):
    """Return (scalar_loss, aux_dict_of_per_example_detached_tensors).

    All base terms follow src.tree.Tree.loss exactly (SUM over supervised
    suffix positions, MEAN over batch examples).
    """
    z = logits.float()
    nodes = tree.nodes[labels]
    targets = tree.target[labels]
    legal_ids = tree.legal[nodes]
    valid = tree.valid[nodes]

    if z.shape[:2] != targets.shape or not (0.0 <= beta <= 1.0):
        raise ValueError("bad shape or beta")

    subset = z.gather(-1, legal_ids).masked_fill(~valid, float("-inf"))
    a = subset.logsumexp(-1)
    gold = z.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    b = (z.detach() if beta == 0.0 else z).logsumexp(-1)

    tree_loss = (a - gold).sum(-1)      # [B]
    legal_loss = (b - a).sum(-1)        # [B]

    if beta == 1.0:
        base_obj = F.cross_entropy(
            z.flatten(0, 1), targets.flatten(), reduction="none"
        ).view_as(gold).sum(-1)
    elif beta == 0.0:
        base_obj = tree_loss
    else:
        base_obj = tree_loss + beta * legal_loss

    obj = base_obj
    kl_loss = torch.zeros_like(tree_loss)
    hn_term = torch.zeros_like(tree_loss)
    weight_vec = torch.ones_like(tree_loss)

    # 1. Exact token-level KL divergence to frozen reference model B
    if ref_logits is not None:
        log_p = F.log_softmax(z, dim=-1)
        log_q = F.log_softmax(ref_logits.float().detach(), dim=-1)
        if kl_type == "reverse":
            kl_t = (log_p.exp() * (log_p - log_q)).sum(-1)
        elif kl_type == "forward":
            kl_t = (log_q.exp() * (log_q - log_p)).sum(-1)
        else:
            raise ValueError(f"unknown kl_type: {kl_type}")
        kl_loss = kl_t.sum(-1)
        if kl_lambda > 0.0:
            obj = obj + kl_lambda * kl_loss

    # 2. Hard-negative / confusion-aware terms
    if hn_mode is None:
        pass
    elif hn_mode == "soft_margin":
        neg_mask = valid & (legal_ids != targets.unsqueeze(-1))
        has_neg = neg_mask.any(-1)
        neg_subset = subset.masked_fill(~neg_mask, float("-inf"))
        hardest_raw = neg_subset.max(-1).values
        safe_neg = torch.where(has_neg, hardest_raw, gold.detach())
        margin_t = torch.where(
            has_neg,
            F.softplus(safe_neg - gold + hn_margin),
            torch.zeros_like(gold),
        )
        hn_term = margin_t.sum(-1)
        obj = obj + hn_alpha * hn_term
    elif hn_mode == "focal":
        p_tree = (-tree_loss.detach()).exp().clamp(0.0, 1.0)
        weight_vec = (1.0 - p_tree).pow(hn_gamma)
        obj = weight_vec * obj
        hn_term = weight_vec.detach()
    elif hn_mode == "confusion_weight":
        if sample_weights is None:
            raise ValueError("confusion_weight requires sample_weights")
        weight_vec = sample_weights.to(device=z.device, dtype=torch.float32)
        obj = weight_vec * obj
        hn_term = weight_vec.detach()
    else:
        raise ValueError(f"unknown hn_mode: {hn_mode}")

    gold_m = (a - b).detach().exp()  # [B, W]
    aux = dict(
        loss=obj.detach(),
        base=base_obj.detach(),
        tree=tree_loss.detach(),
        legal=legal_loss.detach(),
        kl=kl_loss.detach(),
        hn=hn_term.detach(),
        weight=weight_vec.detach(),
        gold_m=gold_m,
    )
    return obj.mean(), aux


def token_kl_from_logits(
    logits: torch.Tensor, ref_logits: torch.Tensor, kl_type: str = "reverse"
) -> torch.Tensor:
    """Compute per-position exact KL between student and frozen base logits."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    log_q = F.log_softmax(ref_logits.float(), dim=-1)
    if kl_type == "reverse":
        return (log_p.exp() * (log_p - log_q)).sum(-1)
    elif kl_type == "forward":
        return (log_q.exp() * (log_q - log_p)).sum(-1)
    raise ValueError(f"unknown kl_type: {kl_type}")
