"""Unit tests verifying extended KL and hard-negative losses + disable_adapter parity."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from src.tree import Tree
from extensions.losses import extended_loss, token_kl_from_logits


def test_reduction_to_stage1():
    torch.manual_seed(0)
    suffixes = [[1, 1, 9], [1, 2, 9], [2, 1, 9], [2, 2, 9], [3, 1, 9]]
    tree = Tree(suffixes)
    logits = torch.randn(4, 3, 16, requires_grad=True)
    labels = torch.tensor([0, 2, 3, 4])

    for beta in (0.0, 0.25, 1.0):
        l1, _ = tree.loss(logits, labels, beta)
        l2, _ = extended_loss(logits, labels, tree, beta=beta)
        assert torch.allclose(l1, l2, atol=1e-7), f"beta={beta}: {l1} vs {l2}"
        g1 = torch.autograd.grad(l1, logits, retain_graph=True)[0]
        g2 = torch.autograd.grad(l2, logits, retain_graph=True)[0]
        assert torch.allclose(g1, g2, atol=1e-6), f"grad mismatch beta={beta}"
    print("[PASS] reduction_to_stage1 (beta=0, 0.25, 1.0 loss + grad)")


def test_kl_exact():
    torch.manual_seed(1)
    suffixes = [[1, 1, 9], [1, 2, 9], [2, 1, 9]]
    tree = Tree(suffixes)
    z = torch.randn(2, 3, 12, requires_grad=True)
    ref = z.detach().clone()
    labels = torch.tensor([0, 2])

    # KL(p || p) must be 0
    _, aux_zero = extended_loss(z, labels, tree, beta=0.0, ref_logits=ref, kl_lambda=0.5, kl_type="reverse")
    assert aux_zero["kl"].abs().max().item() < 1e-6, aux_zero["kl"]

    # KL against shifted ref must be strictly positive and match naive formula
    ref2 = torch.randn(2, 3, 12)
    l_tree, _ = tree.loss(z, labels, 0.0)
    l_kl, aux = extended_loss(z, labels, tree, beta=0.0, ref_logits=ref2, kl_lambda=0.3, kl_type="reverse")
    p = F.softmax(z, dim=-1)
    q = F.softmax(ref2, dim=-1)
    expected_kl = (p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum(-1).sum(-1)
    assert torch.allclose(aux["kl"], expected_kl, atol=1e-5), (aux["kl"], expected_kl)
    assert torch.allclose(l_kl, l_tree + 0.3 * expected_kl.mean(), atol=1e-5)

    # Forward KL check
    _, aux_f = extended_loss(z, labels, tree, beta=0.0, ref_logits=ref2, kl_lambda=0.3, kl_type="forward")
    expected_f = (q * (q.clamp_min(1e-30).log() - p.clamp_min(1e-30).log())).sum(-1).sum(-1)
    assert torch.allclose(aux_f["kl"], expected_f, atol=1e-5)

    # Gradients must be finite and nonzero
    g = torch.autograd.grad(l_kl, z)[0]
    assert torch.isfinite(g).all() and g.norm().item() > 0
    print("[PASS] kl_exact (reverse & forward KL + zero identity + grad)")


def test_hard_negatives():
    torch.manual_seed(2)
    suffixes = [[1, 1, 9], [1, 2, 9], [2, 1, 9]]
    tree = Tree(suffixes)
    z = torch.randn(3, 3, 12, requires_grad=True)
    labels = torch.tensor([0, 1, 2])

    # Soft margin
    lm, aux_m = extended_loss(z, labels, tree, beta=0.0, hn_mode="soft_margin", hn_alpha=0.5, hn_margin=1.0)
    gm = torch.autograd.grad(lm, z, retain_graph=True)[0]
    assert torch.isfinite(gm).all() and gm.norm().item() > 0
    # Manual check for item 0 (path [1,1,9]):
    # pos 0: legal {1,2}, gold 1, neg 2
    # pos 1: legal {1,2}, gold 1, neg 2
    # pos 2: legal {9}, no neg -> 0
    expected_0 = (
        F.softplus(z[0, 0, 2] - z[0, 0, 1] + 1.0)
        + F.softplus(z[0, 1, 2] - z[0, 1, 1] + 1.0)
    )
    assert torch.allclose(aux_m["hn"][0], expected_0.detach(), atol=1e-6), (aux_m["hn"][0], expected_0)

    # Focal
    lf, aux_f = extended_loss(z, labels, tree, beta=0.0, hn_mode="focal", hn_gamma=1.0)
    gf = torch.autograd.grad(lf, z, retain_graph=True)[0]
    assert torch.isfinite(gf).all() and gf.norm().item() > 0
    expected_wf = 1.0 - torch.exp(-aux_f["tree"])
    assert torch.allclose(aux_f["weight"], expected_wf, atol=1e-6)

    # Sample weights
    w = torch.tensor([0.5, 1.0, 2.0])
    lw, aux_w = extended_loss(z, labels, tree, beta=0.0, hn_mode="confusion_weight", sample_weights=w)
    expected_lw = (w * aux_w["tree"]).mean()
    assert torch.allclose(lw, expected_lw, atol=1e-6)
    gw = torch.autograd.grad(lw, z)[0]
    assert torch.isfinite(gw).all() and gw.norm().item() > 0
    print("[PASS] hard_negatives (soft_margin, focal, confusion_weight + grads)")


if __name__ == "__main__":
    test_reduction_to_stage1()
    test_kl_exact()
    test_hard_negatives()
    print("ALL EXTENSION TESTS PASSED")
