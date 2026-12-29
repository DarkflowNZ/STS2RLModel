from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

from spire.model import Block, _group_char_ids


def _ref_block_forward(blk: Block, x: torch.Tensor, mask: torch.Tensor, cond: torch.Tensor,
                       char_id: torch.Tensor) -> torch.Tensor:
    B, T, d = x.shape
    s1, b1, s2, b2 = blk.film(cond).unsqueeze(1).chunk(4, dim=-1)
    h = blk.ln1(x) * (1 + s1) + b1
    q, k, v = blk.qkv(h).view(B, T, 3, blk.h, d // blk.h).permute(2, 0, 3, 1, 4)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + blk.proj(a.transpose(1, 2).reshape(B, T, d))
    h = blk.ln2(x) * (1 + s2) + b2
    out = x + blk.ff2(F.gelu(blk.ff1(h), approximate="tanh"))
    if B == 0:
        return out
    w1 = blk.exp_w1[char_id]
    eb1 = blk.exp_b1[char_id].unsqueeze(1)
    w2 = blk.exp_w2[char_id]
    eb2 = blk.exp_b2[char_id].unsqueeze(1)
    eh = torch.bmm(h, w1)
    e = F.gelu(eh + eb1.to(eh.dtype), approximate="tanh")
    eo = torch.bmm(e, w2)
    return out + eo + eb2.to(eo.dtype)


def _make_block(d: int = 32, n_heads: int = 4, d_ff: int = 64, d_cond: int = 16,
                n_experts: int = 8, expert_ff: int = 48, dtype: torch.dtype = torch.float32) -> Block:
    torch.manual_seed(42)
    blk = Block(d, n_heads, d_ff, d_cond, char_experts=n_experts, char_expert_ff=expert_ff)
    with torch.no_grad():
        torch.nn.init.normal_(blk.exp_w1, std=0.1)
        torch.nn.init.normal_(blk.exp_b1, std=0.05)
        torch.nn.init.normal_(blk.exp_w2, std=0.1)
        torch.nn.init.normal_(blk.exp_b2, std=0.05)
    return blk.to(dtype=dtype)


@pytest.mark.parametrize("char_ids", [
    [5, 0, 5, 2, 0, 7],
    [3, 3, 3, 3],
    [4],
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("precompute_group", [False, True])
def test_char_experts_grouped_gemm_parity(char_ids: list[int], dtype: torch.dtype, precompute_group: bool) -> None:
    d, T, d_cond, n_experts, expert_ff = 32, 12, 16, 8, 48
    B = len(char_ids)
    blk_grp = _make_block(d=d, d_cond=d_cond, n_experts=n_experts, expert_ff=expert_ff, dtype=dtype)
    blk_ref = copy.deepcopy(blk_grp)

    g = torch.Generator().manual_seed(101 + B)
    x_base = torch.randn(B, T, d, generator=g).to(dtype=dtype)
    cond = torch.randn(B, d_cond, generator=g).to(dtype=dtype)
    mask = torch.ones(B, 1, 1, T, dtype=torch.bool)
    mask[:, 0, 0, -1] = False
    cid = torch.tensor(char_ids, dtype=torch.long)
    grad_out = torch.randn(B, T, d, generator=g).to(dtype=dtype)

    x_grp = x_base.detach().clone().requires_grad_(True)
    x_ref = x_base.detach().clone().requires_grad_(True)

    char_group = _group_char_ids(cid, n_experts) if precompute_group else None
    out_grp = blk_grp(x_grp, mask, cond, cid, char_group)
    out_ref = _ref_block_forward(blk_ref, x_ref, mask, cond, cid)

    out_grp.backward(grad_out)
    out_ref.backward(grad_out)

    atol = 1e-5 if dtype == torch.float32 else 3e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2

    fwd_diff = (out_grp.float() - out_ref.float()).abs().max().item()
    assert torch.allclose(out_grp, out_ref, atol=atol, rtol=rtol), f"fwd max_diff={fwd_diff}"

    grad_checks = [
        ("x", x_grp.grad, x_ref.grad),
        ("exp_w1", blk_grp.exp_w1.grad, blk_ref.exp_w1.grad),
        ("exp_b1", blk_grp.exp_b1.grad, blk_ref.exp_b1.grad),
        ("exp_w2", blk_grp.exp_w2.grad, blk_ref.exp_w2.grad),
        ("exp_b2", blk_grp.exp_b2.grad, blk_ref.exp_b2.grad),
    ]
    for name, g_grp, g_ref in grad_checks:
        assert g_grp is not None and g_ref is not None, name
        diff = (g_grp.float() - g_ref.float()).abs().max().item()
        assert torch.allclose(g_grp, g_ref, atol=atol, rtol=rtol), f"{name} grad max_diff={diff}"


def test_char_experts_state_dict_keys_and_shapes() -> None:
    d, n_heads, d_ff, d_cond, n_experts, expert_ff = 32, 4, 64, 16, 8, 48
    blk = Block(d, n_heads, d_ff, d_cond, char_experts=n_experts, char_expert_ff=expert_ff)
    sd = blk.state_dict()
    expected_shapes = {
        "exp_w1": (n_experts, d, expert_ff),
        "exp_b1": (n_experts, expert_ff),
        "exp_w2": (n_experts, expert_ff, d),
        "exp_b2": (n_experts, d),
    }
    for k, shape in expected_shapes.items():
        assert k in sd, k
        assert tuple(sd[k].shape) == shape, (k, tuple(sd[k].shape), shape)
    expected_keys = {
        "qkv.weight", "qkv.bias",
        "proj.weight", "proj.bias",
        "ff1.weight", "ff1.bias",
        "ff2.weight", "ff2.bias",
        "film.weight", "film.bias",
        "exp_w1", "exp_b1", "exp_w2", "exp_b2",
    }
    assert set(sd.keys()) == expected_keys
