import torch
import torch.nn as nn
import torch.nn.functional as F

import trinello


def test_superkernel1_rmsnorm_and_rope_exact_parity():
    torch.manual_seed(1)
    x = torch.randn(4, 16, 64, requires_grad=True)
    w = torch.randn(64, requires_grad=True)
    y_ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * w.float()
    go = torch.randn_like(y_ref)
    gx1, gw1 = torch.autograd.grad((y_ref * go).sum(), (x, w))

    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    y_tri = trinello.trinello_rmsnorm(x2, w2, 1e-6)
    gx2, gw2 = torch.autograd.grad((y_tri * go).sum(), (x2, w2))
    assert (y_ref - y_tri).abs().max().item() < 1e-6
    assert (gx1 - gx2).abs().max().item() < 1e-5
    assert (gw1 - gw2).abs().max().item() < 1e-5

    q = torch.randn(2, 4, 12, 32, requires_grad=True)
    k = torch.randn(2, 2, 12, 32, requires_grad=True)
    ang = torch.randn(2, 12, 16)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
    def _rot_half(t):
        h = t.shape[-1] // 2
        return torch.cat([-t[..., h:], t[..., :h]], dim=-1)
    qr = q * cos.unsqueeze(1) + _rot_half(q) * sin.unsqueeze(1)
    kr = k * cos.unsqueeze(1) + _rot_half(k) * sin.unsqueeze(1)
    gq, gk = torch.randn_like(qr), torch.randn_like(kr)
    dq1, dk1 = torch.autograd.grad((qr * gq).sum() + (kr * gk).sum(), (q, k))

    q2, k2 = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
    qt, kt = trinello.trinello_apply_rotary_pos_emb(q2, k2, cos, sin)
    dq2, dk2 = torch.autograd.grad((qt * gq).sum() + (kt * gk).sum(), (q2, k2))
    assert (qr - qt).abs().max().item() < 1e-6
    assert (kr - kt).abs().max().item() < 1e-6
    assert (dq1 - dq2).abs().max().item() < 1e-6
    assert (dk1 - dk2).abs().max().item() < 1e-6


def test_superkernel3_swiglu_exact_parity():
    torch.manual_seed(2)
    g = torch.randn(8, 32, 128, requires_grad=True)
    u = torch.randn(8, 32, 128, requires_grad=True)
    y_ref = F.silu(g) * u
    go = torch.randn_like(y_ref)
    dg1, du1 = torch.autograd.grad((y_ref * go).sum(), (g, u))

    g2, u2 = g.detach().clone().requires_grad_(True), u.detach().clone().requires_grad_(True)
    y_tri = trinello.trinello_swiglu_act(g2, u2)
    dg2, du2 = torch.autograd.grad((y_tri * go).sum(), (g2, u2))
    assert (y_ref - y_tri).abs().max().item() < 1e-6
    assert (dg1 - dg2).abs().max().item() < 1e-5
    assert (du1 - du2).abs().max().item() < 1e-5


def test_superkernel4_u32_lossless_and_grpo_v2_exact():
    torch.manual_seed(3)
    w = (torch.randn(512, 256) * 0.02).to(torch.bfloat16)
    comp = trinello.compress_bf16_lossless(w, tile_n=64)
    rec = trinello.decompress_bf16_lossless(comp, use_triton=False)
    assert torch.equal(rec.view(torch.uint16), w.view(torch.uint16))
    assert comp.savings_pct() > 26.0

    N, D, V = 96, 64, 512
    h_pol = torch.randn(N, D, requires_grad=True)
    w_pol = (torch.randn(V, D) * 0.1).requires_grad_(True)
    h_ref = torch.randn(N, D)
    w_ref = torch.randn(V, D) * 0.1
    tg = torch.randint(0, V, (N,))
    ol = -torch.rand(N) * 2.5 - 0.5
    adv = torch.randn(N)

    l1, k1 = trinello.naive_grpo_kl_loss(h_pol, w_pol, h_ref, w_ref, tg, ol, adv, full_kl=False)
    gh1, gw1 = torch.autograd.grad(l1, (h_pol, w_pol))

    h2, w2 = h_pol.detach().clone().requires_grad_(True), w_pol.detach().clone().requires_grad_(True)
    l2, k2 = trinello.trinello_fused_grpo_kl_loss(h2, w2, h_ref, w_ref, tg, ol, adv, full_kl=False, chunk_tokens=32, use_triton=False)
    gh2, gw2 = torch.autograd.grad(l2, (h2, w2))
    assert abs(float(l1.item()) - float(l2.item())) < 1e-6
    assert abs(float(k1.item()) - float(k2.item())) < 1e-6
    assert F.cosine_similarity(gh1.flatten(), gh2.flatten(), dim=0).item() > 0.999999
    assert F.cosine_similarity(gw1.flatten(), gw2.flatten(), dim=0).item() > 0.999999


class _MiniQwenRMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype) * self.weight


class _MiniQwenMLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniQwenLM(nn.Module):
    def __init__(self, v=256, d=64, h=128):
        super().__init__()
        self.emb = nn.Embedding(v, d)
        self.norm = _MiniQwenRMSNorm(d)
        self.mlp = _MiniQwenMLP(d, h)
        self.lm_head = nn.Linear(d, v, bias=False)

    def forward(self, input_ids):
        x = self.emb(input_ids)
        return x + self.mlp(self.norm(x))


def test_patch_model_and_grpo_trainer_end_to_end():
    torch.manual_seed(5)
    m = _MiniQwenLM()
    info = trinello.patch(m, rope=False)
    assert info["rmsnorm"] == 1 and info["swiglu"] == 1
    trainer = trinello.TrinelloGRPOTrainer(m, m.lm_head.weight.detach().clone(), chunk_tokens=16, compress_ref_head=True, use_triton=False)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ids = torch.randint(0, 256, (2, 17))
    with torch.no_grad():
        h_ref = m(ids)[:, :-1, :].detach()
    old_lp = -torch.rand(2, 16) * 2.0 - 0.5
    adv = torch.randn(2, 16)
    out = trainer.step(ids, h_ref, old_lp, adv, opt)
    assert abs(out["loss"]) < 1e4 and out["kl"] >= -1e-4


def test_superkernel2_deltanet_wy_parity_and_strict_causality():
    torch.manual_seed(9)
    B, L, H, K, V = 2, 48, 4, 16, 16
    q = F.normalize(torch.randn(B, L, H, K), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, L, H, K), dim=-1).requires_grad_(True)
    v = torch.randn(B, L, H, V, requires_grad=True)
    a = (torch.rand(B, L, H) * 0.4 + 0.55).requires_grad_(True)
    b = (torch.rand(B, L, H) * 0.8 + 0.1).requires_grad_(True)

    o_wy, s_wy = trinello.chunkwise_wy_gated_delta_rule(q, k, v, a, b, chunk_size=16)
    go = torch.randn_like(o_wy)
    g_wy = torch.autograd.grad((o_wy * go).sum(), (q, k, v, a, b))

    from trinello.deltanet import sequential_gated_delta_rule
    t2 = [x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b)]
    o_sq, s_sq = sequential_gated_delta_rule(*t2)
    g_sq = torch.autograd.grad((o_sq * go).sum(), t2)

    assert (o_wy - o_sq).abs().max().item() < 1e-4
    assert (s_wy - s_sq).abs().max().item() < 1e-4
    for x, y in zip(g_wy, g_sq):
        assert F.cosine_similarity(x.flatten(), y.flatten(), dim=0).item() > 0.9999

    v_pert = v.detach().clone()
    v_pert[:, 20:, :, :] += 5.0
    o_a, _ = trinello.chunkwise_wy_gated_delta_rule(q.detach(), k.detach(), v.detach(), a.detach(), b.detach(), chunk_size=16)
    o_b, _ = trinello.chunkwise_wy_gated_delta_rule(q.detach(), k.detach(), v_pert, a.detach(), b.detach(), chunk_size=16)
    assert (o_a[:, :20] - o_b[:, :20]).abs().max().item() == 0.0
