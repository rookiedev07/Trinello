import torch
import torch.nn.functional as F

from trinello.lossless import CompressedBF16Tensor, decompress_bf16_lossless

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _trinello_grpo_chunk_v2_kernel(
        lp_ptr, lr_ptr, tgt_ptr, old_lp_ptr, adv_ptr,
        dlogit_ptr, token_loss_ptr, token_kl_ptr,
        N, V,
        stride_p_n, stride_p_v,
        stride_r_n, stride_r_v,
        stride_d_n, stride_d_v,
        inv_N, beta_kl, clip_eps,
        USE_FULL_KL: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        if pid_n >= N:
            return
        tgt = tl.load(tgt_ptr + pid_n).to(tl.int32)
        old_lp = tl.load(old_lp_ptr + pid_n).to(tl.float32)
        adv = tl.load(adv_ptr + pid_n).to(tl.float32)

        m_p = -float("inf")
        s_p = 0.0
        m_r = -float("inf")
        s_r = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            xp = tl.load(lp_ptr + pid_n * stride_p_n + offs * stride_p_v, mask=mask, other=-float("inf")).to(tl.float32)
            xr = tl.load(lr_ptr + pid_n * stride_r_n + offs * stride_r_v, mask=mask, other=-float("inf")).to(tl.float32)
            mp_b = tl.max(xp, axis=0)
            mp_new = tl.maximum(m_p, mp_b)
            s_p = s_p * tl.exp(m_p - mp_new) + tl.sum(tl.where(mask, tl.exp(xp - mp_new), 0.0), axis=0)
            m_p = mp_new

            mr_b = tl.max(xr, axis=0)
            mr_new = tl.maximum(m_r, mr_b)
            s_r = s_r * tl.exp(m_r - mr_new) + tl.sum(tl.where(mask, tl.exp(xr - mr_new), 0.0), axis=0)
            m_r = mr_new

        lse_p = m_p + tl.log(s_p)
        lse_r = m_r + tl.log(s_r)
        xt_p = tl.load(lp_ptr + pid_n * stride_p_n + tgt * stride_p_v).to(tl.float32)
        xt_r = tl.load(lr_ptr + pid_n * stride_r_n + tgt * stride_r_v).to(tl.float32)
        logp_t = xt_p - lse_p
        logr_t = xt_r - lse_r

        raw_lr = logp_t - old_lp
        in_rb = (raw_lr > -20.0) & (raw_lr < 20.0)
        ratio = tl.exp(tl.minimum(tl.maximum(raw_lr, -20.0), 20.0))
        clipped = tl.minimum(tl.maximum(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
        s1 = ratio * adv
        s2 = clipped * adv
        use_unc = ((s1 <= s2) | ((ratio >= 1.0 - clip_eps) & (ratio <= 1.0 + clip_eps))) & in_rb
        pg_loss = -tl.minimum(s1, s2)
        d_logp_t = tl.where(use_unc, -ratio * adv, 0.0)

        if USE_FULL_KL:
            kl_sum = 0.0
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                mask = offs < V
                xp = tl.load(lp_ptr + pid_n * stride_p_n + offs * stride_p_v, mask=mask, other=-float("inf")).to(tl.float32)
                xr = tl.load(lr_ptr + pid_n * stride_r_n + offs * stride_r_v, mask=mask, other=-float("inf")).to(tl.float32)
                lpp = xp - lse_p
                lpr = xr - lse_r
                pp = tl.where(mask, tl.exp(lpp), 0.0)
                kl_sum += tl.sum(pp * (lpp - lpr), axis=0)
            kl_val = kl_sum
            tl.store(token_loss_ptr + pid_n, pg_loss + beta_kl * kl_val)
            tl.store(token_kl_ptr + pid_n, kl_val)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                mask = offs < V
                xp = tl.load(lp_ptr + pid_n * stride_p_n + offs * stride_p_v, mask=mask, other=-float("inf")).to(tl.float32)
                xr = tl.load(lr_ptr + pid_n * stride_r_n + offs * stride_r_v, mask=mask, other=-float("inf")).to(tl.float32)
                lpp = xp - lse_p
                lpr = xr - lse_r
                pp = tl.where(mask, tl.exp(lpp), 0.0)
                is_t = (offs == tgt).to(tl.float32)
                dl = (d_logp_t * (is_t - pp) + beta_kl * pp * ((lpp - lpr) - kl_val)) * inv_N
                tl.store(dlogit_ptr + pid_n * stride_d_n + offs * stride_d_v, dl, mask=mask)
        else:
            raw_d = logr_t - logp_t
            in_kb = (raw_d > -20.0) & (raw_d < 20.0)
            diff_rl = tl.minimum(tl.maximum(raw_d, -20.0), 20.0)
            exp_rl = tl.exp(diff_rl)
            kl_val = exp_rl - diff_rl - 1.0
            d_kl_t = tl.where(in_kb, beta_kl * (1.0 - exp_rl), 0.0)
            tl.store(token_loss_ptr + pid_n, pg_loss + beta_kl * kl_val)
            tl.store(token_kl_ptr + pid_n, kl_val)
            d_tot_t = (d_logp_t + d_kl_t) * inv_N
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                mask = offs < V
                xp = tl.load(lp_ptr + pid_n * stride_p_n + offs * stride_p_v, mask=mask, other=-float("inf")).to(tl.float32)
                pp = tl.where(mask, tl.exp(xp - lse_p), 0.0)
                is_t = (offs == tgt).to(tl.float32)
                dl = d_tot_t * (is_t - pp)
                tl.store(dlogit_ptr + pid_n * stride_d_n + offs * stride_d_v, dl, mask=mask)


def naive_grpo_kl_loss(
    h_pol: torch.Tensor,
    w_pol: torch.Tensor,
    h_ref: torch.Tensor,
    w_ref: torch.Tensor,
    targets: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    beta_kl: float = 0.04,
    clip_eps: float = 0.2,
    full_kl: bool = False,
):
    logits_p = F.linear(h_pol, w_pol).float()
    with torch.no_grad():
        logits_r = F.linear(h_ref, w_ref).float()
    lp_all = F.log_softmax(logits_p, dim=-1)
    lr_all = F.log_softmax(logits_r, dim=-1)
    idx = targets.unsqueeze(-1)
    logp_t = lp_all.gather(-1, idx).squeeze(-1)
    logr_t = lr_all.gather(-1, idx).squeeze(-1)
    ratio = torch.exp((logp_t - old_logps.float()).clamp(-20.0, 20.0))
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * advantages.float(), clipped * advantages.float())
    if full_kl:
        kl = (lp_all.exp() * (lp_all - lr_all)).sum(dim=-1)
    else:
        diff = (logr_t - logp_t).clamp(-20.0, 20.0)
        kl = torch.exp(diff) - diff - 1.0
    return (pg_loss + beta_kl * kl).mean(), kl.mean().detach()


class _TrinelloGRPOV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_pol: torch.Tensor,
        w_pol: torch.Tensor,
        h_ref: torch.Tensor,
        w_ref: torch.Tensor,
        targets: torch.Tensor,
        old_logps: torch.Tensor,
        advantages: torch.Tensor,
        beta_kl: float,
        clip_eps: float,
        full_kl: bool,
        chunk_tokens: int,
        use_triton: bool,
    ):
        N, D = h_pol.shape
        V = w_pol.shape[0]
        inv_N = 1.0 / float(N)
        dH = torch.empty_like(h_pol)
        dW = torch.zeros(w_pol.shape, device=w_pol.device, dtype=torch.float32)
        tot_loss = torch.zeros((), device=h_pol.device, dtype=torch.float32)
        tot_kl = torch.zeros((), device=h_pol.device, dtype=torch.float32)
        triton_ok = use_triton and HAS_TRITON and h_pol.is_cuda

        cn_max = min(N, chunk_tokens)
        dlogits_buf = torch.empty((cn_max, V), device=h_pol.device, dtype=h_pol.dtype) if triton_ok else None

        for s in range(0, N, chunk_tokens):
            e = min(N, s + chunk_tokens)
            cn = e - s
            hp_c = h_pol[s:e]
            hr_c = h_ref[s:e]
            tg_c = targets[s:e].contiguous()
            ol_c = old_logps[s:e].float().contiguous()
            av_c = advantages[s:e].float().contiguous()

            lp_c = F.linear(hp_c, w_pol).contiguous()
            lr_c = F.linear(hr_c, w_ref).contiguous()

            if triton_ok:
                dl_c = dlogits_buf[:cn]
                t_loss = torch.empty(cn, device=h_pol.device, dtype=torch.float32)
                t_kl = torch.empty(cn, device=h_pol.device, dtype=torch.float32)
                block_v = 4096 if V >= 4096 else (1024 if V >= 1024 else 256)
                _trinello_grpo_chunk_v2_kernel[(cn,)](
                    lp_c, lr_c, tg_c, ol_c, av_c,
                    dl_c, t_loss, t_kl,
                    cn, V,
                    lp_c.stride(0), lp_c.stride(1),
                    lr_c.stride(0), lr_c.stride(1),
                    dl_c.stride(0), dl_c.stride(1),
                    inv_N, float(beta_kl), float(clip_eps),
                    USE_FULL_KL=full_kl,
                    BLOCK_V=block_v,
                    num_warps=8,
                )
                tot_loss += t_loss.sum() * inv_N
                tot_kl += t_kl.sum() * inv_N
                dl_cast = dl_c
            else:
                lpf = lp_c.float()
                lrf = lr_c.float()
                lse_p = torch.logsumexp(lpf, dim=-1, keepdim=True)
                lse_r = torch.logsumexp(lrf, dim=-1, keepdim=True)
                logp_all = lpf - lse_p
                logr_all = lrf - lse_r
                p_all = torch.exp(logp_all)
                logp_t = logp_all.gather(-1, tg_c.unsqueeze(-1)).squeeze(-1)
                logr_t = logr_all.gather(-1, tg_c.unsqueeze(-1)).squeeze(-1)

                raw_lr = logp_t - ol_c
                in_rb = (raw_lr > -20.0) & (raw_lr < 20.0)
                ratio = torch.exp(raw_lr.clamp(-20.0, 20.0))
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                s1 = ratio * av_c
                s2 = clipped * av_c
                pg_loss = -torch.minimum(s1, s2)
                use_unc = ((s1 <= s2) | ((ratio >= 1.0 - clip_eps) & (ratio <= 1.0 + clip_eps))) & in_rb
                d_logp_t = torch.where(use_unc, -ratio * av_c, torch.zeros_like(av_c))

                if full_kl:
                    kl_c = (p_all * (logp_all - logr_all)).sum(dim=-1)
                    dlogits = -d_logp_t.unsqueeze(-1) * p_all
                    dlogits.scatter_add_(-1, tg_c.unsqueeze(-1), d_logp_t.unsqueeze(-1))
                    dlogits = dlogits + beta_kl * p_all * ((logp_all - logr_all) - kl_c.unsqueeze(-1))
                    dlogits.mul_(inv_N)
                else:
                    raw_d = logr_t - logp_t
                    in_kb = (raw_d > -20.0) & (raw_d < 20.0)
                    diff = raw_d.clamp(-20.0, 20.0)
                    exp_d = torch.exp(diff)
                    kl_c = exp_d - diff - 1.0
                    d_kl_t = torch.where(in_kb, beta_kl * (1.0 - exp_d), torch.zeros_like(exp_d))
                    d_tot_t = (d_logp_t + d_kl_t) * inv_N
                    dlogits = -d_tot_t.unsqueeze(-1) * p_all
                    dlogits.scatter_add_(-1, tg_c.unsqueeze(-1), d_tot_t.unsqueeze(-1))

                tot_loss += (pg_loss + beta_kl * kl_c).sum() * inv_N
                tot_kl += kl_c.sum() * inv_N
                dl_cast = dlogits.to(h_pol.dtype)

            dH[s:e] = torch.matmul(dl_cast, w_pol)
            dW.add_(torch.matmul(dl_cast.t(), hp_c).float())

        ctx.save_for_backward(dH, dW.to(w_pol.dtype))
        return tot_loss, tot_kl

    @staticmethod
    def backward(ctx, grad_loss, grad_kl):
        dH, dW = ctx.saved_tensors
        g = grad_loss.to(dH.dtype)
        return dH * g, dW * g, None, None, None, None, None, None, None, None, None, None


def trinello_fused_grpo_kl_loss(
    h_pol: torch.Tensor,
    w_pol: torch.Tensor,
    h_ref: torch.Tensor,
    w_ref: torch.Tensor | CompressedBF16Tensor,
    targets: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    beta_kl: float = 0.04,
    clip_eps: float = 0.2,
    full_kl: bool = False,
    chunk_tokens: int = 1024,
    use_triton: bool = True,
):
    w_ref_mat = decompress_bf16_lossless(w_ref, use_triton=use_triton).to(h_ref.dtype) if isinstance(w_ref, CompressedBF16Tensor) else w_ref.to(h_ref.dtype)
    return _TrinelloGRPOV2Fn.apply(
        h_pol,
        w_pol,
        h_ref,
        w_ref_mat,
        targets,
        old_logps,
        advantages,
        beta_kl,
        clip_eps,
        full_kl,
        chunk_tokens,
        use_triton,
    )
