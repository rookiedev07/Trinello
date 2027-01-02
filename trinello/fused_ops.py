import torch
import torch.nn as nn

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
    def _trinello_rmsnorm_fwd_kernel(
        x_ptr, w_ptr, y_ptr, rstd_ptr,
        N, D,
        stride_xn, stride_yn,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_xn + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(ms + eps)
        tl.store(rstd_ptr + row, rstd)
        y = x * rstd * w
        tl.store(y_ptr + row * stride_yn + offs, y, mask=mask)

    @triton.jit
    def _trinello_rmsnorm_bwd_dx_kernel(
        x_ptr, w_ptr, dy_ptr, rstd_ptr, dx_ptr, dw_part_ptr,
        N, D,
        stride_xn, stride_dyn, stride_dxn, stride_dwp,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_xn + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dyn + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = x * rstd
        dw_row = dy * x_hat
        tl.store(dw_part_ptr + row * stride_dwp + offs, dw_row, mask=mask)
        wdy = w * dy
        c1 = tl.sum(wdy * x_hat, axis=0) / D
        dx = (wdy - x_hat * c1) * rstd
        tl.store(dx_ptr + row * stride_dxn + offs, dx, mask=mask)

    @triton.jit
    def _trinello_swiglu_fwd_kernel(
        g_ptr, u_ptr, o_ptr,
        numel,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < numel
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(o_ptr + offs, out, mask=mask)

    @triton.jit
    def _trinello_swiglu_bwd_kernel(
        g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr,
        numel,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < numel
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(do_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = do * silu_g
        dg = do * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dg_ptr + offs, dg, mask=mask)
        tl.store(du_ptr + offs, du, mask=mask)

    @triton.jit
    def _trinello_rope_kernel(
        x_ptr, cos_ptr, sin_ptr, out_ptr,
        B, H, L, HALF,
        stride_xb, stride_xh, stride_xl, stride_xd,
        stride_cb, stride_cl, stride_cd,
        stride_ob, stride_oh, stride_ol, stride_od,
        SIGN: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        l_idx = pid % L
        rem = pid // L
        h_idx = rem % H
        b_idx = rem // H
        if b_idx >= B:
            return
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HALF
        base_x = b_idx * stride_xb + h_idx * stride_xh + l_idx * stride_xl
        base_c = (b_idx if stride_cb > 0 else 0) * stride_cb + l_idx * stride_cl
        base_o = b_idx * stride_ob + h_idx * stride_oh + l_idx * stride_ol
        x1 = tl.load(x_ptr + base_x + offs * stride_xd, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base_x + (offs + HALF) * stride_xd, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(cos_ptr + base_c + offs * stride_cd, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + base_c + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)
        if SIGN > 0:
            o1 = x1 * c - x2 * s
            o2 = x2 * c + x1 * s
        else:
            o1 = x1 * c + x2 * s
            o2 = x2 * c - x1 * s
        tl.store(out_ptr + base_o + offs * stride_od, o1, mask=mask)
        tl.store(out_ptr + base_o + (offs + HALF) * stride_od, o2, mask=mask)


class _TrinelloRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.contiguous().view(-1, D)
        N = x2d.shape[0]
        if HAS_TRITON and x.is_cuda and D <= 16384:
            y = torch.empty_like(x2d)
            rstd = torch.empty(N, device=x.device, dtype=torch.float32)
            block_d = triton.next_power_of_2(D)
            _trinello_rmsnorm_fwd_kernel[(N,)](
                x2d, weight.contiguous(), y, rstd,
                N, D, x2d.stride(0), y.stride(0), float(eps),
                BLOCK_D=block_d,
            )
            ctx.save_for_backward(x2d, weight.contiguous(), rstd)
            ctx.use_triton = True
            ctx.block_d = block_d
            return y.view(orig_shape)
        xf = x2d.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (xf * rstd).to(x.dtype) * weight.to(x.dtype)
        ctx.save_for_backward(x2d, weight, rstd.squeeze(-1))
        ctx.use_triton = False
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        orig_shape = grad_output.shape
        D = orig_shape[-1]
        dy2d = grad_output.contiguous().view(-1, D)
        N = dy2d.shape[0]
        if ctx.use_triton and dy2d.is_cuda:
            dx = torch.empty_like(x2d)
            dw_part = torch.empty((N, D), device=x2d.device, dtype=torch.float32)
            _trinello_rmsnorm_bwd_dx_kernel[(N,)](
                x2d, weight, dy2d, rstd, dx, dw_part,
                N, D, x2d.stride(0), dy2d.stride(0), dx.stride(0), dw_part.stride(0),
                BLOCK_D=ctx.block_d,
            )
            dw = dw_part.sum(dim=0).to(weight.dtype)
            return dx.view(orig_shape), dw, None
        xf = x2d.float()
        dyf = dy2d.float()
        wf = weight.float()
        rs = rstd.unsqueeze(-1)
        x_hat = xf * rs
        dw = (dyf * x_hat).sum(dim=0).to(weight.dtype)
        wdy = wf * dyf
        c1 = (wdy * x_hat).mean(dim=-1, keepdim=True)
        dx = ((wdy - x_hat * c1) * rs).to(x2d.dtype)
        return dx.view(orig_shape), dw, None


def trinello_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _TrinelloRMSNormFn.apply(x, weight, eps)


class TrinelloRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return trinello_rmsnorm(hidden_states, self.weight, self.variance_epsilon)


class _TrinelloSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        g = gate.contiguous()
        u = up.contiguous()
        ctx.save_for_backward(g, u)
        if HAS_TRITON and g.is_cuda:
            out = torch.empty_like(g)
            numel = g.numel()
            block_n = 1024
            _trinello_swiglu_fwd_kernel[((numel + block_n - 1) // block_n,)](g, u, out, numel, BLOCK_N=block_n)
            ctx.use_triton = True
            return out
        ctx.use_triton = False
        return (torch.nn.functional.silu(g.float()) * u.float()).to(g.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g, u = ctx.saved_tensors
        do = grad_out.contiguous()
        if ctx.use_triton and do.is_cuda:
            dg = torch.empty_like(g)
            du = torch.empty_like(u)
            numel = g.numel()
            block_n = 1024
            _trinello_swiglu_bwd_kernel[((numel + block_n - 1) // block_n,)](g, u, do, dg, du, numel, BLOCK_N=block_n)
            return dg, du
        gf, uf, dof = g.float(), u.float(), do.float()
        sig = torch.sigmoid(gf)
        du = (dof * gf * sig).to(u.dtype)
        dg = (dof * uf * sig * (1.0 + gf * (1.0 - sig))).to(g.dtype)
        return dg, du


def trinello_swiglu_act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _TrinelloSwiGLUFn.apply(gate, up)


class _TrinelloRoPEFn(torch.autograd.Function):
    @staticmethod
    def _prep_cs(cos: torch.Tensor, sin: torch.Tensor, B: int, L: int, half: int):
        c = cos[..., :half].contiguous()
        s = sin[..., :half].contiguous()
        if c.dim() == 2:
            c = c.unsqueeze(0)
            s = s.unsqueeze(0)
        if c.dim() == 4:
            c = c.squeeze(1)
            s = s.squeeze(1)
        return c, s

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, Hq, L, D = q.shape
        Hk = k.shape[1]
        half = D // 2
        c, s = _TrinelloRoPEFn._prep_cs(cos, sin, B, L, half)
        ctx.save_for_backward(c, s)
        if HAS_TRITON and q.is_cuda:
            qc = q.contiguous()
            kc = k.contiguous()
            qo = torch.empty_like(qc)
            ko = torch.empty_like(kc)
            block_h = triton.next_power_of_2(half)
            scb = c.stride(0) if c.shape[0] == B else 0
            _trinello_rope_kernel[(B * Hq * L,)](
                qc, c, s, qo, B, Hq, L, half,
                qc.stride(0), qc.stride(1), qc.stride(2), qc.stride(3),
                scb, c.stride(1), c.stride(2),
                qo.stride(0), qo.stride(1), qo.stride(2), qo.stride(3),
                SIGN=1, BLOCK_H=block_h,
            )
            _trinello_rope_kernel[(B * Hk * L,)](
                kc, c, s, ko, B, Hk, L, half,
                kc.stride(0), kc.stride(1), kc.stride(2), kc.stride(3),
                scb, c.stride(1), c.stride(2),
                ko.stride(0), ko.stride(1), ko.stride(2), ko.stride(3),
                SIGN=1, BLOCK_H=block_h,
            )
            ctx.use_triton = True
            ctx.block_h = block_h
            return qo, ko
        ctx.use_triton = False
        c4 = c.unsqueeze(1).to(q.dtype)
        s4 = s.unsqueeze(1).to(q.dtype)
        q1, q2 = q[..., :half], q[..., half:]
        k1, k2 = k[..., :half], k[..., half:]
        qo = torch.cat([q1 * c4 - q2 * s4, q2 * c4 + q1 * s4], dim=-1)
        ko = torch.cat([k1 * c4 - k2 * s4, k2 * c4 + k1 * s4], dim=-1)
        return qo, ko

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        c, s = ctx.saved_tensors
        B, Hq, L, D = dq.shape
        Hk = dk.shape[1]
        half = D // 2
        if ctx.use_triton and dq.is_cuda:
            dqc = dq.contiguous()
            dkc = dk.contiguous()
            dqo = torch.empty_like(dqc)
            dko = torch.empty_like(dkc)
            scb = c.stride(0) if c.shape[0] == B else 0
            _trinello_rope_kernel[(B * Hq * L,)](
                dqc, c, s, dqo, B, Hq, L, half,
                dqc.stride(0), dqc.stride(1), dqc.stride(2), dqc.stride(3),
                scb, c.stride(1), c.stride(2),
                dqo.stride(0), dqo.stride(1), dqo.stride(2), dqo.stride(3),
                SIGN=-1, BLOCK_H=ctx.block_h,
            )
            _trinello_rope_kernel[(B * Hk * L,)](
                dkc, c, s, dko, B, Hk, L, half,
                dkc.stride(0), dkc.stride(1), dkc.stride(2), dkc.stride(3),
                scb, c.stride(1), c.stride(2),
                dko.stride(0), dko.stride(1), dko.stride(2), dko.stride(3),
                SIGN=-1, BLOCK_H=ctx.block_h,
            )
            return dqo, dko, None, None
        c4 = c.unsqueeze(1).to(dq.dtype)
        s4 = s.unsqueeze(1).to(dq.dtype)
        dq1, dq2 = dq[..., :half], dq[..., half:]
        dk1, dk2 = dk[..., :half], dk[..., half:]
        dqo = torch.cat([dq1 * c4 + dq2 * s4, dq2 * c4 - dq1 * s4], dim=-1)
        dko = torch.cat([dk1 * c4 + dk2 * s4, dk2 * c4 - dk1 * s4], dim=-1)
        return dqo, dko, None, None


def trinello_apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids=None, unsqueeze_dim: int = 1):
    return _TrinelloRoPEFn.apply(q, k, cos, sin)
