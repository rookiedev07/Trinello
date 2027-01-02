from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


@dataclass
class TrinelloV51Hardware:
    name: str
    arch: str
    sm_count: int
    cuda_cores: int
    cc: tuple[int, int]
    vram_gb: float
    device: str
    dtype: torch.dtype
    use_scaler: bool
    use_triton: bool
    use_compile: bool
    compile_mode: str
    micro_batch: int
    grad_accum: int
    global_batch_tokens: int
    seq_len: int
    wy_chunk_size: int
    block_n: int
    num_warps: int
    num_stages: int
    use_grad_ckpt: bool


def build_v51_hw(
    name: str,
    cc: tuple[int, int],
    sm_count: int,
    vram_gb: float,
    device: str = "cuda",
    global_batch_tokens: int = 32768,
    seq_len: int = 512,
) -> TrinelloV51Hardware:
    if device != "cuda":
        return TrinelloV51Hardware(
            name=name, arch="cpu", sm_count=0, cuda_cores=0, cc=(0, 0), vram_gb=0.0,
            device="cpu", dtype=torch.float32, use_scaler=False, use_triton=False,
            use_compile=False, compile_mode="default", micro_batch=2, grad_accum=1,
            global_batch_tokens=global_batch_tokens, seq_len=seq_len, wy_chunk_size=32,
            block_n=64, num_warps=4, num_stages=2, use_grad_ckpt=False,
        )
    major, minor = cc
    u = name.upper()
    total_seqs = max(1, global_batch_tokens // seq_len)
    seq_scale = max(1, seq_len // 512)
    if "PRO 6000" in u or "G4" in u or major >= 10 or (vram_gb >= 90.0 and sm_count >= 160):
        arch, cpsm, mb, dtype, scaler, stages, ckpt, wy_c = (
            "blackwell_g4", 128, max(1, min(64 // seq_scale, total_seqs)), torch.bfloat16, False, 3, False, 16
        )
    elif "A100" in u or (major == 8 and minor == 0):
        arch = "ampere_a100_80" if vram_gb >= 70.0 else "ampere_a100_40"
        mb = max(1, min((64 if vram_gb >= 70.0 else 32) // seq_scale, total_seqs))
        cpsm, dtype, scaler, stages, ckpt, wy_c = (64, torch.bfloat16, False, 3, vram_gb < 50.0, 16)
    elif "L4" in u or (major == 8 and minor == 9):
        arch, cpsm, mb, dtype, scaler, stages, ckpt, wy_c = (
            "ada_l4", 128, max(1, min(32 // seq_scale, total_seqs)), torch.bfloat16, False, 2, seq_len >= 1024, 16
        )
    else:
        arch, cpsm, mb, dtype, scaler, stages, ckpt, wy_c = (
            "turing_t4", 64, max(1, min(16 // seq_scale, total_seqs)), torch.float16, True, 2, True, 16
        )
    ga = max(1, math.ceil(total_seqs / mb))
    return TrinelloV51Hardware(
        name=name, arch=arch, sm_count=sm_count, cuda_cores=sm_count * cpsm, cc=cc,
        vram_gb=round(vram_gb, 2), device="cuda", dtype=dtype, use_scaler=scaler,
        use_triton=HAS_TRITON, use_compile=(major >= 8), compile_mode="default",
        micro_batch=mb, grad_accum=ga, global_batch_tokens=global_batch_tokens,
        seq_len=seq_len, wy_chunk_size=wy_c, block_n=64, num_warps=4, num_stages=stages,
        use_grad_ckpt=ckpt,
    )


def detect_v51_hardware(global_batch_tokens: int = 32768, seq_len: int = 512) -> TrinelloV51Hardware:
    if not torch.cuda.is_available():
        return build_v51_hw("CPU", (0, 0), 0, 0.0, device="cpu", global_batch_tokens=global_batch_tokens, seq_len=seq_len)
    props = torch.cuda.get_device_properties(0)
    hw = build_v51_hw(
        props.name, (props.major, props.minor), props.multi_processor_count,
        props.total_memory / (1024.0 ** 3), device="cuda",
        global_batch_tokens=global_batch_tokens, seq_len=seq_len,
    )
    if props.major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    return hw


def sequential_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    s0: torch.Tensor | None = None,
):
    B, L, H, K = q.shape
    V = v.shape[-1]
    S = torch.zeros((B, H, V, K), device=q.device, dtype=torch.float32) if s0 is None else s0.float().clone()
    qf, kf, vf = q.float(), k.float(), v.float()
    af, bf = alpha.float(), beta.float()
    outs = []
    for t in range(L):
        qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
        at = af[:, t].unsqueeze(-1).unsqueeze(-1)
        bt = bf[:, t].unsqueeze(-1)
        S_dec = at * S
        v_pred = torch.einsum("bhvk,bhk->bhv", S_dec, kt)
        u_t = bt * (vt - v_pred)
        S = S_dec + torch.einsum("bhv,bhk->bhvk", u_t, kt)
        outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
    return torch.stack(outs, dim=1).to(q.dtype), S


def chunkwise_wy_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    s0: torch.Tensor | None = None,
    chunk_size: int = 16,
):
    B, L, H, K = q.shape
    V = v.shape[-1]
    if L <= 1:
        return sequential_gated_delta_rule(q, k, v, alpha, beta, s0)

    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        C = min(chunk_size, L)
        pad = (C - (L % C)) % C
        if pad > 0:
            qf = F.pad(q.float(), (0, 0, 0, 0, 0, pad))
            kf = F.pad(k.float(), (0, 0, 0, 0, 0, pad))
            vf = F.pad(v.float(), (0, 0, 0, 0, 0, pad))
            af = F.pad(alpha.float(), (0, 0, 0, pad), value=1.0)
            bf = F.pad(beta.float(), (0, 0, 0, pad), value=0.0)
        else:
            qf, kf, vf, af, bf = q.float(), k.float(), v.float(), alpha.float(), beta.float()

        L_pad = qf.shape[1]
        M = L_pad // C

        q_c = qf.view(B, M, C, H, K).permute(0, 3, 1, 2, 4).contiguous()
        k_c = kf.view(B, M, C, H, K).permute(0, 3, 1, 2, 4).contiguous()
        v_c = vf.view(B, M, C, H, V).permute(0, 3, 1, 2, 4).contiguous()
        a_c = af.clamp(min=1e-4, max=1.0).view(B, M, C, H).permute(0, 3, 1, 2).contiguous()
        b_c = bf.clamp(min=0.0, max=0.99).view(B, M, C, H).permute(0, 3, 1, 2).contiguous()

        log_a = torch.log(a_c)
        G = torch.cumsum(log_a, dim=-1)
        G_diff = (G.unsqueeze(-1) - G.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
        strict_lower = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=-1)
        lower_incl = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=0)

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        decay_strict = torch.where(strict_lower, torch.exp(G_diff), torch.zeros_like(G_diff))
        M_mat = (b_c.unsqueeze(-1) * decay_strict) * kk
        eye = torch.eye(C, device=q.device, dtype=torch.float32)
        rhs_u = b_c.unsqueeze(-1) * v_c
        rhs_w = (b_c * torch.exp(G)).unsqueeze(-1) * k_c
        rhs_cat = torch.cat([rhs_u, rhs_w], dim=-1)
        if C <= 16:
            m2 = torch.matmul(M_mat, M_mat)
            m4 = torch.matmul(m2, m2)
            m8 = torch.matmul(m4, m4)
            inv_l = torch.matmul(torch.matmul(torch.matmul(eye - M_mat, eye + m2), eye + m4), eye + m8)
            sol_cat = torch.matmul(inv_l, rhs_cat)
        else:
            sol_cat = torch.linalg.solve_triangular(eye + M_mat, rhs_cat, upper=False, unitriangular=True)
        U_wy = sol_cat[..., :V]
        W_wy = sol_cat[..., V:]

        decay_incl = torch.where(lower_incl, torch.exp(G_diff), torch.zeros_like(G_diff))
        qk_causal = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_incl
        q_scaled = q_c * torch.exp(G).unsqueeze(-1)
        G_end = G[..., -1:]
        k_end_scaled = k_c * torch.exp((G_end - G).clamp(min=-30.0, max=0.0)).unsqueeze(-1)
        chunk_decay = torch.exp(G_end).unsqueeze(-1)

        S = torch.zeros((B, H, V, K), device=q.device, dtype=torch.float32) if s0 is None else s0.float().clone()
        can_triton_wy = (
            HAS_TRITON
            and q.is_cuda
            and (C in (16, 32))
            and (K in (16, 32, 64))
            and (V in (16, 32, 64, 128))
        )
        if can_triton_wy:
            use_fp16 = (q.dtype == torch.float16)
            out_m, S = _TritonWYChunkRecurrence.apply(
                U_wy, W_wy, q_scaled, qk_causal, k_end_scaled, chunk_decay, S, use_fp16,
            )
            out = out_m.permute(0, 2, 3, 1, 4).reshape(B, L_pad, H, V)[:, :L, :, :]
        else:
            out_chunks = []
            for m in range(M):
                S_T = S.transpose(-1, -2)
                U_tilde = U_wy[:, :, m] - torch.matmul(W_wy[:, :, m], S_T)
                o_m = torch.matmul(q_scaled[:, :, m], S_T) + torch.matmul(qk_causal[:, :, m], U_tilde)
                out_chunks.append(o_m)
                S = chunk_decay[:, :, m] * S + torch.matmul(U_tilde.transpose(-1, -2), k_end_scaled[:, :, m])
            out = torch.stack(out_chunks, dim=2).permute(0, 2, 3, 1, 4).reshape(B, L_pad, H, V)[:, :L, :, :]
    return out.to(q.dtype), S


def step_gated_delta_rule(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    alpha_t: torch.Tensor,
    beta_t: torch.Tensor,
    S: torch.Tensor,
):
    at = alpha_t.float().unsqueeze(-1).unsqueeze(-1)
    bt = beta_t.float().unsqueeze(-1)
    S_dec = at * S.float()
    v_pred = torch.einsum("bhvk,bhk->bhv", S_dec, k_t.float())
    u_t = bt * (v_t.float() - v_pred)
    S_new = S_dec + torch.einsum("bhv,bhk->bhvk", u_t, k_t.float())
    r_t = torch.einsum("bhvk,bhk->bhv", S_new, q_t.float())
    return r_t.to(q_t.dtype), S_new



if HAS_TRITON:
    @triton.jit
    def _v51_wy_recurrence_fwd_kernel(
        U_ptr, W_ptr, Q_ptr, QK_ptr, K_ptr, D_ptr, S0_ptr,
        O_ptr, S_fin_ptr, S_hist_ptr, U_til_ptr,
        M,
        stride_u_bh, stride_u_m, stride_u_c, stride_u_v,
        stride_w_bh, stride_w_m, stride_w_c, stride_w_k,
        stride_q_bh, stride_q_m, stride_q_c, stride_q_k,
        stride_qk_bh, stride_qk_m, stride_qk_c1, stride_qk_c2,
        stride_k_bh, stride_k_m, stride_k_c, stride_k_k,
        stride_d_bh, stride_d_m,
        stride_s0_bh, stride_s0_v, stride_s0_k,
        stride_o_bh, stride_o_m, stride_o_c, stride_o_v,
        stride_sh_bh, stride_sh_m, stride_sh_v, stride_sh_k,
        C: tl.constexpr, K: tl.constexpr, V: tl.constexpr, USE_FP16: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, K)
        offs_v = tl.arange(0, V)
        dot_ty = tl.float16 if USE_FP16 else tl.bfloat16

        s0_ptrs = S0_ptr + pid_bh * stride_s0_bh + offs_v[:, None] * stride_s0_v + offs_k[None, :] * stride_s0_k
        S = tl.load(s0_ptrs).to(tl.float32)

        for m in range(M):
            sh_ptrs = S_hist_ptr + pid_bh * stride_sh_bh + m * stride_sh_m + offs_v[:, None] * stride_sh_v + offs_k[None, :] * stride_sh_k
            tl.store(sh_ptrs, S.to(dot_ty))

            u_ptrs = U_ptr + pid_bh * stride_u_bh + m * stride_u_m + offs_c[:, None] * stride_u_c + offs_v[None, :] * stride_u_v
            w_ptrs = W_ptr + pid_bh * stride_w_bh + m * stride_w_m + offs_c[:, None] * stride_w_c + offs_k[None, :] * stride_w_k
            q_ptrs = Q_ptr + pid_bh * stride_q_bh + m * stride_q_m + offs_c[:, None] * stride_q_c + offs_k[None, :] * stride_q_k
            qk_ptrs = QK_ptr + pid_bh * stride_qk_bh + m * stride_qk_m + offs_c[:, None] * stride_qk_c1 + offs_c[None, :] * stride_qk_c2
            k_ptrs = K_ptr + pid_bh * stride_k_bh + m * stride_k_m + offs_c[:, None] * stride_k_c + offs_k[None, :] * stride_k_k

            U_m = tl.load(u_ptrs).to(tl.float32)
            W_m = tl.load(w_ptrs).to(dot_ty)
            Q_m = tl.load(q_ptrs).to(dot_ty)
            QK_m = tl.load(qk_ptrs).to(dot_ty)
            K_m = tl.load(k_ptrs).to(dot_ty)
            d_m = tl.load(D_ptr + pid_bh * stride_d_bh + m * stride_d_m).to(tl.float32)

            S_T = tl.trans(S).to(dot_ty)
            U_til = (U_m - tl.dot(W_m, S_T, out_dtype=tl.float32)).to(tl.float32)
            ut_ptrs = U_til_ptr + pid_bh * stride_u_bh + m * stride_u_m + offs_c[:, None] * stride_u_c + offs_v[None, :] * stride_u_v
            tl.store(ut_ptrs, U_til.to(dot_ty))

            O_m = (tl.dot(Q_m, S_T, out_dtype=tl.float32) + tl.dot(QK_m, U_til.to(dot_ty), out_dtype=tl.float32)).to(tl.float32)
            o_ptrs = O_ptr + pid_bh * stride_o_bh + m * stride_o_m + offs_c[:, None] * stride_o_c + offs_v[None, :] * stride_o_v
            tl.store(o_ptrs, O_m.to(dot_ty))

            S = (d_m * S + tl.dot(tl.trans(U_til.to(dot_ty)), K_m, out_dtype=tl.float32)).to(tl.float32)

        sf_ptrs = S_fin_ptr + pid_bh * stride_s0_bh + offs_v[:, None] * stride_s0_v + offs_k[None, :] * stride_s0_k
        tl.store(sf_ptrs, S)

    @triton.jit
    def _v51_wy_recurrence_bwd_kernel(
        W_ptr, Q_ptr, QK_ptr, K_ptr, D_ptr, S_hist_ptr, U_til_ptr,
        DO_ptr, DS_fin_ptr,
        DU_ptr, DW_ptr, DQ_ptr, DQK_ptr, DK_ptr, DD_ptr, DS0_ptr,
        M,
        stride_u_bh, stride_u_m, stride_u_c, stride_u_v,
        stride_w_bh, stride_w_m, stride_w_c, stride_w_k,
        stride_q_bh, stride_q_m, stride_q_c, stride_q_k,
        stride_qk_bh, stride_qk_m, stride_qk_c1, stride_qk_c2,
        stride_k_bh, stride_k_m, stride_k_c, stride_k_k,
        stride_d_bh, stride_d_m,
        stride_s0_bh, stride_s0_v, stride_s0_k,
        stride_o_bh, stride_o_m, stride_o_c, stride_o_v,
        stride_sh_bh, stride_sh_m, stride_sh_v, stride_sh_k,
        C: tl.constexpr, K: tl.constexpr, V: tl.constexpr, USE_FP16: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, K)
        offs_v = tl.arange(0, V)
        dot_ty = tl.float16 if USE_FP16 else tl.bfloat16

        ds_ptrs = DS_fin_ptr + pid_bh * stride_s0_bh + offs_v[:, None] * stride_s0_v + offs_k[None, :] * stride_s0_k
        dS = tl.load(ds_ptrs).to(tl.float32)

        for m_rev in range(M):
            m = M - 1 - m_rev
            sh_ptrs = S_hist_ptr + pid_bh * stride_sh_bh + m * stride_sh_m + offs_v[:, None] * stride_sh_v + offs_k[None, :] * stride_sh_k
            ut_ptrs = U_til_ptr + pid_bh * stride_u_bh + m * stride_u_m + offs_c[:, None] * stride_u_c + offs_v[None, :] * stride_u_v
            w_ptrs = W_ptr + pid_bh * stride_w_bh + m * stride_w_m + offs_c[:, None] * stride_w_c + offs_k[None, :] * stride_w_k
            q_ptrs = Q_ptr + pid_bh * stride_q_bh + m * stride_q_m + offs_c[:, None] * stride_q_c + offs_k[None, :] * stride_q_k
            qk_ptrs = QK_ptr + pid_bh * stride_qk_bh + m * stride_qk_m + offs_c[:, None] * stride_qk_c1 + offs_c[None, :] * stride_qk_c2
            k_ptrs = K_ptr + pid_bh * stride_k_bh + m * stride_k_m + offs_c[:, None] * stride_k_c + offs_k[None, :] * stride_k_k
            do_ptrs = DO_ptr + pid_bh * stride_o_bh + m * stride_o_m + offs_c[:, None] * stride_o_c + offs_v[None, :] * stride_o_v

            S_m = tl.load(sh_ptrs).to(tl.float32)
            S_m_q = S_m.to(dot_ty)
            U_til = tl.load(ut_ptrs).to(dot_ty)
            W_m = tl.load(w_ptrs).to(dot_ty)
            Q_m = tl.load(q_ptrs).to(dot_ty)
            QK_m = tl.load(qk_ptrs).to(dot_ty)
            K_m = tl.load(k_ptrs).to(dot_ty)
            dO_m = tl.load(do_ptrs).to(dot_ty)
            d_m = tl.load(D_ptr + pid_bh * stride_d_bh + m * stride_d_m).to(tl.float32)

            d_dec = tl.sum(tl.sum(dS * S_m, axis=1), axis=0)
            tl.store(DD_ptr + pid_bh * stride_d_bh + m * stride_d_m, d_dec)

            dS_q = dS.to(dot_ty)
            dU_til = (tl.dot(K_m, tl.trans(dS_q), out_dtype=tl.float32) + tl.dot(tl.trans(QK_m), dO_m, out_dtype=tl.float32)).to(tl.float32)
            dU_til_q = dU_til.to(dot_ty)

            dK_m = tl.dot(U_til, dS_q, out_dtype=tl.float32)
            dQ_m = tl.dot(dO_m, S_m_q, out_dtype=tl.float32)
            dQK_m = tl.dot(dO_m, tl.trans(U_til), out_dtype=tl.float32)
            dW_m = -tl.dot(dU_til_q, S_m_q, out_dtype=tl.float32)

            tl.store(DU_ptr + pid_bh * stride_u_bh + m * stride_u_m + offs_c[:, None] * stride_u_c + offs_v[None, :] * stride_u_v, dU_til)
            tl.store(DW_ptr + pid_bh * stride_w_bh + m * stride_w_m + offs_c[:, None] * stride_w_c + offs_k[None, :] * stride_w_k, dW_m)
            tl.store(DQ_ptr + pid_bh * stride_q_bh + m * stride_q_m + offs_c[:, None] * stride_q_c + offs_k[None, :] * stride_q_k, dQ_m)
            tl.store(DQK_ptr + pid_bh * stride_qk_bh + m * stride_qk_m + offs_c[:, None] * stride_qk_c1 + offs_c[None, :] * stride_qk_c2, dQK_m)
            tl.store(DK_ptr + pid_bh * stride_k_bh + m * stride_k_m + offs_c[:, None] * stride_k_c + offs_k[None, :] * stride_k_k, dK_m)

            dS = (d_m * dS + tl.dot(tl.trans(dO_m), Q_m, out_dtype=tl.float32) - tl.dot(tl.trans(dU_til_q), W_m, out_dtype=tl.float32)).to(tl.float32)

        ds0_ptrs = DS0_ptr + pid_bh * stride_s0_bh + offs_v[:, None] * stride_s0_v + offs_k[None, :] * stride_s0_k
        tl.store(ds0_ptrs, dS)



class _TritonWYChunkRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U_wy, W_wy, q_scaled, qk_causal, k_end_scaled, chunk_decay, S0, use_fp16):
        B, H, M, C, V = U_wy.shape
        K = W_wy.shape[-1]
        BH = B * H
        dot_dt = torch.float16 if use_fp16 else torch.bfloat16
        U_c = U_wy.reshape(BH, M, C, V).contiguous().to(dot_dt)
        W_c = W_wy.reshape(BH, M, C, K).contiguous().to(dot_dt)
        Q_c = q_scaled.reshape(BH, M, C, K).contiguous().to(dot_dt)
        QK_c = qk_causal.reshape(BH, M, C, C).contiguous().to(dot_dt)
        K_c = k_end_scaled.reshape(BH, M, C, K).contiguous().to(dot_dt)
        D_c = chunk_decay.reshape(BH, M).contiguous().float()
        S0_c = S0.reshape(BH, V, K).contiguous().float()
        O_c = torch.empty((BH, M, C, V), device=U_wy.device, dtype=dot_dt)
        Sf_c = torch.empty((BH, V, K), device=U_wy.device, dtype=torch.float32)
        Sh_c = torch.empty((BH, M, V, K), device=U_wy.device, dtype=dot_dt)
        Ut_c = torch.empty((BH, M, C, V), device=U_wy.device, dtype=dot_dt)
        _v51_wy_recurrence_fwd_kernel[(BH,)](
            U_c, W_c, Q_c, QK_c, K_c, D_c, S0_c,
            O_c, Sf_c, Sh_c, Ut_c,
            M,
            U_c.stride(0), U_c.stride(1), U_c.stride(2), U_c.stride(3),
            W_c.stride(0), W_c.stride(1), W_c.stride(2), W_c.stride(3),
            Q_c.stride(0), Q_c.stride(1), Q_c.stride(2), Q_c.stride(3),
            QK_c.stride(0), QK_c.stride(1), QK_c.stride(2), QK_c.stride(3),
            K_c.stride(0), K_c.stride(1), K_c.stride(2), K_c.stride(3),
            D_c.stride(0), D_c.stride(1),
            S0_c.stride(0), S0_c.stride(1), S0_c.stride(2),
            O_c.stride(0), O_c.stride(1), O_c.stride(2), O_c.stride(3),
            Sh_c.stride(0), Sh_c.stride(1), Sh_c.stride(2), Sh_c.stride(3),
            C=C, K=K, V=V, USE_FP16=use_fp16,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(W_c, Q_c, QK_c, K_c, D_c, Sh_c, Ut_c)
        ctx.meta = (B, H, M, C, K, V, use_fp16, U_wy.dtype)
        return O_c.float().view(B, H, M, C, V), Sf_c.view(B, H, V, K)

    @staticmethod
    def backward(ctx, dO, dSf):
        W_c, Q_c, QK_c, K_c, D_c, Sh_c, Ut_c = ctx.saved_tensors
        B, H, M, C, K, V, use_fp16, orig_dt = ctx.meta
        BH = B * H
        dot_dt = torch.float16 if use_fp16 else torch.bfloat16
        dO_c = torch.zeros((BH, M, C, V), device=W_c.device, dtype=dot_dt) if dO is None else dO.reshape(BH, M, C, V).contiguous().to(dot_dt)
        dSf_c = torch.zeros((BH, V, K), device=W_c.device, dtype=torch.float32) if dSf is None else dSf.reshape(BH, V, K).contiguous().float()
        dU = torch.empty((BH, M, C, V), device=W_c.device, dtype=torch.float32)
        dW = torch.empty((BH, M, C, K), device=W_c.device, dtype=torch.float32)
        dQ = torch.empty((BH, M, C, K), device=W_c.device, dtype=torch.float32)
        dQK = torch.empty((BH, M, C, C), device=W_c.device, dtype=torch.float32)
        dK = torch.empty((BH, M, C, K), device=W_c.device, dtype=torch.float32)
        dD = torch.empty((BH, M), device=W_c.device, dtype=torch.float32)
        dS0 = torch.empty((BH, V, K), device=W_c.device, dtype=torch.float32)
        _v51_wy_recurrence_bwd_kernel[(BH,)](
            W_c, Q_c, QK_c, K_c, D_c, Sh_c, Ut_c,
            dO_c, dSf_c,
            dU, dW, dQ, dQK, dK, dD, dS0,
            M,
            dU.stride(0), dU.stride(1), dU.stride(2), dU.stride(3),
            dW.stride(0), dW.stride(1), dW.stride(2), dW.stride(3),
            dQ.stride(0), dQ.stride(1), dQ.stride(2), dQ.stride(3),
            dQK.stride(0), dQK.stride(1), dQK.stride(2), dQK.stride(3),
            dK.stride(0), dK.stride(1), dK.stride(2), dK.stride(3),
            dD.stride(0), dD.stride(1),
            dS0.stride(0), dS0.stride(1), dS0.stride(2),
            dO_c.stride(0), dO_c.stride(1), dO_c.stride(2), dO_c.stride(3),
            Sh_c.stride(0), Sh_c.stride(1), Sh_c.stride(2), Sh_c.stride(3),
            C=C, K=K, V=V, USE_FP16=use_fp16,
            num_warps=4, num_stages=2,
        )
        return (
            dU.view(B, H, M, C, V).to(orig_dt),
            dW.view(B, H, M, C, K).to(orig_dt),
            dQ.view(B, H, M, C, K).to(orig_dt),
            dQK.view(B, H, M, C, C).to(orig_dt),
            dK.view(B, H, M, C, K).to(orig_dt),
            dD.view(B, H, M, 1, 1).to(orig_dt),
            dS0.view(B, H, V, K),
            None,
        )


