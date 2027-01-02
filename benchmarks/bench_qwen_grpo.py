import argparse
import gc
import json
import pathlib
import subprocess
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import trinello


def bench_compression(model, model_id: str):
    target_layers = [
        "lm_head.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.17.mlp.down_proj.weight",
        "model.layers.35.self_attn.o_proj.weight",
        "model.layers.35.mlp.down_proj.weight",
    ]
    pmap = dict(model.named_parameters())
    if "lm_head.weight" not in pmap:
        pmap["lm_head.weight"] = model.get_output_embeddings().weight
    rep = {"model": model_id, "gpu": torch.cuda.get_device_name(0), "layers": {}}
    tot_raw, tot_comp = 0, 0
    for lname in target_layers:
        if lname not in pmap:
            continue
        w = pmap[lname].detach().to(torch.bfloat16).contiguous()
        comp = trinello.compress_bf16_lossless(w, tile_n=64).to("cuda")
        _ = trinello.decompress_bf16_lossless(comp, use_triton=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            rec = trinello.decompress_bf16_lossless(comp, use_triton=True)
        torch.cuda.synchronize()
        ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
        exact = bool(torch.equal(rec.cpu().view(torch.uint16), w.view(torch.uint16)))
        assert exact, f"Bitwise mismatch on {lname}"
        tot_raw += w.numel() * 2
        tot_comp += comp.compressed_bytes()
        rep["layers"][lname] = {
            "raw_mb": round(w.numel() * 2 / 1024**2, 2),
            "bitwise_exact": exact,
            "bits_per_param": round(comp.bits_per_param(), 3),
            "savings_pct": round(comp.savings_pct(), 2),
            "u32_gpu_ms": round(ms, 2),
            "u32_eff_gb_s": round((w.numel() * 2 / 1e9) / (ms / 1000.0), 1),
        }
        del comp, rec
        torch.cuda.empty_cache()
    rep["total_savings_pct"] = round(100.0 * (1.0 - tot_comp / max(1, tot_raw)), 2)
    return rep


def run_e2e_step(model_id: str, dtype, mode: str, B: int, L: int):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if mode == "liger":
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen2
            apply_liger_kernel_to_qwen2(rope=True, rms_norm=True, swiglu=True, fused_linear_cross_entropy=False)
        except Exception as e:
            return {"mode": mode, "error": str(e)[:120]}
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to("cuda")
    m.gradient_checkpointing_enable()
    m.train()
    pinfo = trinello.patch(m) if mode == "trinello" else {}

    ids = torch.randint(10, 10000, (B, L + 1), device="cuda")
    with torch.no_grad():
        h_ref = m.model(ids[:, :-1], use_cache=False).last_hidden_state.detach()
        w_ref = m.get_output_embeddings().weight.detach().clone()
        hf_flat = h_ref.reshape(-1, h_ref.size(-1))
        tg_flat = ids[:, 1:].reshape(-1)
        ol_l = []
        for s in range(0, hf_flat.size(0), 512):
            lg0 = F.linear(hf_flat[s : s + 512], w_ref).float()
            ol_l.append(F.log_softmax(lg0, dim=-1).gather(-1, tg_flat[s : s + 512].unsqueeze(-1)).squeeze(-1))
        old_lp = torch.cat(ol_l, dim=0).view(B, L)
    adv = torch.randn(B, L, device="cuda")
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    opt = torch.optim.SGD(m.parameters(), lr=1e-5)

    trainer = trinello.TrinelloGRPOTrainer(m, w_ref, chunk_tokens=1024, compress_ref_head=True, use_triton=True) if mode == "trinello" else None
    if mode == "trinello":
        del w_ref

    def _one_step():
        if mode == "trinello":
            return trainer.step(ids, h_ref, old_lp, adv, opt)["loss"]
        if mode == "liger":
            from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss
            opt.zero_grad(set_to_none=True)
            h_pol = m.model(ids[:, :-1], use_cache=False).last_hidden_state
            lfn = LigerFusedLinearGRPOLoss(beta=0.04, epsilon_low=0.2, epsilon_high=0.2)
            ll = lfn(
                _input=h_pol,
                lin_weight=m.get_output_embeddings().weight,
                selected_token_ids=ids[:, 1:],
                attention_mask=torch.ones(B, L, device="cuda"),
                advantages=adv.mean(dim=-1),
                ref_input=h_ref,
                ref_weight=w_ref,
                old_per_token_logps=old_lp,
            )
            loss = ll[0] if isinstance(ll, tuple) else ll
            loss.backward()
            opt.step()
            return float(loss.item())
        opt.zero_grad(set_to_none=True)
        h_pol = m.model(ids[:, :-1], use_cache=False).last_hidden_state
        loss, _ = trinello.naive_grpo_kl_loss(
            h_pol.reshape(-1, h_pol.size(-1)),
            m.get_output_embeddings().weight,
            h_ref.reshape(-1, h_ref.size(-1)),
            w_ref,
            ids[:, 1:].reshape(-1),
            old_lp.reshape(-1),
            adv.reshape(-1),
        )
        loss.backward()
        opt.step()
        return float(loss.item())

    out = {"mode": mode, "B": B, "L": L, "tokens": B * L, "patch_info": pinfo}
    try:
        _ = _one_step()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        lv = _one_step()
        torch.cuda.synchronize()
        out["loss"] = round(lv, 4)
        out["step_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        out["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        out["status"] = "OK"
    except torch.OutOfMemoryError:
        out["status"] = "OOM"
    del m, opt, ids, h_ref, old_lp, adv
    if trainer is not None:
        del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default="benchmarks/live_gpu_bench.json")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA GPU required."
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    m_cpu = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="cpu")
    comp_rep = bench_compression(m_cpu, args.model)
    del m_cpu
    gc.collect()
    e2e = []
    for md in ("hf_pytorch", "trinello", "liger"):
        for b in (8, 16):
            r = run_e2e_step(args.model, dtype, md, B=b, L=512)
            e2e.append(r)
            print("[E2E]", json.dumps(r))
    report = {"gpu": torch.cuda.get_device_name(0), "compression": comp_rep, "e2e": e2e}
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv"], text=True).strip())


if __name__ == "__main__":
    main()
