<p align="center">
  <img src="docs/trinello_logo.png" alt="Trinello" width="260" />
</p>

# Trinello

I build fused NVIDIA Triton kernels for RL post-training (GRPO/KL), bit-exact lossless BF16 reference-weight compression, and linear-attention sequence mixers (Gated DeltaNet WY).

Standard GRPO post-training materializes full `(N, V)` FP32 logit tensors for both policy and reference models (`39.74 GB` at `16,384` tokens on `Qwen-2.5`'s `151,936` vocabulary) and keeps an uncompressed second reference model in GPU memory. Trinello computes policy log-probs, reference log-probs, KL divergence, GRPO clipped surrogate loss, and exact gradients (`dH`, `dW`) in tiled SRAM chunks while compressing frozen BF16 reference weights bit-exactly (`0.0` error).

## Verified Benchmarks (`Qwen/Qwen2.5-3B-Instruct`, `NVIDIA A100-SXM4-80GB`)

All raw measurements are stored in [benchmarks/a100_qwen3b_verified.json](benchmarks/a100_qwen3b_verified.json) and can be reproduced with `python benchmarks/bench_qwen_grpo.py` or [notebooks/Trinello_GRPO_Lossless_Bench_Colab.ipynb](notebooks/Trinello_GRPO_Lossless_Bench_Colab.ipynb).

### 1. GRPO Head Forward + Backward (`V = 151,936`, `D = 2,048`, BF16)

| Tokens | PyTorch / TRL | Liger Kernel | **Trinello** | Parity vs. PyTorch FP32 |
| :--- | :--- | :--- | :--- | :--- |
| `1,024` | `125.6 ms` / `4.79 GB` | `146.5 ms` / `5.38 GB` | **`28.3 ms`** / `7.41 GB` (`5.18x` vs. Liger) | `loss_err = 0.0`, `cos = 1.000000` |
| `4,096` | `64.8 ms` / `11.78 GB` | `515.0 ms` / `5.44 GB` | **`70.0 ms`** / `7.47 GB` (`7.36x` vs. Liger) | `loss_err = 0.0`, `cos = 1.000000` |
| `8,192` | `129.6 ms` / `21.10 GB` | `1,011.3 ms` / `5.52 GB` | **`127.3 ms`** / `7.54 GB` (`7.94x` vs. Liger, `-64.3%` VRAM vs. TRL) | `loss_err = 0.0`, `cos = 1.000000` |
| **`16,384`** | `264.5 ms` / `39.74 GB` | `1,997.3 ms` / `5.68 GB` | **`240.3 ms` / `7.70 GB`** (**`8.31x` vs. Liger**, **`-80.6%` VRAM vs. TRL**) | `loss_err = 0.0`, `cos = 0.999999` |

### 2. Full End-to-End 36-Layer `Qwen/Qwen2.5-3B-Instruct` GRPO Step

Using `trinello.patch(model)` (`73` RMSNorm layers, `36` SwiGLU MLPs, `1` RoPE module) + `TrinelloGRPOTrainer`:

| Batch (`L = 512`) | HF PyTorch (Unpatched) | Liger Kernel | **Trinello** | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `B = 8` (`4,096` tok) | `667.3 ms` / `16.66 GB` | `1,385.1 ms` / `13.17 GB` | **`1,074.5 ms` / `13.00 GB`** | First-run JIT compile included in `B=8` time |
| **`B = 16` (`8,192` tok)** | `1,126.9 ms` / `26.57 GB` | `1,932.0 ms` / `13.35 GB` | **`1,240.5 ms` / `13.42 GB`** | **`1.56x` faster than Liger**, **`-49.5%` VRAM vs. HF** (fits on 24GB L4) |

### 3. Bit-Exact Lossless BF16 Weight Compression (`Qwen/Qwen2.5-3B-Instruct`)

Coalesced `uint32` GPU canonical Huffman exponent packing (`0` bits lost, `torch.equal(u16_rec, u16_orig) == True`):

| Layer | Raw BF16 | Bitwise Exact | Bits / Param | VRAM Savings | A100 Unpack |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `lm_head.weight` | `593.5 MB` | `True` (`0.0` err) | `11.217` | **`29.90%`** | `12.33 ms` (`50.5 GB/s`) |
| `layers.0.self_attn.q_proj` | `8.0 MB` | `True` (`0.0` err) | `11.238` | `29.76%` | `0.16 ms` (`53.7 GB/s`) |
| `layers.0.mlp.gate_proj` | `43.0 MB` | `True` (`0.0` err) | `11.394` | `28.78%` | `0.97 ms` (`46.7 GB/s`) |
| `layers.17.mlp.down_proj` | `43.0 MB` | `True` (`0.0` err) | `11.232` | `29.80%` | `0.95 ms` (`47.4 GB/s`) |
| `layers.35.mlp.down_proj` | `43.0 MB` | `True` (`0.0` err) | `11.229` | `29.82%` | `0.96 ms` (`46.8 GB/s`) |
| **Sampled Total** | `738.5 MB` | **`True`** | **`11.23`** | **`29.81%`** | **`~50 GB/s`** |

## Quickstart

```bash
pip install git+https://github.com/rookiedev07/Trinello.git
```

```python
import torch
from transformers import AutoModelForCausalLM
import trinello

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype=torch.bfloat16).cuda()
trinello.patch(model)

ref_head = model.get_output_embeddings().weight.detach().clone()
trainer = trinello.TrinelloGRPOTrainer(
    policy_model=model,
    ref_lm_head_weight=ref_head,
    chunk_tokens=1024,
    compress_ref_head=True,
)
```

## Components

- `trinello/fused_ops.py`: Fused Triton RMSNorm, RoPE, and SwiGLU forward and backward kernels.
- `trinello/grpo.py`: Zero-logit chunked-vocab GRPO + KL (Schulman k3 and full-vocab KL) Triton forward and backward kernel.
- `trinello/lossless.py`: Tile-parallel coalesced `uint32` bit-exact lossless BF16 exponent Huffman codec and Triton unpack kernel.
- `trinello/deltanet.py`: SRAM-resident Triton chunkwise WY Gated DeltaNet forward and backward kernel (`C = 16`, strict causality).
- `trinello/patcher.py`: Drop-in `trinello.patch(model)` for Qwen2, Llama, and Mistral models plus `TrinelloGRPOTrainer`.

## Running Tests and Benchmarks

```bash
pytest -v
python benchmarks/bench_qwen_grpo.py
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
