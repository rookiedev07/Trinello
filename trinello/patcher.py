import sys
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

from trinello.fused_ops import (
    TrinelloRMSNorm,
    trinello_apply_rotary_pos_emb,
    trinello_rmsnorm,
    trinello_swiglu_act,
)
from trinello.grpo import trinello_fused_grpo_kl_loss
from trinello.lossless import CompressedBF16Tensor, compress_bf16_lossless


def _trinello_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(trinello_swiglu_act(self.gate_proj(x), self.up_proj(x)))


def _trinello_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6))
    return trinello_rmsnorm(hidden_states, self.weight, eps)


def patch(model: nn.Module, rmsnorm: bool = True, swiglu: bool = True, rope: bool = True) -> dict:
    counts = {"rmsnorm": 0, "swiglu": 0, "rope_modules": 0}
    for mod in model.modules():
        cls_name = mod.__class__.__name__.lower()
        if rmsnorm and "rmsnorm" in cls_name and hasattr(mod, "weight") and not isinstance(mod, TrinelloRMSNorm):
            mod.forward = types.MethodType(_trinello_rmsnorm_forward, mod)
            counts["rmsnorm"] += 1
        if swiglu and hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj"):
            mod.forward = types.MethodType(_trinello_mlp_forward, mod)
            counts["swiglu"] += 1
    if rope:
        for mod_name in list(sys.modules.keys()):
            if any(k in mod_name for k in ("modeling_qwen2", "modeling_llama", "modeling_mistral")):
                m_obj = sys.modules.get(mod_name)
                if m_obj is not None and hasattr(m_obj, "apply_rotary_pos_emb"):
                    setattr(m_obj, "apply_rotary_pos_emb", trinello_apply_rotary_pos_emb)
                    counts["rope_modules"] += 1
    return counts


class TrinelloGRPOTrainer:
    def __init__(
        self,
        policy_model: nn.Module,
        ref_lm_head_weight: torch.Tensor,
        beta_kl: float = 0.04,
        clip_eps: float = 0.2,
        full_kl: bool = False,
        chunk_tokens: int = 1024,
        compress_ref_head: bool = True,
        use_triton: bool = True,
    ):
        self.policy_model = policy_model
        self.beta_kl = beta_kl
        self.clip_eps = clip_eps
        self.full_kl = full_kl
        self.chunk_tokens = chunk_tokens
        self.use_triton = use_triton
        dev = ref_lm_head_weight.device
        if compress_ref_head and ref_lm_head_weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            self.ref_head: torch.Tensor | CompressedBF16Tensor = compress_bf16_lossless(
                ref_lm_head_weight.detach().to(torch.bfloat16), tile_n=64
            ).to(dev)
        else:
            self.ref_head = ref_lm_head_weight.detach()

    def _extract_backbone_hidden(self, model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        base = getattr(model, "model", getattr(model, "transformer", None))
        if base is not None:
            out = base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return model(input_ids)

    def _get_lm_head_weight(self, model: nn.Module) -> torch.Tensor:
        if hasattr(model, "get_output_embeddings") and model.get_output_embeddings() is not None:
            return model.get_output_embeddings().weight
        if hasattr(model, "lm_head"):
            return model.lm_head.weight
        raise AttributeError("Model has no lm_head or get_output_embeddings().")

    def compute_loss_from_hidden(
        self,
        h_pol: torch.Tensor,
        h_ref: torch.Tensor,
        targets: torch.Tensor,
        old_logps: torch.Tensor,
        advantages: torch.Tensor,
    ):
        w_pol = self._get_lm_head_weight(self.policy_model)
        return trinello_fused_grpo_kl_loss(
            h_pol,
            w_pol,
            h_ref,
            self.ref_head,
            targets,
            old_logps,
            advantages,
            beta_kl=self.beta_kl,
            clip_eps=self.clip_eps,
            full_kl=self.full_kl,
            chunk_tokens=self.chunk_tokens,
            use_triton=self.use_triton,
        )

    def step(
        self,
        input_ids: torch.Tensor,
        h_ref_shifted: torch.Tensor,
        old_logps: torch.Tensor,
        advantages: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        attention_mask: torch.Tensor | None = None,
        max_grad_norm: float = 1.0,
    ) -> dict:
        optimizer.zero_grad(set_to_none=True)
        h_full = self._extract_backbone_hidden(self.policy_model, input_ids, attention_mask=attention_mask)
        h_pol = h_full[:, :-1, :].reshape(-1, h_full.size(-1)).contiguous()
        targets = input_ids[:, 1:].reshape(-1).contiguous()
        h_ref = h_ref_shifted.reshape(-1, h_full.size(-1)).contiguous()
        old_lp = old_logps.reshape(-1).contiguous()
        adv = advantages.reshape(-1).contiguous()

        loss, kl = self.compute_loss_from_hidden(h_pol, h_ref, targets, old_lp, adv)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), max_grad_norm)
        optimizer.step()
        return {"loss": float(loss.detach().item()), "kl": float(kl.detach().item())}
