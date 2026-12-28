"""FP8 quantization of the frozen LoRA base to reduce resident weight memory.

For a LoRA fine-tune the DiT base is frozen — only the adapters train — so its weights can be
stored in 8-bit (e4m3) and dequantized on the fly in the forward. ``quantize_dit_fp8`` replaces the
transformer blocks' ``nn.Linear`` (the attention + MLP bulk) with :class:`Fp8Linear`; the small
input/output/text-fusion stages stay bf16 (sensitive, negligible VRAM).

Composes with block-swap and gradient checkpointing: the fp8 weight + scale are stored as
``requires_grad=False`` Parameters, so ``enable_block_swap`` (which pages ``.parameters()``) moves
them CPU<->GPU exactly like a bf16 base weight, and ``skip_trainable=True`` keeps the trainable
adapters resident. Gradients only ever touch the bf16 adapters, so the fp8 path never hits the
PyTorch fp8-norm / grad-clip limitations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

E4M3_MAX = 448.0  # max representable magnitude of float8_e4m3fn


@torch.library.custom_op("krea::fp8_linear", mutates_args=())
def fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
               bias: torch.Tensor | None) -> torch.Tensor:
    return F.linear(x, weight.to(x.dtype) * scale.to(x.dtype),
                    bias.to(x.dtype) if bias is not None else None)


@fp8_linear.register_fake
def _fp8_fake(x, weight, scale, bias):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _fp8_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[2])


def _fp8_backward(ctx, grad):
    weight, scale = ctx.saved_tensors
    return grad @ (weight.to(grad.dtype) * scale.to(grad.dtype)), None, None, None


fp8_linear.register_autograd(_fp8_backward, setup_context=_fp8_setup)


class Fp8Linear(nn.Module):
    """Frozen ``nn.Linear`` with the weight in fp8 (e4m3) + a per-output-row scale.

    ``y = (W_fp8.to(x.dtype) * scale) @ x^T (+ bias)`` — dequantized per forward, the temporary bf16
    weight freed straight after. Exposes ``in_features`` / ``out_features`` / ``weight`` so it drops
    in as a LoRALinear base.
    """

    is_quant_linear = True

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.data.float()                                   # (out, in)
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / E4M3_MAX   # (out, 1)
        wq = (w / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        self.weight_fp8 = nn.Parameter(wq, requires_grad=False)
        self.scale = nn.Parameter(scale.to(torch.bfloat16), requires_grad=False)
        self.bias = (nn.Parameter(lin.bias.data.clone(), requires_grad=False)
                     if lin.bias is not None else None)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    @property
    def weight(self) -> torch.Tensor:  # device/dtype probe for LoRALinear
        return self.weight_fp8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_linear(x, self.weight_fp8, self.scale, self.bias)


def quantize_dit_fp8(dit) -> int:
    """Replace the transformer blocks' ``nn.Linear`` (attn + MLP) with :class:`Fp8Linear` in place.

    Leaves ``first`` / ``last`` / text-fusion / time-MLP in bf16. Returns the number of layers
    quantized. Call BEFORE ``inject_lora`` (the adapters then wrap the fp8 bases).
    """
    targets = []
    for block in dit.blocks:
        for mod in block.modules():
            for name, child in mod.named_children():
                if isinstance(child, nn.Linear):
                    targets.append((mod, name, child))
    for mod, name, child in targets:
        setattr(mod, name, Fp8Linear(child))
    return len(targets)


def quantize_frozen_linears_fp8(module: nn.Module) -> int:
    """Replace every frozen descendant ``nn.Linear`` with :class:`Fp8Linear`."""
    targets = []
    for parent in module.modules():
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear):
                if any(p.requires_grad for p in child.parameters()):
                    raise ValueError(
                        f"cannot FP8-quantize trainable Linear {type(parent).__name__}.{name}")
                targets.append((parent, name, child))
    for parent, name, child in targets:
        setattr(parent, name, Fp8Linear(child))
    return len(targets)
