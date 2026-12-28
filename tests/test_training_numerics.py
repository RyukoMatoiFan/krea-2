import unittest
from unittest.mock import patch

import torch
from torch import nn

import lora
import mmdit
import training_utils as tu
from convrot_int4 import ConvRotInt4Linear, quantize_int4_groups
from convrot_int8 import ConvRotInt8Linear
from fused_adamw import build_fused_adamw, copy_stochastic_
from quantize import Fp8Linear
from scheduler import get_schedule_for_seqlen
from timestep_weights import _table, empirical_timestep_weight
from train_t2i import t2i_training_step, edit_training_step
from training_config import FlowConfig


def tiny_dit(device, dtype):
    config = mmdit.SingleMMDiTConfig(64, 32, 32, 2, 2, 1, 2, 16, txtheads=2, txtkvheads=2)
    return mmdit.SingleStreamDiT(config).to(device=device, dtype=dtype)


class Numerics(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        torch.manual_seed(123)

    def test_patch_noise(self):
        def sample(offset):
            return tu.noise_with_offset((512, 3, 64), offset, generator=torch.Generator().manual_seed(7))

        shift = sample(1) - sample(0)
        self.assertLess(abs(shift.mean().item()), 0.04)
        self.assertGreater(shift.std().item(), 0.95)
        torch.testing.assert_close(shift, shift[:, :1, ::4].repeat_interleave(4, -1).expand_as(shift))
        for fn in (t2i_training_step, edit_training_step):
            z = torch.zeros(2, 4, 64)
            extra = dict(refs=[z], ref_grids=[(2, 2)]) if fn is edit_training_step else {}
            model = nn.Linear(64, 64)
            seen = []
            model.forward = lambda **kw: seen.append(kw["img"]) or kw["img"]
            for _ in range(2):
                fn(model, z0=z, grid_h=2, grid_w=2, context=torch.ones(2, 3, 1, 32),
                   text_mask=torch.ones(2, 3, dtype=torch.bool), schedule=None, t_override=0.5,
                   flow_cfg=FlowConfig(noise_offset=1, input_perturbation=0.2),
                   generator=torch.Generator().manual_seed(8), **extra)
            torch.testing.assert_close(*seen, rtol=0, atol=0)

    def test_schedule_and_ema(self):
        t = torch.tensor([1., 0.])
        self.assertTrue(torch.equal(get_schedule_for_seqlen(16)(t), t))
        self.assertLessEqual(tu.timestep_weight(t, "sigma_sqrt").max(), 400.)
        opt = torch.optim.AdamW([nn.Parameter(t)], lr=1.)
        tu.build_lr_scheduler(opt, scheduler="constant", warmup=4, total_steps=10)
        self.assertEqual(opt.param_groups[0]["lr"], 0.25)
        ema = tu.EmaModel({"x": t}, 0.9)
        ema.load_state_dict({"shadow": {"x": t.to(self.device, torch.bfloat16)}})
        self.assertEqual(ema.shadow["x"].device.type, "cpu")
        self.assertEqual(ema.shadow["x"].dtype, torch.float32)
        with self.assertRaises(ValueError):
            ema.load_state_dict({"shadow": {}})
        _table.cache_clear()
        for dtype in (torch.float32, torch.float32, torch.float64):
            empirical_timestep_weight(t.to(self.device, dtype))
        self.assertEqual(_table.cache_info().hits, 1)

    def test_adam_and_rounding(self):
        p = nn.Parameter(torch.ones(8, device=self.device, dtype=torch.bfloat16))
        opt = build_fused_adamw([p], lr=0.01)
        for g in (1, 0):
            p.grad = torch.full_like(p, g)
            opt.step_parameter(p, opt.param_groups[0], 0)
            st = opt.state[p]
            self.assertEqual(st["exp_avg"].dtype, torch.float32)
            self.assertEqual(st["exp_avg_sq"].dtype, torch.float32)
            if g:
                old = st["exp_avg_sq"].clone()
        self.assertTrue(torch.equal(st["exp_avg_sq"], old * 0.999))
        x = torch.tensor([0x7fffffff, -1], device=self.device, dtype=torch.int32).view(torch.float)
        y = x.bfloat16()
        copy_stochastic_(y, x)
        self.assertTrue(y.isnan().all())

    def test_adapters(self):
        for name in ("lora", "loha", "lokr", "dora", "oft", "boft"):
            with self.subTest(name=name):
                base = nn.Linear(64, 32, device=self.device, dtype=torch.bfloat16)
                m = lora._adapter_cls(name)(base, 4, 2).bfloat16()
                x = torch.randn(2, 5, 64, device=self.device, dtype=torch.bfloat16)
                if name == "boft":
                    self.assertEqual(m.perm.device, x.device)
                    self.assertEqual(m.unperm.device, x.device)
                if name == "dora":
                    self.assertEqual(m.dora_m.shape, (32, 1))
                    m.dora_m.data.mul_(1.5)
                    m.scale_mul = 0
                    self.assertTrue(torch.equal(m(x), base(x)))
                    m.scale_mul = -1
                    w = base.weight.float()
                    expected = w * (2 - m.dora_m.float() / w.norm(dim=1, keepdim=True))
                    self.assertTrue(torch.equal(m(x), nn.functional.linear(x, expected.bfloat16(), base.bias)))
                if name == "lokr":
                    m.float()
                    m.lokr_B1.data.normal_()
                    xf = x.float()
                    ref = base(xf) + 0.5 * (xf @ torch.kron(m.lokr_A, m.lokr_B1 @ m.lokr_B2).T)
                    torch.testing.assert_close(m(xf), ref, atol=2e-5, rtol=2e-5)
                    m.bfloat16()
                m(x).float().square().mean().backward()
                for p in lora.adapter_tensors(m).values():
                    self.assertTrue(p.grad.isfinite().all())

    def test_quantized_swap_and_ste(self):
        model = tiny_dit(self.device, torch.bfloat16)
        for cls in (ConvRotInt4Linear, ConvRotInt8Linear, Fp8Linear):
            layer = cls(nn.Linear(64, 64, device=self.device, dtype=torch.bfloat16))
            self.assertFalse(any(p.requires_grad for p in layer.parameters()))
            model.blocks = nn.ModuleList([layer])
            model.enable_block_swap(1, self.device)
            self.assertGreaterEqual(len(layer.state_dict()), 3)
            self.assertTrue(all(t.device.type == "cpu" for t in layer.state_dict().values()))
            x = torch.randn(32, 64, device=self.device, dtype=torch.bfloat16, requires_grad=True)
            out = layer(x)
            self.assertTrue(all(t.device == x.device for t in layer.state_dict().values()))
            out.sum().backward()
            self.assertTrue(x.grad.isfinite().all())
            if cls is Fp8Linear:
                weight = layer.weight_fp8.bfloat16() * layer.scale
                torch.testing.assert_close(x.grad, torch.ones_like(out) @ weight)
            model._swap_offload(layer)
            self.assertTrue(all(t.device.type == "cpu" for t in layer.state_dict().values()))
        _, scales, _ = quantize_int4_groups(torch.ones(2, 64), meta_dtype=torch.float16)
        self.assertTrue((scales > 0).all())

    def test_modulation(self):
        model = tiny_dit(self.device, torch.bfloat16)
        model.pad_to_multiple = 16
        args = (torch.randn(2, 8, 64), torch.randn(2, 3, 1, 32), torch.rand(2),
                torch.zeros(2, 11, 3), torch.ones(2, 11, dtype=torch.bool))
        args = [v.to(self.device, torch.bfloat16 if v.is_floating_point() else v.dtype) for v in args]
        block = model.blocks[0]
        forward = block.forward

        def reference(x, vec, freqs, mask, band):
            self.assertEqual(vec.shape, (2, 2, 384))
            full = vec[:, :1].expand(-1, x.size(1), -1).clone()
            full[:, 3:7] = vec[:, 1:]
            return forward(x, full, freqs, mask)

        result = model(*args, ref_len=4, ref_lens=[2, 2])
        with patch.object(block, "forward", reference):
            expected = model(*args, ref_len=4, ref_lens=[2, 2])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        result.float().sum().backward()
        self.assertTrue(model.tproj[1].weight.grad.isfinite().all())

    def test_padded_reference_attention(self):
        model = tiny_dit(self.device, torch.float32)
        model.skip_ref_cross_attention = True
        model.pad_to_multiple = 256
        mask = torch.ones(1, 140, dtype=torch.bool, device=self.device)
        mask[:, 3:128] = False
        img = torch.randn(1, 12, 64, device=self.device)
        context = torch.randn(1, 128, 1, 32, device=self.device)
        pos = torch.zeros(1, 140, 3, device=self.device)

        def inspect(q, k, v, *, block_mask, **kwargs):
            self.assertEqual(q.shape[-2], 256)
            for key, expected in ((2, True), (3, False), (130, True), (133, False),
                                  (139, True), (140, False)):
                self.assertEqual(bool(block_mask.mask_mod(0, 0, 128, key)), expected)
            return v

        with patch.object(mmdit, "_flex", side_effect=inspect) as flex:
            out = model(img, context, img.new_ones(1), pos, mask, ref_len=8, ref_lens=[4, 4])
        self.assertEqual(flex.call_count, len(model.blocks))
        self.assertEqual(out.shape, img.shape)

    def test_attention(self):
        mask = torch.ones(2, 256, dtype=torch.bool)
        mask[0, 3:128] = False
        mask[:, 140:] = False
        bm = mmdit.ref_block_mask(128, [4, 4], 4, 256, "cpu", mask)
        def allowed(b, q, k):
            return bool(bm.mask_mod(b, 0, q, k))
        self.assertFalse(allowed(0, 128, 132))
        self.assertTrue(allowed(0, 128, 131))
        self.assertFalse(allowed(0, 128, 3))
        self.assertTrue(allowed(1, 128, 3))
        self.assertFalse(allowed(1, 129, 141))
        for dtype, attn_mask in ((torch.float32, None), (torch.bfloat16, mask[:1, None, None, :4])):
            x = torch.ones(1, 1, 4, 32, dtype=dtype, device=self.device)
            with patch.object(mmdit, "sdpa_kernel", side_effect=AssertionError):
                mmdit.attention(x, x, x, mask=None if attn_mask is None else attn_mask.to(self.device))
