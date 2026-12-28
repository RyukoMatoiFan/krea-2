import argparse
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tempdirs import TemporaryDirectory

import click
import torch
from PIL import Image
from torch import nn

import eval_t2i
import inference
import loading
import lora
import mmdit
import sample
import sample_edit
import sampling
from encoder import Qwen3VLConditioner
from test_training_numerics import tiny_dit
from training_config import TrainConfig


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_padding_and_unmasked_attention(self):
        model = tiny_dit("cpu", torch.float32).eval()
        model.skip_ref_cross_attention = False
        args = (torch.randn(1, 4, 64), torch.randn(1, 4, 1, 32),
                torch.ones(1), torch.zeros(1, 8, 3), torch.ones(1, 8, dtype=torch.bool))
        block = model.blocks[0]
        with patch.object(block, "forward", wraps=block.forward) as call:
            model.pad_to_multiple = 8
            model(*args)
            self.assertIsNone(call.call_args.args[3])
            model.skip_ref_cross_attention = True
            with patch.object(mmdit, "ref_block_mask", return_value=None) as ref:
                model(*args, ref_len=2, ref_lens=[1, 1])
                self.assertIsNone(ref.call_args.args[-1])
            model.pad_to_multiple = 16
            with patch.object(torch.Tensor, "all", side_effect=AssertionError("unexpected sync")):
                model(*args)
            mask = call.call_args.args[3]
            self.assertEqual(mask.flatten().tolist(), [True] * 8 + [False] * 8)

    def test_adapters_keep_fp32(self):
        with TemporaryDirectory() as tmp:
            for variant in ("oft", "boft", "dora"):
                path = os.path.join(tmp, variant + ".safetensors")
                adapters = lora.inject_lora(tiny_dit("cpu", torch.bfloat16), 4, variant=variant)
                lora.save_lora(adapters, path, rank=4, alpha=4)
                loaded = lora.load_lora(tiny_dit("cpu", torch.bfloat16), path)
                for module in loaded.values():
                    for tensor in lora.adapter_tensors(module).values():
                        self.assertEqual(tensor.dtype, torch.float32)
                        self.assertEqual(tensor.device, module.base.weight.device)
                    module(torch.ones(1, module.base.in_features, dtype=torch.bfloat16))

    def test_te_weights(self):
        qwen = nn.Module()
        qwen.q_proj = nn.Linear(8, 8)
        with TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "te.safetensors")
            lora.save_lora(lora.inject_lora_te(qwen, 2), path, rank=2, alpha=2, key_prefix="text_encoder")
            target = nn.Module()
            target.q_proj = nn.Linear(8, 8).bfloat16()
            with patch.object(loading, "load_file", return_value=target.state_dict()) as load:
                loading.apply_te_weights(NS(qwen=target), NS(te_ckpt="full", te_lora=path, te_lora_scale=.4))
                load.assert_called_once_with("full")
            self.assertEqual(target.q_proj.scale_mul, .4)
            self.assertEqual(target.q_proj.lora_A.dtype, torch.float32)

    def test_sampling_precision_and_dropout(self):
        for size in (0, -1):
            with self.assertRaises(ValueError):
                sampling.roundup(size, 16, "width")
        vae = nn.Linear(1, 1)
        vae.channels = 3
        vae.compression = 1
        vae.decode = Mock(side_effect=lambda z: z)
        contexts = []
        def velocity(**kw):
            self.assertEqual(kw["img"].dtype, torch.bfloat16)
            contexts.append(kw["context"])
            return torch.full_like(kw["img"], 0.001)
        model = Mock(config=NS(patch=1), side_effect=velocity)
        encoder = Mock(return_value=(torch.ones(1, 2, 1, 1), torch.ones(1, 2, dtype=torch.bool)))
        sampling.sample(model, vae, encoder, ["p"], device="cpu", width=2, height=2, steps=4,
                        images=[object()])
        self.assertEqual(encoder.call_count, 1)
        self.assertTrue(all(not t.any() for t in contexts[1::2]))
        latent = vae.decode.call_args.args[0]
        noise = torch.randn(1, 3, 2, 2, generator=torch.Generator().manual_seed(0), dtype=torch.bfloat16)
        torch.testing.assert_close(latent, noise.float() - torch.tensor(.001).bfloat16().float())
        with patch.object(sample_edit, "encode_latent", return_value=noise.float()):
            sample_edit.edit_sample(model, vae, encoder, "p", [Image.new("RGB", (2, 2))] * 2,
                                    device="cpu", width=2, height=2, steps=4)
        self.assertEqual(model.call_args.kwargs["ref_lens"], [4, 4])
        torch.testing.assert_close(vae.decode.call_args.args[0], latent)

    def test_custom_vae(self):
        cfg = TrainConfig()
        cfg.runtime.hf_offline = True
        factory = Mock(return_value=NS(latents_mean=[0], latents_std=[1]))
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "diffusers": NS(AutoencoderKLQwenImage=NS(from_pretrained=factory))}):
            Path(tmp, "config.json").write_text("{}")
            for path, sub in (("org/model", "vae"), (tmp, None)):
                cfg.paths.vae_id = path
                loading.build_vae(cfg, "cpu", torch.float32)
                factory.assert_called_with(path, subfolder=sub, local_files_only=True)

    def test_multimodal_rows(self):
        class Inputs(dict):
            def to(self, device):
                return self
        enc = Qwen3VLConditioner.__new__(Qwen3VLConditioner)
        nn.Module.__init__(enc)
        enc.system_prompt = ""
        enc.prompt_template_encode_start_idx = 2
        enc.select_layers = [0]
        v = enc.VISION_START_TOKEN_ID
        ids = torch.tensor([[2, v, 4, 5], [2, 3, v, 6], [2, 3, 7, 8]])
        enc._mm_processor = Mock(return_value=Inputs(input_ids=ids, attention_mask=torch.ones_like(ids)))
        enc.qwen = Mock(device="cpu", return_value=NS(hidden_states=[ids[..., None]]))
        enc.qwen.parameters.return_value = []
        h, mask = enc._forward_mm(["a", "b", "c"], [[1], [2], []])
        self.assertEqual(h[:, 0, 0, 0].tolist(), [v, v, 7])
        self.assertEqual(mask.sum(1).tolist(), [3, 2, 2])
        with patch.object(enc, "forward", return_value="text"):
            self.assertEqual(enc._forward_mm(["p"], [[]]), "text")

    def test_cli_and_presets(self):
        for name in ("raw", "turbo"):
            with patch.dict(inference.checkpoints, {"oss_" + name: None}):
                with self.assertRaisesRegex(click.ClickException, "OSS_" + name.upper()):
                    inference._pipeline(checkpoint="oss_" + name)
        for mod, extra in [(sample, ["--prompt", "p"]), (sample_edit, ["--prompt", "p", "--ref", "a"]),
                           (eval_t2i, ["--batch-size", "2"])]:
            with ExitStack() as stack:
                args = ["cli", "--te-ckpt", "te", "--te-lora", "adapter", "--preset", "turbo"] + extra
                if mod != eval_t2i:
                    args.extend(["--lora-scale", ".25"])
                stack.enter_context(patch.object(sys, "argv", args))
                parser = stack.enter_context(patch.object(mod, "apply_preset", side_effect=StopIteration))
                with self.assertRaises(StopIteration):
                    mod.main()
                cfg, opts = parser.call_args.args
                self.assertEqual((opts.te_ckpt, opts.te_lora, opts.te_lora_scale), ("te", "adapter", 1.))
                self.assertEqual(opts.batch_size if mod == eval_t2i else opts.lora_scale,
                                 2 if mod == eval_t2i else .25)
                loading.apply_preset(cfg, opts)
                self.assertEqual((opts.steps, opts.guidance, opts.mu), (8, 0, 1.15))
        ap = argparse.ArgumentParser()
        loading.add_inference_options(ap)
        opts = ap.parse_args(["--preset", "raw", "--steps", "12", "--base", "custom"])
        loading.apply_preset(cfg, opts)
        self.assertEqual((opts.steps, opts.guidance, cfg.paths.dit_repo), (12, 3.5, "custom"))

    def test_eval_batch_seeds(self):
        opts = NS(batch_size=4, width=8, height=8, seed=10, steps=2, guidance=0, mu=None)
        with patch.object(eval_t2i, "sample", side_effect=lambda *a, **k: a[3]) as render:
            prompts = list(range(9))
            self.assertEqual(eval_t2i.gen(None, None, None, prompts, opts, "cpu", torch.float32), prompts)
            self.assertEqual([c.kwargs["seed"] for c in render.call_args_list], [10, 14, 18])
