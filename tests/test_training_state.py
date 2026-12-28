import json
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from torch import nn
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import average_checkpoints
import lora
import merge_turbo_delta
import train_t2i_full_joint_cached as full
import train_t2i_lora_cached as cached
import training_utils as tu
from fused_adamw import build_fused_adafactor, build_fused_adamw
from training_config import TrainConfig
from test_training_numerics import tiny_dit


class TrainingState(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_dora_legacy_alpha(self):
        layer = lora.DoRALinear(nn.Linear(8, 6), 4, 2)
        path = str(self.root / "dora.safetensors")
        lora.save_lora({"proj": layer}, path, rank=4, alpha=2)
        with safe_open(path, framework="pt") as f:
            self.assertEqual(f.metadata()["dora_dim"], "1")
        sd = load_file(path)
        self.assertEqual(sd["diffusion_model.proj.alpha"].item(), 2)
        self.assertEqual(lora.lora_spec_from_state(sd)["alpha"], 2)
        sd["diffusion_model.proj.dora_m.weight"] = layer.base.weight.norm(dim=0, keepdim=True)
        path = str(self.root / "legacy.safetensors")
        save_file(sd, path)
        self.assertEqual(lora.load_lora_weights({"proj": layer}, path), 0)
        self.assertEqual(layer.dora_dim, 0)
        x = torch.randn(4, 8)
        torch.testing.assert_close(layer(x), layer.base(x))

    def test_decay_and_guard(self):
        m = lora.DoRALinear(nn.Linear(6, 8), 2, 1)
        cfg = TrainConfig().optim
        cfg.weight_decay = 0.1
        params = lora.lora_parameters({"layer": m})
        with patch.object(tu, "build_lr_scheduler", wraps=tu.build_lr_scheduler) as schedule:
            opt, _ = tu.adapter_optimizer(cfg, params, [m])
            self.assertEqual(schedule.call_args.kwargs["decay_frac"], cfg.lr_decay_frac)
        self.assertEqual(opt.param_groups[-1]["weight_decay"], 0)
        self.assertIs(opt.param_groups[-1]["params"][0], m.dora_m)
        m.dora_m.grad = torch.full_like(m.dora_m, torch.inf)
        self.assertFalse(cached.step_adapters(opt, params, 1, True))
        self.assertFalse(opt.state)
        self.assertIsNone(m.dora_m.grad)

    def test_accumulated_update_and_resume(self):
        for factory in (build_fused_adafactor, build_fused_adamw):
            p = nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
            opt = factory([{"params": [p], "name": "dit"}], lr=0.1)
            totals, skipped = {"dit": torch.zeros(())}, {"n": torch.zeros((), dtype=torch.long)}
            for _ in range(2):
                (p.float().sum() / 2).backward()
            full.update_parameter(opt, p, opt.param_groups[0], "cpu", 1, True, totals, skipped)
            path = self.root / "state.pt"
            tu.save_resume_state(path, step=2, optimizer=opt)
            other = factory([p], lr=0.1)
            self.assertEqual(tu.load_resume_state(path, optimizer=other), 2)
            before = p.detach().clone()
            p.grad = torch.full_like(p, torch.nan)
            full.update_parameter(other, p, other.param_groups[0], "cpu", 1, True, totals, skipped)
            self.assertEqual(skipped["n"], 1)
            self.assertTrue(torch.equal(before, p))
            for k, v in opt.state[p].items():
                torch.testing.assert_close(v, other.state[p][k], atol=0, rtol=0)

    def test_direct_optimizer_restore(self):
        from adafactor_triton import build_triton_adafactor, triton

        for factory, options in ((build_fused_adamw, dict(betas=(0., 0.))),
                                 (build_fused_adamw, dict(betas=(0., 0.), offload_states=True)),
                                 (build_fused_adafactor, {}), (build_triton_adafactor, {})):
            with self.subTest(factory=factory.__name__, options=options):
                p = nn.Parameter(torch.ones(1, 1, dtype=torch.bfloat16,
                                            device=getattr(self, "device", "cpu")))
                opt = factory([p], lr=.01, stochastic_rounding=False, **options)
                # A CUDA host without Triton can still restore a CPU checkpoint.
                source, param = opt, p
                if factory is build_triton_adafactor and p.is_cuda and triton is None:
                    param = nn.Parameter(p.detach().cpu())
                    source = factory([param], lr=.01, stochastic_rounding=False)
                param.grad = torch.full_like(param, 17)
                valid = torch.tensor(True, device=param.device) if factory is build_fused_adafactor else None
                source.step_parameter(param, source.param_groups[0], 0, valid=valid)
                saved = source.state_dict()
                opt.load_state_dict(saved)
                state = opt.state[p]
                self.assertEqual(state.keys(), saved["state"][0].keys())
                for key, original in saved["state"][0].items():
                    value = state[key]
                    if isinstance(value, torch.Tensor):
                        self.assertNotEqual(value.data_ptr(), original.data_ptr())
                        self.assertEqual(value.dtype, original.dtype)
                    if key == "step":
                        self.assertIs(type(value), type(original))
                        self.assertEqual(value, 1)
                    else:
                        self.assertEqual(value.dtype, torch.float32)
                        self.assertEqual(value.item(), 17 if key == "exp_avg" else 289)
                        self.assertEqual(value.device, torch.device("cpu") if opt.offload_states else p.device)
                        if opt.offload_states and p.is_cuda:
                            self.assertTrue(value.is_pinned())

    def test_preview_runtime(self):
        model = nn.Module()
        model.weight = nn.Parameter(torch.ones(1, dtype=torch.uint8), requires_grad=False)
        image = Image.new("RGB", (8, 8))
        ref = self.root / "ref.png"
        image.save(ref)
        for options, expected in (({}, (torch.device("cpu"), torch.bfloat16)),
                                  (dict(device="cpu", dtype=torch.float32), ("cpu", torch.float32))):
            kwargs = dict(res=8, steps=1, guidance=1, seed=1, **options)
            with (patch("sampling.sample", return_value=[image]) as sample,
                  patch("sample_edit.edit_sample", return_value=image) as edit,
                  patch("torch.cuda.is_available", return_value=False),
                  patch("torch.cuda.empty_cache") as empty):
                full.render_previews(model, None, None, ["x"], self.root / "sample.png", **kwargs)
                full.render_edit_previews(model, None, None, [{"src": ref, "instruction": "x"}],
                                          self.root / "edit.png", **kwargs)
                for call in (sample.call_args, edit.call_args):
                    self.assertEqual((call.kwargs["device"], call.kwargs["dtype"]), expected)
                empty.assert_not_called()

    def test_slider_runtime(self):
        import train_slider as slider

        cfg = TrainConfig()
        cfg.runtime.device, cfg.runtime.dtype = "cpu", "float32"
        cfg.paths.output_dir = cfg.paths.ckpt_dir = str(self.root)
        cfg.optim.steps = 0
        cfg.slider.positive, cfg.slider.negative = "warm", "cold"
        cfg.slider.rollouts, cfg.slider.eval_scales = 1, "1"
        cfg.data.resolution = slider.PATCH_SIZE * 8
        sample = Mock(return_value=[Image.new("RGB", (16, 16))])
        encoder = Mock(return_value=(torch.ones(1), torch.ones(1)))
        with patch.object(sys, "argv", ["slider"]), patch.multiple(
                slider, load_config=lambda _: cfg, apply_runtime=Mock(), build_dit=Mock(return_value=nn.Module()),
                build_encoder=Mock(return_value=encoder), build_vae=Mock(return_value=Mock(compression=8)),
                sample=sample, encode_latent=Mock(), patchify=Mock(return_value=torch.ones(1, 1, 4)),
                inject_lora=Mock(return_value={}), adapter_optimizer=Mock(return_value=(Mock(), Mock())),
                save_lora=Mock(), EVAL_PROMPTS=["x"]):
            slider.main()
        self.assertEqual(sample.call_count, 4)
        for call in sample.call_args_list:
            self.assertEqual((call.kwargs["device"], call.kwargs["dtype"]), ("cpu", torch.float32))

    def test_seed_and_slider(self):
        from adafactor_triton import build_triton_adafactor
        from train_slider import slider_step
        p = nn.Parameter(torch.ones(8))
        opt = build_triton_adafactor([p], lr=0.1)
        opt._sr_seed = 123
        with self.assertRaises(ValueError):
            opt.load_state_dict({**opt.state_dict(), "param_groups": [], "_sr_seed": 456})
        self.assertEqual(opt._sr_seed, 123)
        restored = build_triton_adafactor([p], lr=0.1)
        restored.load_state_dict(opt.state_dict())
        self.assertEqual(restored._sr_seed, 123)
        p.grad = torch.ones_like(p)
        with patch("torch.nn.utils.clip_grad_norm_", side_effect=AssertionError):
            slider_step(torch.optim.SGD([p], lr=1), [p], 0)
        self.assertEqual(p.sum(), 0)

    def test_swapped_resume(self):
        cfg = TrainConfig()
        cfg.optim.accum = 2
        cfg.optim.blocks_to_swap = 1
        cfg.optim.optimizer_state = "adafactor"
        cfg.optim.grad_checkpointing = True
        for steps in (2, 4):
            cfg.optim.steps = steps
            model = tiny_dit(getattr(self, "device", "cpu"), torch.float32)
            marker = self.run_trainer(full, cfg, model,
                                      write_manifest=Mock(return_value={"code": {}, "digest": "example"}))
            state = torch.load(self.root / marker["state"], weights_only=True)["optimizer"]
            self.assertTrue(state["state"])
            for values in state["state"].values():
                self.assertEqual(values["step"], steps // 2)
            cfg.paths.resume_from = "auto"

    def test_rotation(self):
        files = [str(self.root / f"lora_step{i:06d}{ext}") for i in range(3)
                 for ext in (".safetensors", ".te.safetensors")]
        for f in files:
            Path(f).touch()
        with patch.object(os, "remove") as remove:
            cached.rotate_adapters(self.root, "lora", 2)
        self.assertCountEqual([c.args[0] for c in remove.call_args_list], files[:2])

    def test_checkpoint_tools(self):
        paths = [str(self.root / f"dit_step{i}.safetensors") for i in range(2)]
        for i, p in enumerate(paths):
            save_file({"w": torch.full((3, 3), float(i))}, p, metadata={"step": str(i)})
        out = str(self.root / "result.safetensors")
        for module, args in [(average_checkpoints, ["--ckpt-dir", str(self.root), "--last", "2"]),
                             (merge_turbo_delta, ["--raw", paths[0], "--turbo", paths[1], "--ft", paths[1]])]:
            with patch.object(sys, "argv", ["tool", *args, "--out", out]), patch.object(
                    os, "replace", wraps=os.replace) as replace:
                module.main()
                replace.assert_called_once_with(out + ".tmp", out)
            with safe_open(out, framework="pt") as f:
                self.assertEqual(f.metadata()["step"], "1")
        a = torch.randn(32, 24)
        with patch.object(torch, "svd_lowrank", wraps=torch.svd_lowrank) as svd:
            b = merge_turbo_delta.low_rank(a, 3, "cpu")
            self.assertEqual(svd.call_args.kwargs["q"], 11)
        torch.manual_seed(13)
        self.assertTrue(torch.equal(b, merge_turbo_delta.low_rank(a, 3, "cpu")))
        self.assertEqual(torch.linalg.matrix_rank(b), 3)

    def run_trainer(self, module, cfg, model, log_every=1, **mocks):
        cfg.runtime.device = getattr(self, "device", "cpu")
        cfg.runtime.dtype = "float32"
        cfg.paths.output_dir = cfg.paths.ckpt_dir = str(self.root)
        cfg.optim.preload_caches = False
        cfg.logging.log_every = log_every
        cfg.logging.ckpt_every = 1
        cfg.data.pad_to_multiple = 8
        cfg.data.skip_ref_cross_attention = True
        cfg.flow.noise_offset = cfg.flow.input_perturbation = 0.25
        cache = self.root / "sample.pt"
        torch.save(dict(z_tgt=torch.randn(4, 64), caption="x", grid_h=2, grid_w=2,
                        llm_text=torch.randn(3, 1, 32)), cache)
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["train"]))
            self.handlers = stack.enter_context(patch("signal.signal"))
            defaults = dict(load_config=lambda _: cfg, apply_runtime=Mock(), home_volume_guard=Mock(),
                            build_dit=Mock(return_value=model), Tracker=Mock(),
                            index_caches=Mock(return_value=({(2, 2): [str(cache)]}, [str(cache)])))
            for key, value in {**defaults, **mocks}.items():
                stack.enter_context(patch.object(module, key, value))
            with patch.object(torch, "load", wraps=torch.load) as read:
                module.main()
            self.assertTrue(read.called)
            for call in read.call_args_list:
                self.assertIs(call.kwargs.get("weights_only"), True)
        return json.loads((self.root / "resume.json").read_text())

    def test_log_interval_after_resume(self):
        cfg = TrainConfig()
        model = tiny_dit("cpu", torch.float32).requires_grad_(True)
        clock = Mock()
        clock.time.return_value = 0

        def loss(dit, **kw):
            clock.time.return_value += 2
            return sum(p.square().sum() for p in dit.parameters() if p.requires_grad)

        for steps in (1, 5):
            cfg.optim.steps = steps
            self.run_trainer(full, cfg, model, log_every=3, time=clock, t2i_training_step=loss,
                             write_manifest=Mock(return_value={"code": {}, "digest": "example"}))
            cfg.paths.resume_from = "auto"
        records = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([(r["step"], r["s_per_step"]) for r in records], [(1, 2), (3, 2), (5, 2)])

    def test_interrupted_accumulation(self):
        for module in (full, cached):
            with self.subTest(module=module.__name__):
                self.root = self.root / module.__name__
                self.root.mkdir()
                cfg = TrainConfig()
                cfg.optim.steps = 6
                cfg.optim.accum = 2
                cfg.optim.nan_guard = True
                cfg.lora.rank = 4
                model = tiny_dit("cpu", torch.float32).requires_grad_(module is full)
                calls = []
                def loss(dit, **kw):
                    calls.append(1)
                    if len(calls) == 1:
                        return torch.tensor(torch.nan)
                    if len(calls) == 2:
                        self.handlers.call_args.args[1](2, None)
                        self.assertFalse(list(self.root.glob("*interrupt*")))
                    return sum(p.square().sum() for p in dit.parameters() if p.requires_grad)
                mocks = dict(t2i_training_step=loss)
                if module is full:
                    mocks["write_manifest"] = Mock(return_value={"code": {}, "digest": "example"})
                marker = self.run_trainer(module, cfg, model, **mocks)
                self.assertEqual(len(calls), 3)
                self.assertIn("interrupt000003", marker["state"])
                state = torch.load(self.root / marker["state"], weights_only=True)
                self.assertEqual(state["scheduler"]["last_epoch"], 2)
                metrics = (self.root / "metrics.jsonl").read_text().splitlines()
                self.assertIsNone(json.loads(metrics[0])["loss"])
                self.assertIsNotNone(json.loads(metrics[1])["loss"])
                self.root = self.root.parent

    def test_te_only_and_dict_score(self):
        cfg = TrainConfig()
        cfg.optim.train_dit = False
        cfg.optim.te_lr = 0.01
        cfg.optim.steps = 1
        cfg.logging.eval_steps = "1"
        cfg.logging.keep_best = 1
        cfg.logging.eval_criteria = "quality:max,error:min"
        encoder = Mock()
        encoder.qwen = nn.Linear(32, 32)
        encoder.side_effect = lambda caps, images: (encoder.qwen(torch.ones(len(caps), 3, 1, 32)),
                                                   torch.ones(len(caps), 3, dtype=torch.bool))
        scores = {"quality": 0.7, "error": 0.2}
        marker = self.run_trainer(full, cfg, tiny_dit("cpu", torch.float32),
                                  build_encoder=Mock(return_value=encoder), build_vae=Mock(),
                                  render_previews=Mock(), load_scorer=Mock(return_value=lambda **kw: scores),
                                  write_manifest=Mock(return_value={"code": {}, "digest": "example"}))
        self.assertEqual(marker["te"], "te_final.safetensors")
        self.assertFalse(list(self.root.glob("dit_*.safetensors")))
        with safe_open(self.root / "te_best_step000001.safetensors", framework="pt") as f:
            self.assertEqual(f.metadata(), {"run_digest": "example", "step": "1"})
        records = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual(records[-1]["eval_score"], scores)
        state = torch.load(self.root / marker["state"], weights_only=True)
        self.assertEqual(state["optimizer"]["param_groups"][-1]["weight_decay"], 0)

    def test_lora_validation_schedule_free(self):
        cfg = TrainConfig()
        cfg.lora.rank = 4
        cfg.optim.steps = 1
        cfg.optim.optimizer = "schedule_free"
        cfg.optim.quantize_base = "fp8"
        cfg.optim.grad_checkpointing = False
        cfg.logging.val_every = 1
        model = tiny_dit("cpu", torch.float32).requires_grad_(False)
        phases = []
        flows = []
        def factory(name, params, lr, **kw):
            opt = torch.optim.AdamW(params, lr=lr, **kw)
            opt.train = lambda: phases.append("train")
            opt.eval = lambda: phases.append("eval")
            return opt
        def step(dit, **kw):
            flow = kw["flow_cfg"]
            flows.append((phases[-1], flow.noise_offset, flow.input_perturbation))
            return sum(p.square().sum() for p in dit.parameters() if p.requires_grad)
        with patch.object(tu, "build_optimizer", factory), patch.object(
                tu, "build_lr_scheduler", side_effect=AssertionError):
            self.run_trainer(cached, cfg, model, t2i_training_step=step)
        self.assertEqual(flows[0], ("train", 0.25, 0.25))
        self.assertEqual(set(flows[1:]), {("eval", 0., 0.)})
        self.assertFalse(model.gradient_checkpointing)
        self.assertEqual(model.pad_to_multiple, 8)
        self.assertTrue(model.skip_ref_cross_attention)
