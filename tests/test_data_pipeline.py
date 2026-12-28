import io
import json
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tempdirs import TemporaryDirectory

import torch
from PIL import Image

import build_edit_manifest
import build_eval_set
import build_train_list
import data_io
import precache_edit
import precache_style
import precache_t2i
import prepare_retention
import recaption_nl as caption
import resize_corpus
from training_config import TrainConfig


def cli(module, *args):
    with patch.object(sys, "argv", [module.__name__, *map(str, args)]):
        module.main()


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_atomic_output_cleanup(self):
        target = self.root / "manifest"
        target.write_text("original")
        with self.assertRaises(KeyboardInterrupt):
            with data_io.atomic_output(target) as tmp:
                Path(tmp).write_text("partial")
                raise KeyboardInterrupt
        with patch.object(data_io.os, "replace", side_effect=OSError), self.assertRaises(OSError):
            data_io.atomic_text(target, "new")
        self.assertEqual(target.read_text(), "original")
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_indices(self):
        src, manifest, train = (self.root / p for p in ("src", "manifest", "train"))
        src.write_text('\n{"text":""}\n\n{"text":"a"}\n{"text":"b"}\n')
        cli(build_edit_manifest, "--sft", src, "--out", manifest, "--limit", 1)
        record = json.loads(manifest.read_text())
        self.assertEqual(record["target"], "train/000001_tgt.jpg")
        manifest.write_text("\n" + json.dumps(record) + "\n\n" + json.dumps(record))
        indices = self.root / "eval_holdout_indices.json"
        for k, expected in [(0, []), (1, [1]), (2, [0, 1])]:
            cli(build_eval_set, "--manifest", manifest, "--data-root", self.root,
                "--out-dir", self.root, "--per-type", k)
            self.assertEqual(json.loads(indices.read_text()), expected)
            cli(build_train_list, "--manifest", manifest, "--out", train, "--exclude", indices)
            self.assertEqual(set(json.loads(train.read_text())),
                             {f"{i:06d}.pt" for i in range(2) if i not in expected})

    def test_cache_identity_and_orientation(self):
        source = self.root / "nested" / "a.jpg"
        source.parent.mkdir()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (4, 8)).save(source, exif=exif)
        self.assertEqual(data_io.read_rgb(source).size, (8, 4))
        self.assertEqual(precache_t2i.relative_key(source, self.root), "nested/a.jpg")
        for mod in (precache_t2i, precache_style, precache_edit):
            def sig(refs, text):
                return mod._payload_sig(source, refs, text, 32, True)
            self.assertNotEqual(sig([], "a"), sig([], "b"))
            self.assertNotEqual(sig([source], "a"), sig([], "a"))
        for done, failed in ((0, 1), (12, 11)):
            with self.assertRaises(SystemExit):
                data_io.check_failures(done, failed, final=True)

    def test_cache_reuse(self):
        root = self.root
        Image.new("RGB", (16, 16)).save(root / "a.png")
        manifest = root / "input.jsonl"
        manifest.write_text('\n{"target":"a.png","refs":["a.png"],"caption":"a"}')
        cfg = TrainConfig()
        cfg.data.img_ext = "png"
        cfg.data.resolution = 16
        cfg.data.prebuilt_json = False
        cfg.paths.data_root = str(root)
        cfg.runtime.device = "cpu"
        for mod in (precache_t2i, precache_style, precache_edit):
            cfg.paths.cache_dir = str(root / mod.__name__)
            args = [] if mod == precache_t2i else ["--manifest", manifest]
            enc = Mock(return_value=(torch.ones(1, 2, 1, 1), torch.ones(1, 2, dtype=torch.bool)))
            with patch.multiple(mod, load_config=Mock(return_value=cfg), apply_runtime=Mock(),
                                build_vae=Mock(), build_encoder=Mock(return_value=enc),
                                encode_latent=Mock(return_value=torch.zeros(1, 16, 2, 2))):
                cli(mod, *args)
                with patch.object(torch, "load", wraps=torch.load) as load:
                    cli(mod, *args)
                    self.assertIs(load.call_args.kwargs["weights_only"], True)
                self.assertEqual(enc.call_count, 1)

    def test_atomic_writers(self):
        dst = self.root / "same.pt"
        replace = os.replace
        def retry(src, dest):
            if swap.call_count == 1:
                raise PermissionError()
            replace(src, dest)

        with patch.object(os, "replace", side_effect=retry) as swap:
            data_io.atomic_text(self.root / "retry.txt", "a")
            self.assertEqual(swap.call_count, 2)
            self.assertEqual((self.root / "retry.txt").read_text(), "a")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda i: precache_t2i.atomic_save({"i": i}, str(dst)), range(12)))
        self.assertIn(torch.load(dst, weights_only=True)["i"], range(12))
        path = self.root / "x.webp"
        path.with_suffix(".txt").write_text("tags")
        events = []
        def swap(src, dest):
            events.append(Path(dest).name)
            replace(src, dest)
        with patch.object(os, "replace", side_effect=swap):
            self.assertTrue(caption.write_caption(str(path), "caption"))
        self.assertEqual(events[-2:], ["x.txt", "x.tags.txt"])
        self.assertEqual(path.with_suffix(".tags.txt").read_text(), "tags")
        self.assertTrue(caption.write_caption(str(self.root / "y.webp"), "new"))
        self.assertTrue((self.root / "y.tags.txt").exists())

    def test_retention_and_resize(self):
        out = self.root / "out"
        for folder in ("a", "b"):
            (self.root / folder).mkdir()
            rel = folder + "/shared.png"
            Image.new("RGB", (8, 8)).save(self.root / rel)
            result = prepare_retention.process((rel, folder, self.root, out, "r", 8, 16, 80, 2))
            self.assertEqual(result[0], "ok")
        self.assertEqual(len(list(out.rglob("*.webp"))), 2)
        self.assertEqual({p.read_text().strip() for p in out.rglob("*.txt")}, {"a", "b"})
        src = Path(resize_corpus.shard_dir(self.root, 1))
        src.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(src / "1.png")
        job = (1, self.root, out, 8, 16, 80)
        self.assertEqual(resize_corpus.process(job)[0], "ok")
        self.assertEqual(resize_corpus.process(job)[0], "skip")
        self.assertFalse(list(out.rglob("*.tmp")))

    def test_caption_validation_and_workers(self):
        for arg in (("--url", "file:///test"), ("--fraction", 0), ("--fraction", -1)):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                cli(caption, "--images", self.root, "--model", "unused", "--dry-run", *arg)
        with patch.object(caption, "caption_ollama", return_value="new"):
            paths = [str(self.root / f"{i}.webp") for i in range(20)]
            self.assertEqual(caption.run_ollama(paths, NS(workers=4))[0], 20)
        bad = self.root / "bad.webp"
        bad.write_bytes(b"bad")
        good = self.root / "good.webp"
        Image.new("RGB", (8, 8)).save(good)
        proc, model = Mock(), Mock()
        class Inputs(dict):
            input_ids = [[1]]
            def to(self, device):
                return self
        proc.return_value = Inputs()
        proc.batch_decode.return_value = ["ok"]
        model.generate.return_value = [[1, 2]]
        fake = NS(AutoModelForImageTextToText=Mock(), AutoProcessor=Mock())
        fake.AutoProcessor.from_pretrained.return_value = proc
        fake.AutoModelForImageTextToText.from_pretrained.return_value.eval.return_value = model
        with patch.dict(sys.modules, {"transformers": fake}):
            args = NS(batch=2, model="mock", side=8, prompt="", max_new_tokens=8)
            self.assertEqual(caption.run_transformers([str(bad), str(good)], args)[0], 1)
        self.assertEqual(good.with_suffix(".txt").read_text().strip(), "ok")
        self.assertFalse(bad.with_suffix(".txt").exists())
