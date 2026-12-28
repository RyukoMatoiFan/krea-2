import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from tempdirs import TemporaryDirectory

from PIL import Image

import dashboard


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "prompts.json").write_text('{"0":"test"}')
        for k, color in enumerate(("red", "blue")):
            Image.new("RGB", (36, 12), color).save(self.root / f"step{k}.webp")

    def request(self, path):
        h = object.__new__(dashboard.Handler)
        h.path = path
        h.samples_dir = h.run = str(self.root)
        h.base_dir = None
        h.total = 0
        h._send = Mock()
        h.do_GET()
        return h._send.call_args.args

    def test_offline(self):
        page = self.request("/")[1]
        self.assertNotRegex(page, r"://|<script\s+src|cdn\.")
        for token in ("<svg", "<polyline", "val_loss", "lr", "dop", "eval_score", "esc(step"):
            self.assertIn(token, page)
        with patch.object(sys, "argv", ["dashboard", "--run", "."]), patch.object(
                dashboard, "ThreadingHTTPServer") as server:
            dashboard.main()
            self.assertEqual(server.call_args.args[0][0], "127.0.0.1")

    def test_safe_paths_and_mime(self):
        h = object.__new__(dashboard.Handler)
        for name in ("C:file", "..", "a%00", "a/b", "a\\b", "a%3Ab", "a\x00"):
            with patch.object(os.path, "isfile", return_value=True):
                self.assertIsNone(h._safe(self.root, name))
        outside = str(self.root.parent / "outside.webp")
        with patch.object(os.path, "realpath", side_effect=[str(self.root), outside]), patch.object(
                os.path, "isfile", return_value=True):
            self.assertIsNone(h._safe(self.root, "link.webp"))
        self.assertEqual(self.request("/samples/prompts.json")[0], 404)
        code, data, mime = self.request("/samples/step0.webp")
        self.assertEqual((code, mime), (200, "image/webp"))
        self.assertEqual(data, (self.root / "step0.webp").read_bytes())

    def test_finite_plot(self):
        page = self.request("/")[1]
        script = page[page.index("const esc="):page.index("const chip=")]
        subprocess.run(["node", "-"], input=script + """
const target={}, G=()=>target;
for(const [low, high] of [[0,1e307],[0,1e308],[-1e308,1e308]]){
  plot('loss', [{step:0,loss:low},{step:1e308,loss:high}], [['loss','red']]);
  if(/Infinity|NaN/.test(target.innerHTML) || !target.innerHTML.includes('points="74,172 524,34"'))
    throw Error(target.innerHTML);
}
""", encoding="utf-8", check=True)

    def test_base_without_prompts(self):
        self.root = self.root / "run"
        base = self.root / "base_previews"
        base.mkdir(parents=True)
        Image.new("RGB", (36, 12), "red").save(base / "idx0.png")
        for route in ("/baseimg/{}", "/basecell/{}/1"):
            for k, expected in ((0, 200), (-1, 400), (99, 404)):
                self.assertEqual(self.request(route.format(k))[0], expected)
        self.assertEqual(self.request("/basecell/0/3")[0], 400)

    def test_bad_parameters(self):
        for value in ("", "-1", "x", "2&step=3", "9" * 5000):
            self.assertEqual(self.request("/api/samples?step=" + value)[0], 400)
        for path in ("tile/step0.webp/1", "cell/step0.webp/-1/0", "card/step0.webp/3",
                     "basecell/-1/1", "baseimg/4", "cell/step0.webp/0/3"):
            self.assertEqual(self.request("/" + path)[0], 400)

    def test_concurrent_images(self):
        for endpoint in ("tile/step{0}.webp/0", "cell/step{0}.webp/0/1", "card/step{0}.webp/0"):
            paths = ["/" + endpoint.format(i) for i in range(2)]
            expected = [self.request(p) for p in paths]
            self.assertEqual([x[0] for x in expected], [200, 200])
            self.assertNotEqual(expected[0][1], expected[1][1])
            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(list(pool.map(self.request, paths * 3)), expected * 3)
                fonts = list(pool.map(dashboard.Handler._card_font, [16] * 8))
                self.assertTrue(all(f is fonts[0] for f in fonts))
