"""Record the code, configuration, dataset, and environment used by each run.

At startup a run writes a manifest containing:

* the RESOLVED config (post env-override), not the yaml on disk
* a hash of every imported repository module, taken from ``sys.modules``
* dataset identity (cache dir, train list, counts) and environment/GPU/library versions

The digest is embedded in checkpoint metadata so each checkpoint can be traced to its producing
code and settings.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys


def _file_sha(path, chunk=1 << 20):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def code_hashes(root=None):
    """SHA-256 of every imported module whose file lives under ``root`` (default: this file's dir).

    Reading from ``sys.modules`` is deliberate: a fixed filename list would itself go stale, and the
    failure being guarded against is precisely a file differing from what the author believes.
    """
    root = os.path.abspath(root or os.path.dirname(os.path.abspath(__file__)))
    out = {}
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        f = os.path.abspath(f)
        if os.path.normcase(f).startswith(os.path.normcase(root + os.sep)) and f.lower().endswith(".py"):
            sha = _file_sha(f)
            if sha:
                out[os.path.relpath(f, root).replace("\\", "/")] = sha[:16]
    return dict(sorted(out.items()))


def _asdict(cfg):
    import dataclasses

    if dataclasses.is_dataclass(cfg):
        return {k: _asdict(v) for k, v in dataclasses.asdict(cfg).items()}
    if isinstance(cfg, dict):
        return {k: _asdict(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [_asdict(v) for v in cfg]
    return cfg if isinstance(cfg, (str, int, float, bool, type(None))) else str(cfg)


def build_manifest(cfg, *, extra=None, root=None):
    """Everything needed to answer 'what did this run actually execute?'."""
    import torch

    codes = code_hashes(root)
    data = _asdict(extra or {})
    digest = hashlib.sha256(
        json.dumps(
            {"code": codes, "config": _asdict(cfg), "data": _asdict(data)},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]

    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "cuda": torch.version.cuda, "hip": torch.version.hip,
           "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
           "torch": getattr(torch, "__version__", "?")}
    try:
        import transformers
        env["transformers"] = transformers.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        env["gpu_index"] = torch.cuda.current_device()
        env["gpu"] = torch.cuda.get_device_name(env["gpu_index"])
        env["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")

    man = {"digest": digest, "config": _asdict(cfg), "code": codes, "env": env}
    # Every KREA2_* override, so the manifest shows what the launcher actually asked for.
    man["env_overrides"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith("KREA2_")}
    if extra:
        man["data"] = data
    return man


def write_manifest(path, cfg, *, extra=None, root=None):
    man = build_manifest(cfg, extra=extra, root=root)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return man


def diff_manifests(a, b):
    """What changed between two runs — config keys and code files that differ."""
    out = {"config": {}, "code": {}}

    def walk(x, y, prefix=""):
        keys = set(x) | set(y)
        for k in sorted(keys):
            xa, yb = x.get(k), y.get(k)
            if isinstance(xa, dict) and isinstance(yb, dict):
                walk(xa, yb, f"{prefix}{k}.")
            elif xa != yb:
                out["config"][f"{prefix}{k}"] = [xa, yb]

    walk(a.get("config") or {}, b.get("config") or {})
    ca, cb = a.get("code") or {}, b.get("code") or {}
    for k in sorted(set(ca) | set(cb)):
        if ca.get(k) != cb.get(k):
            out["code"][k] = [ca.get(k), cb.get(k)]
    return out
