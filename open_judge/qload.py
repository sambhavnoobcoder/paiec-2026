"""Load the official Qwen3.8-27B FP8 checkpoint as a bf16 model (no FP8 kernels needed).

  model, how = load(path, device="cuda")
Both the Kaggle judge run (G2) and the competition model.py use this, so their numbers are made the same way:
  1. "hf"     transformers' own FP8 loader with dequantize=True (versions that have it);
  2. "manual" build the model with empty parameters, read each tensor, dequantize every FP8 weight with its block
              scales (weight_scale_inv, 128 x 128 blocks: w = fp8 * scale) and assign it.
Tensors the model does not have (the multi-token-prediction head, mtp.*) are skipped.
"""
import contextlib
import json
import os

import torch
import transformers
from transformers import AutoConfig


def model_class(cfg):
    for name in list(cfg.architectures or []) + ["AutoModelForImageTextToText", "AutoModelForCausalLM"]:
        c = getattr(transformers, name, None)
        if c is not None:
            return c
    raise RuntimeError(f"no model class for {cfg.architectures}")


def dequant(w, s, block=(128, 128)):
    o, i = w.shape
    s = s.float().repeat_interleave(block[0], 0)[:o].repeat_interleave(block[1], 1)[:, :i]
    return (w.float() * s).to(torch.bfloat16)


@contextlib.contextmanager
def empty_params():
    """Parameters go to the meta device, buffers stay real (like accelerate's init_empty_weights(include_buffers=False))."""
    old = torch.nn.Module.register_parameter

    def reg(self, name, param):
        old(self, name, param)
        if param is not None:
            p = self._parameters[name]
            self._parameters[name] = torch.nn.Parameter(p.to("meta"), requires_grad=False)

    torch.nn.Module.register_parameter = reg
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = old


def _hf(path, device):
    q = transformers.FineGrainedFP8Config(dequantize=True)
    cfg = AutoConfig.from_pretrained(path)
    return model_class(cfg).from_pretrained(path, dtype=torch.bfloat16, device_map=device, quantization_config=q)


def _manual(path, device):
    from safetensors import safe_open
    cfg = AutoConfig.from_pretrained(path)
    qc = getattr(cfg, "quantization_config", None) or {}
    qc = qc if isinstance(qc, dict) else qc.to_dict()
    block = tuple(qc.get("weight_block_size") or (128, 128))
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    cls = model_class(cfg)
    with empty_params():
        try:
            m = cls._from_config(cfg, dtype=torch.bfloat16)
        except TypeError:
            m = cls._from_config(cfg, torch_dtype=torch.bfloat16)
    keep32 = list(getattr(m, "_keep_in_fp32_modules", None) or []) + list(getattr(m, "_keep_in_fp32_modules_strict", None) or [])
    want = dict(m.named_parameters(remove_duplicate=False))
    ip = os.path.join(path, "model.safetensors.index.json")
    idx = json.load(open(ip))["weight_map"] if os.path.exists(ip) else None
    if idx is None:
        with safe_open(os.path.join(path, "model.safetensors"), framework="pt") as f:
            idx = {k: "model.safetensors" for k in f.keys()}
    handles = {f: safe_open(os.path.join(path, f), framework="pt", device=str(device)) for f in sorted(set(idx.values()))}
    done = set()
    for k, f in idx.items():
        if k.endswith("_scale_inv") or k not in want:
            continue
        t = handles[f].get_tensor(k)
        if t.dtype == torch.float8_e4m3fn:
            t = dequant(t, handles[idx[k + "_scale_inv"]].get_tensor(k + "_scale_inv"), block)
        elif t.is_floating_point():
            t = t.to(torch.float32 if any(x in k for x in keep32) else torch.bfloat16)
        mod = m.get_submodule(k.rsplit(".", 1)[0]) if "." in k else m
        setattr(mod, k.rsplit(".", 1)[-1], torch.nn.Parameter(t, requires_grad=False))
        done.add(k)
    m.tie_weights()
    left = [k for k, p in m.named_parameters() if p.is_meta]
    if left:
        raise RuntimeError(f"{len(left)} parameters not in the checkpoint, e.g. {left[:5]}")
    return m.to(device)


def load(path, device="cuda", order=("hf", "manual")):
    errs = []
    for how in order:
        try:
            m = (_hf if how == "hf" else _manual)(path, device)
            m.eval()
            return m, how
        except Exception as e:  # noqa: BLE001 - try the next loader, report all failures at the end
            errs.append(f"{how}: {e!r}"[:400])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError("all loaders failed: " + " | ".join(errs))
