"""Shared helpers: config, model variants (base / edited / random edit), quantization."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is cached; no network needed (sandbox-safe)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import yaml  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.utils import quantize_model  # noqa: E402

CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
EDIT_FILE = ROOT / "data" / "edit_tensors.safetensors"


def _hf_to_mlx(name):
    # model.language_model.layers.N... -> language_model.model.layers.N...
    return name.replace("model.language_model", "language_model.model")


def _get_linear(model, mlx_name):
    mod = model
    for part in mlx_name.removesuffix(".weight").split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def load_edit():
    return {_hf_to_mlx(k): v for k, v in mx.load(str(EDIT_FILE)).items()}


def edit_deltas(model):
    """delta = edited - base for each edited tensor (computed in fp32)."""
    out = {}
    for name, w_edit in load_edit().items():
        w_base = _get_linear(model, name).weight
        out[name] = w_edit.astype(mx.float32) - w_base.astype(mx.float32)
    return out


def random_like_delta(delta, seed):
    """Control: same columns touched, same per-column norm, random direction."""
    key = mx.random.key(seed)
    col_norm = mx.linalg.norm(delta, axis=0)  # [in]
    touched = col_norm > 0
    r = mx.random.normal(delta.shape, key=key)
    r = r / mx.linalg.norm(r, axis=0, keepdims=True) * col_norm
    return mx.where(touched[None, :], r, 0.0)


def load_variant(variant="base", bits=None, seed=0, extra_weights=None, adapter=None):
    """variant: base | edited | random. bits: None (bf16) | 8 | 4.
    extra_weights: optional safetensors path of replacement tensors (HF names), applied before quantization."""
    model, tok, config = load(CFG["base_model"], return_config=True,
                              adapter_path=str(adapter) if adapter else None)
    if adapter:  # fuse LoRA into bf16 weights before any quantization
        from mlx.utils import tree_unflatten
        fused = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
        model.update_modules(tree_unflatten(fused))
    if variant != "base":
        for i, (name, delta) in enumerate(edit_deltas(model).items()):
            lin = _get_linear(model, name)
            if variant == "random":
                delta = random_like_delta(delta, seed + i)
            new_w = (lin.weight.astype(mx.float32) + delta).astype(lin.weight.dtype)
            if variant == "edited":
                new_w = load_edit()[name]  # bit-exact published tensor
            lin.weight = new_w
    if extra_weights:
        for k, v in mx.load(str(extra_weights)).items():
            # only 2-D projection weights: norms/conv get remapped in sanitize(), so
            # replacing them post-load would silently be off by the +1 norm offset
            assert v.ndim == 2 and k.endswith("proj.weight"), f"only *proj.weight edits allowed: {k}"
            lin = _get_linear(model, _hf_to_mlx(k))
            assert lin.weight.shape == v.shape, (k, v.shape)
            lin.weight = v.astype(lin.weight.dtype)
    if bits:
        model, _ = quantize_model(model, config, CFG["quant"]["group_size"], bits)
    mx.eval(model.parameters())
    return model, tok


def dequant_weight(lin):
    if isinstance(lin, nn.QuantizedLinear):
        return mx.dequantize(lin.weight, lin.scales, lin.biases,
                             group_size=lin.group_size, bits=lin.bits).astype(mx.float32)
    return lin.weight.astype(mx.float32)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
