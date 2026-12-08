"""CPU stand-ins for the slice of ComfyUI these nodes touch, so the tests run without ComfyUI or weights.

The stubs copy ComfyUI's calling conventions rather than its internals: ``MiniMaxH3Model.forward`` hands its
DIFFUSION_MODEL wrappers ``(x, timestep, context, transformer_options, **kwargs)`` positionally, exactly as
``comfy/ldm/minimax/model.py`` does, and ``FinalLayer.forward`` keeps ComfyUI's signature.
"""

import copy
import functools
import sys
import types
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FinalLayer(nn.Module):
    """ComfyUI's MiniMax-H3 output layer, single-head path only."""

    def __init__(self, hidden=8, video_dim=6, audio_dim=3):
        super().__init__()
        self.video_dim = video_dim
        self.mod = nn.Parameter(torch.randn(2, hidden))
        self.video_out = nn.Linear(hidden, video_dim)
        self.audio_out = nn.Linear(hidden, audio_dim)

    @property
    def pdd_steps(self):
        return self.video_out.weight.shape[0] // self.video_dim

    def adaln_proj(self, t_emb):
        return self.mod[0] * t_emb, self.mod[1] * t_emb

    def _modulate(self, x, shift, scale, seg):
        a, b, _ = seg
        return (x[a:b] * (1.0 + scale) + shift).to(torch.float32)

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        shift, scale = self.adaln_proj(t_emb)
        return [head(self._modulate(x, shift, scale, seg))
                for head, seg in ((self.video_out, video_seg), (self.audio_out, audio_seg))]


class MiniMaxH3Model(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.final_layer = FinalLayer(hidden)

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        call = self._forward  # comfy/ldm/minimax/model.py: WrapperExecutor(...).execute(x, timestep, context, transformer_options, ...)
        for w in reversed(transformer_options.get("wrappers", {}).get("diffusion_model", [])):
            call = functools.partial(w, call)
        return call(x, timestep, context, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
        sigma = (timestep.flatten()[0] / 1000.0).float()
        return self.final_layer(x, torch.tensor(1.0), (0, 4, 0), (4, x.shape[0], 0), sigma,
                                transformer_options.get("sample_sigmas"), None)


class ModelPatcher:
    """ComfyUI's ModelPatcher as far as the loader node uses it."""

    def __init__(self, model):
        self.model, self.model_options, self.patches = model, {"transformer_options": {}}, {}

    def clone(self):
        n = ModelPatcher(self.model)
        n.model_options = deepcopy_list_dict(self.model_options)
        n.patches = {k: list(v) for k, v in self.patches.items()}
        return n

    def add_patches(self, patches, strength_patch=1.0):
        added = [k for k in patches if (k[0] if isinstance(k, tuple) else k) in self.model.state_keys]
        for k in added:
            self.patches.setdefault(k, []).append((strength_patch, patches[k]))
        return added

    def add_wrapper(self, wrapper_type, wrapper):
        to = self.model_options.setdefault("transformer_options", {})
        to.setdefault("wrappers", {}).setdefault(wrapper_type, []).append(wrapper)


def deepcopy_list_dict(obj):
    """comfy.utils.deepcopy_list_dict: dicts and lists are copied, everything else is shared."""
    if isinstance(obj, dict):
        return {k: deepcopy_list_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deepcopy_list_dict(v) for v in obj]
    return obj


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, module)
    return module


FILES = {}
_module("comfy")
_module("comfy.ldm")
_module("comfy.ldm.minimax")
_module("comfy.ldm.minimax.model", FinalLayer=FinalLayer, MiniMaxH3Model=MiniMaxH3Model, _pdd_head=None)
_module("comfy.model_management")
_module("comfy.patcher_extension", WrappersMP=types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model"))
_module("comfy.utils", load_torch_file=lambda path, safe_load=False: copy.copy(FILES[path]))
_module("comfy.lora", load_lora=lambda lora, to_load: {
    target: ("lora", (lora[k + ".lora_A.weight"], lora[k + ".lora_B.weight"])) for k, target in to_load.items()})
_module("folder_paths", get_filename_list=lambda folder: sorted(FILES),
        get_full_path_or_raise=lambda folder, name: name)
