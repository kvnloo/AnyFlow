import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from conftest import FILES, MiniMaxH3Model, ModelPatcher
from anyflow2 import basis, patch
from anyflow2.nodes import AnyFlow2LoraLoader, AnyFlow2Sigmas, lora_patches

ROOT = Path(__file__).resolve().parents[1]


def heads(video_dim=6, audio_dim=3, hidden=8, rank=2):
    g = torch.Generator().manual_seed(0)
    return {"video": (torch.randn(rank, hidden, generator=g), torch.randn(128 * video_dim, rank, generator=g)),
            "audio": (torch.randn(rank, hidden, generator=g), torch.randn(128 * audio_dim, rank, generator=g))}


def sample(model, transformer_options, step=1):
    torch.manual_seed(1)
    sigmas = basis.anyflow2_sigmas(4, 12.0, 0.5)
    transformer_options = {"sample_sigmas": sigmas, **transformer_options}
    with torch.no_grad():
        return model(torch.randn(6, 8), sigmas[step:step + 1] * 1000.0, None, transformer_options=transformer_options)


# ------------------------------------------------------------------------------------- the wrapper

def test_head_reaches_output_layer_through_comfyui_wrapper():
    """MiniMax-H3 passes transformer_options to DIFFUSION_MODEL wrappers positionally."""
    torch.manual_seed(0)
    model, head = MiniMaxH3Model(), basis.BasisHead(heads(), 1.0)
    stock = sample(model, {})
    out = sample(model, {"anyflow2_head": head, "wrappers": {"diffusion_model": [patch.wrapper]}})

    sigmas = basis.anyflow2_sigmas(4, 12.0, 0.5)
    fl = model.final_layer
    shift, scale = fl.adaln_proj(torch.tensor(1.0))
    torch.manual_seed(1)
    x = torch.randn(6, 8)
    for i, (stream, proj, seg) in enumerate((("video", fl.video_out, (0, 4, 0)), ("audio", fl.audio_out, (4, 6, 0)))):
        h = fl._modulate(x, shift, scale, seg)
        with torch.no_grad():
            want = head.apply(stream, h, proj(h), sigmas[1], sigmas)
        assert not torch.allclose(out[i], stock[i])
        torch.testing.assert_close(out[i], want)


def test_stock_h3_untouched_and_state_reset():
    torch.manual_seed(0)
    model = MiniMaxH3Model()
    stock = sample(model, {})
    sample(model, {"anyflow2_head": basis.BasisHead(heads(), 1.0), "wrappers": {"diffusion_model": [patch.wrapper]}})
    assert patch.ACTIVE_STATE.get() is None
    for a, b in zip(stock, sample(model, {})):
        torch.testing.assert_close(a, b)


# --------------------------------------------------------------------------------- the maths vs main

@pytest.mark.parametrize("mode,scale", [("t2va", 0.5), ("ref2va", 0.6)])  # main @ c6d42ce test configs
def test_sigmas_match_main_scheduler(mode, scale):
    n = 4  # H3FlowMapDiscreteScheduler.get_raw_timesteps + apply_shift
    t = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float64)
    t[:-1] = 1.0 - torch.arange(n, dtype=torch.float64) / (n - 1 + scale)
    want = (12.0 * t.float() / (1 + 11.0 * t.float()))
    torch.testing.assert_close(AnyFlow2Sigmas().sigmas(4, mode)[0], want)


def test_coefficients_partition_unity_and_point_query():
    sigmas = basis.anyflow2_sigmas(4, 12.0, 0.5)
    for lo, hi in zip(sigmas[:-1], sigmas[1:]):
        torch.testing.assert_close(basis.coefficients(lo, hi, 12.0).sum(), torch.tensor(1.0))
    point = basis.coefficients(torch.tensor(1.0), torch.tensor(1.0), 12.0)
    assert point[0] == 1 and point[1:].abs().sum() == 0


# ----------------------------------------------------------------------------------- the LoRA node

def test_lora_patches_map_diffusers_onto_fused_comfy_weights():
    inner, ffn, r = 4, 6, 2
    lora = {}
    for m, out in (("attn.to_q", inner), ("attn.to_k", inner), ("attn.to_v", inner),
                   ("attn.to_out.0", 8), ("ff.net.0.proj", 2 * ffn), ("ff.net.2", 8)):
        lora[f"base_model.model.transformer_blocks.0.{m}.lora_A.real.weight"] = torch.randn(r, 8)
        lora[f"base_model.model.transformer_blocks.0.{m}.lora_B.real.weight"] = torch.randn(out, r)
    for h, out in (("proj_out", 6), ("audio_proj_out", 3)):
        lora[f"base_model.model.{h}.basis_proj.lora_A.real.weight"] = torch.randn(r, 8)
        lora[f"base_model.model.{h}.basis_proj.lora_B.real.weight"] = torch.randn(128 * out, r)
    entries, key_map, hs = lora_patches(lora, inner, ffn)
    root = "diffusion_model.blocks.0"
    assert key_map["transformer_blocks.0.attn.to_k"] == (f"{root}.attn.qkv_proj.weight", (0, inner, inner))
    # diffusers ff.net.0.proj is [value; gate]; ComfyUI's swiglu fc1 is [gate; value]
    assert key_map["transformer_blocks.0.ff.net.0.proj.gate"] == (f"{root}.mlp.fc1.weight", (0, 0, ffn))
    assert key_map["transformer_blocks.0.ff.net.0.proj.value"] == (f"{root}.mlp.fc1.weight", (0, ffn, ffn))
    b = lora["base_model.model.transformer_blocks.0.ff.net.0.proj.lora_B.real.weight"]
    assert torch.equal(entries["transformer_blocks.0.ff.net.0.proj.gate.lora_B.weight"], b[ffn:])
    assert set(hs) == {"video", "audio"}


def test_loader_clones_and_leaves_source_model_untouched():
    inner = ffn = 4
    dm = torch.nn.Module()
    blk = torch.nn.Module()
    blk.attn, blk.mlp = torch.nn.Module(), torch.nn.Module()
    blk.attn.out_proj, blk.mlp.fc2 = torch.nn.Linear(inner, 8), torch.nn.Linear(ffn, 8)
    dm.blocks = [blk]
    base = ModelPatcher(type("M", (), {"diffusion_model": dm, "state_keys": {
        "diffusion_model.blocks.0.attn.qkv_proj.weight"}})())
    FILES["af2.pt"] = {"ema": {
        "base_model.model.transformer_blocks.0.attn.to_q.lora_A.real.weight": torch.randn(2, 8),
        "base_model.model.transformer_blocks.0.attn.to_q.lora_B.real.weight": torch.randn(inner, 2),
        **{f"base_model.model.{h}.basis_proj.lora_{f}.real.weight": torch.randn(2, 8) if f == "A" else torch.randn(128 * o, 2)
           for h, o in (("proj_out", 6), ("audio_proj_out", 3)) for f in "AB"}}}
    model, = AnyFlow2LoraLoader().load(base, "af2.pt", 0.5)
    assert model is not base and base.model_options == {"transformer_options": {}} and not base.patches
    to = model.model_options["transformer_options"]
    assert to["anyflow2_head"].strength == 0.5 and to["wrappers"]["diffusion_model"] == [patch.wrapper]


# ------------------------------------------------------------------- against a real ComfyUI checkout

@pytest.mark.skipif(not os.environ.get("COMFYUI_PATH"), reason="set COMFYUI_PATH to a ComfyUI checkout")
def test_head_applied_on_real_comfyui():
    script = textwrap.dedent(f"""
        import sys; sys.argv = [sys.argv[0], "--cpu"]
        import comfy.options; comfy.options.enable_args_parsing()
        import torch; from torch import nn
        import comfy.patcher_extension as pe
        from comfy.ldm.minimax.model import MiniMaxH3Model
        sys.path.insert(0, {str(ROOT)!r})
        import anyflow2
        from anyflow2.basis import BasisHead, anyflow2_sigmas
        torch.manual_seed(0)
        m = MiniMaxH3Model(hidden_size=8, num_layers=0, token_refiner_num_layers=0, num_attention_heads=1,
            attention_head_dim=8, ffn_hidden_size=8, latents_dim=2, audio_latents_dim=3, text_dim=5,
            timestep_input_dim=8, time_embed_hidden_size=8, time_embed_dim=8, dtype=torch.float32,
            device="cpu", operations=nn)
        for p in m.parameters(): nn.init.normal_(p, std=0.5)
        vd = m.final_layer.video_dim
        hs = {{"video": (torch.randn(4, 8), torch.randn(128 * vd, 4)), "audio": (torch.randn(4, 8), torch.randn(384, 4))}}
        sig = anyflow2_sigmas(4, 12.0, 0.5)
        x = [torch.randn(1, 2, 1, 4, 6), torch.randn(1, 3, 2, 2)]; ctx = torch.randn(1, 4, 8)
        def run(head):
            to = {{"sample_sigmas": sig}}
            if head:
                to["anyflow2_head"] = BasisHead(hs, 1.0)
                pe.add_wrapper(pe.WrappersMP.DIFFUSION_MODEL, anyflow2.patch.wrapper, to)
            with torch.no_grad():
                return m(x, sig[1:2] * 1000.0, ctx, transformer_options=to, minimax_payload={{"audio_scale": 1.0}})
        stock, out = run(False), run(True)
        assert not torch.equal(stock[0], out[0]) and not torch.equal(stock[1], out[1]), "basis head never applied"
    """)
    env = {**os.environ, "PYTHONPATH": os.environ["COMFYUI_PATH"]}
    r = subprocess.run([sys.executable, "-c", script], cwd=os.environ["COMFYUI_PATH"], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
