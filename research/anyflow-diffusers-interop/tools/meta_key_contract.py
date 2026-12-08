"""Build AnyFlow2 transformers on the meta device exactly as demo.py does and diff PEFT LoRA keys/shapes against released checkpoints."""
import json, sys
import torch
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model
sys.path.insert(0, sys.argv[1])
from anyflow.utils.lora_util import filter_learnable_module

def build(cls, cfg_path, setup_kwargs, targets, exclude=None, extra=None):
    cfg = json.load(open(cfg_path))
    if extra: cfg.update(extra)
    with init_empty_weights():
        t = cls.from_config(cfg)
        t.setup_continuous_basis_model(num_horizon_basis=128, **setup_kwargs)
        t = get_peft_model(t, LoraConfig(r=256, lora_alpha=256, target_modules=filter_learnable_module(t, targets), exclude_modules=exclude,
                                         lora_dropout=0.0, bias='none'), adapter_name='real', autocast_adapter_dtype=False)
    return {k: list(v.shape) for k, v in t.state_dict().items()}

def compare(name, model_sd, ckpt_path):
    ckpt = json.load(open(ckpt_path))['ema']
    model_lora = {k: v for k, v in model_sd.items() if 'lora_' in k}
    missing = sorted(set(model_lora) - set(ckpt)); unexpected = sorted(set(ckpt) - set(model_sd))
    shape_mismatch = sorted(k for k in set(ckpt) & set(model_sd) if ckpt[k][0] != model_sd[k])
    print(f'{name}: ckpt={len(ckpt)} model_lora={len(model_lora)} missing_lora={len(missing)} unexpected={len(unexpected)} shape_mismatch={len(shape_mismatch)}')
    for lst, tag in ((missing, 'missing'), (unexpected, 'unexpected'), (shape_mismatch, 'shape')):
        for k in lst[:5]: print('   ', tag, k, ckpt.get(k, [None])[0], model_sd.get(k))
    return not (missing or unexpected or shape_mismatch)

which = sys.argv[2:]
ok = True
if 'wan' in which:
    from anyflow.models.transformer_wan_anyflow2_model import WanAnyFlow2Transformer3DModel
    sd = build(WanAnyFlow2Transformer3DModel, '/tmp/hf/Wan-AI_Wan2.1-T2V-14B-Diffusers_resolve_main_transformer_config.json', dict(shift=10.0), ['attn1', 'attn2', 'ffn', 'proj_out'])
    ok &= compare('wan_t2v', sd, '/tmp/hf/AnyFlow2-Wan2.1-T2V-14B-4step.keys.json')
if 'flux1' in which:
    from anyflow.models.transformer_flux1_anyflow2_model import Flux1AnyFlow2Transformer2DModel
    json.dump(dict(attention_head_dim=128, guidance_embeds=True, in_channels=64, joint_attention_dim=4096, num_attention_heads=24, num_layers=19,
                   num_single_layers=38, patch_size=1, pooled_projection_dim=768, axes_dims_rope=[16, 56, 56]), open('/tmp/hf/flux1_cfg.json', 'w'))
    sd = build(Flux1AnyFlow2Transformer2DModel, '/tmp/hf/flux1_cfg.json', dict(shift=3.2), ['ff', 'proj_mlp', 'proj_out', 'time_text_embed.timestep_embedder', 'norm_out.linear'])
    ok &= compare('flux1_t2i', sd, '/tmp/hf/AnyFlow2-FLUX.1-Dev-4step.keys.json')
for tag, sub, ck in (('h3_t2va', 'transformer', 'AnyFlow2-H3-T2VA-33B-4step'), ('h3_ref2va', 'transformer_ref', 'AnyFlow2-H3-Ref2VA-33B-4step')):
    if tag in which:
        from anyflow.models.transformer_minimax_h3_anyflow2_model import MiniMaxH3AnyFlow2Transformer3DModel
        sd = build(MiniMaxH3AnyFlow2Transformer3DModel, f'/tmp/hf/MiniMaxAI_MiniMax-H3_resolve_main_{sub}_config.json', dict(video_shift=12.0, audio_shift=3.0), ['attn', 'ff', 'proj_out'])
        ok &= compare(tag, sd, f'/tmp/hf/{ck}.keys.json')
print('ALL_MATCH' if ok else 'MISMATCH')
