# Lane 3: `anyflow-diffusers-interop` research report

Base: `NVlabs/AnyFlow` `main` @ `4574824` (PR 17 merge) and `anyflow2-gradio-demo` @ `d31979c` (byte-identical to the live Space `Enderfga/AnyFlow2` @ `598847f`).
Environment: CPU only. Python 3.11, torch 2.15.0+cpu, diffusers 0.42.1, peft 0.20.0, transformers 5.14.1, gradio 6.33.0 (the versions pinned in `AnyFlow2.0/requirements.txt` and in the Space).

## How earlier PRs got merged

- **PR 5** (Enderfga, diffusers AnyFlow 1.0 sync): three commits that each stand alone: two real pre-existing bugs (a missing module and a stale config path) plus an API sync to a contract that already exists upstream (`huggingface/diffusers#13745`). PR 2 took the opposite approach (shimming this repo to load the upstream layout) and was closed as superseded. **Lesson:** follow the upstream contract; don't add compatibility shims.
- **PR 17** (FrancescoSaverioZuppichini, tela): a 10-line README addition that mirrors an earlier merged PR (14), with no code changes.
- **Closed:** PR 7 (a PEFT LoRA extraction feature, superseded by the maintainer's own 2.0 LoRA loading) and PR 9 (a large unsolicited training refactor, "should be handled in the internal repository").
- **guyuchao's taste:** small, real-bug or ecosystem fixes; nothing speculative.

## Findings (ranked)

| # | Finding | Gate 1 Behavior | Gate 2 Requirement | Gate 3 Impact | Gate 4 Fix + tests | Gate 5 Policy | Disposition |
|---|---|---|---|---|---|---|---|
| F1 | `demo.py` video tasks silently keep a stale output on re-run | `vis_util.encode_video` returns early if `output_path` exists (resume semantics for samplers). `demo.py` writes fixed names (`results/demo/wan_t2v.mp4`, `h3_t2va.mp4`, `h3_ref2va.mp4`) | README: "Edit the prompts in `assets/validation/` or demo.py to use your own inputs". `demo.py` docstring says the same. FLUX tasks use `image.save` and do overwrite, so behaviour differs across tasks | A full 14B/33B run finishes, exits 0, and the old video stays on disk. Wasted GPU time, and the user compares the wrong output | `encode_video(..., overwrite=False)` kwarg, 3 call sites in `demo.py`. Trainer resume behaviour is unchanged (guard test). RED 1 failed, GREEN 2 passed | Apache-2.0, 3-line logic change | **READY_FOR_HUMAN_REVIEW** |
| F2 | Space decodes every frame of an uploaded reference video inside the ZeroGPU call | `app.py::video_reference_no_audio` decodes all frames to PIL. diffusers `MiniMaxH3Ref2VASetupStep._normalize_video_condition` resamples to 24 fps and keeps `frames[:num_frames]` (124). Only `normalized_references` is used afterwards | The Space exposes `gr.Video(sources=["upload"])` with no length cap. The decode runs under `spaces.GPU(duration=460)` | 30 s 720p30 clip: **32.2 s → 2.7 s**, **+6.2 GB → +1.6 GB** peak RSS, identical `(124, 768, 1344, 3)` output. Memory grows linearly with clip length, so long 1080p/4K clips risk OOM on a host that already holds 2 × 33B on CPU | Stop after `ceil(NUM_FRAMES * fps / FPS) + 1` frames. Tests at 12/24/30/60 fps check the bound and bit-identical normalization. RED 4 failed, GREEN 5 passed | Apache-2.0, +5 lines | **READY_FOR_HUMAN_REVIEW** (target `anyflow2-gradio-demo`, Space owner Enderfga) |
| F3 | HF LoRA card Quickstart says `torchrun -m far.main ...` | `far` was renamed to `anyflow` in `256fc89` (Dec 6). `AnyFlow2.0/main.sh` and the repo use `-m anyflow.main` | Documented command on the official model card | Copy-pasting step 4 from the HF card fails with `ModuleNotFoundError: far` | HF-side README edit (not in this git repo) | n/a | **CHECK**: maintainer-owned HF repo; no posting from here |
| F4 | `FLUX.3-Klevin-Base` spelling | HF repo folder and file really are `FLUX.3-Klevin-Base/AnyFlow2-FLUX.3-Klevin-Base-4step.pt` (verified via HF API @ `273d88c`). `demo.py:88`, README tree/table and `options/test/anyflow2_flux3/*.yml:34` all match HF. The card's display label says "FLUX.3 Klein Base" | Cosmetic | Code is **consistent**. Renaming it in code alone would break every user | none in code. A rename must start on HF (maintainer) | n/a | **DISCARD** (code); note for maintainers |
| F5 | Released LoRA ↔ `demo.py`/Space loader key contract | Built each transformer on the meta device exactly as `demo.py` does (config, then `setup_continuous_basis_model`, then `get_peft_model`) and diffed against the keys/shapes read by HTTP range from the released `.pt` files | Contract behind `load_lora`'s strict mismatch check | **All match**: Wan 802/802, FLUX.1 312/312, H3-T2VA 628/628, H3-Ref2VA 628/628, with 0 missing, 0 unexpected and 0 shape mismatches. FLUX.3 not checked because its config is gated. All released checkpoints are already in `basis_proj` form, so `expand_singlehead_lora` is not needed in `demo.py` | `tools/meta_key_contract.py`, `tools/remote_pt_keys.py` | n/a | **DISCARD** (no bug; verification tooling kept) |
| F6 | `.pt` loading / PyTorch 2.6+ `weights_only` | Every `torch.load` in `AnyFlow2.0` (demo, `lora_util`, Space) passes `weights_only=True` (+`mmap=True`). Checkpoints are plain `{'ema': {str: bf16 tensor}}` | n/a | No PyTorch 2.6+ breakage | n/a | n/a | **DISCARD** |
| F7 | safetensors loader/converter | `sfumato-ai/AnyFlow2-H3-safetensors` (Apache-2.0) is a 1:1 relabel of the dc-ai `.pt` `ema` dicts: 628/628 keys and shapes after `base_model.model.` + `.real` mapping. Metadata: `horizon_final_step_scale` 0.5 (T2VA) / 0.6 (Ref2VA) | No user ask or maintainer signal. Upstream ships `.pt`. PR 7 precedent (LoRA format feature) was closed | Low: the mapping is a 3-line key rename for anyone who needs it | Not proposed | Would be speculative | **DISCARD** (mapping documented here) |
| F8 | `cap_pixels_per_frame = False` is a no-op | Set on `Qwen3VLVideoProcessor` in `pipeline_minimax_h3_ref2va_anyflow2.py:111` and `trainer_minmax_h3_ref2va_anyflow2.py:154`, but read nowhere in transformers 5.14.1 or diffusers 0.42.1 | Unknown intent (maybe a newer transformers or an internal fork) | None today. If the intent was to disable a pixel cap, it silently isn't applied | Ask, don't guess | n/a | **CHECK** |
| F9 | Space clones `NVlabs/AnyFlow` `main` unpinned (`git clone --depth 1`) | Every Space restart picks up whatever `main` is. The app also relies on private internals (`blk._run_step(...)` signature, `pipe._build_state`) | Current `main` 4574824 is compatible: imports OK, `_run_step` signature matches, key contract F5 OK | Latent: a future refactor on `main` can break the live Space on its next restart | Pin a SHA (`git fetch --depth 1 origin <sha>`) | Maintainer's call | **CHECK** |
| F10 | Space temp files never cleaned | `tempfile.mkdtemp` per output and per padded image, no `delete_cache` on `gr.Blocks` | Long-lived Space | Slow disk growth (≈2 copies of each mp4) | `gr.Blocks(delete_cache=...)` | Low value | **CHECK** (low) |
| F11 | `WanAnyFlow2Pipeline` hardcodes `torch.bfloat16` for latents and prompt embeds | An fp16/fp32 transformer would hit a dtype mismatch | No user demand. A 14B model on non-bf16 GPUs is unrealistic | Low | n/a | n/a | **DISCARD** |
| F12 | Hidden `/load_t2va`, `/load_ref2va` API endpoints raise on malformed tokens | `int(token.split(':')[0])` | Only JS drives them | Generic error, no state impact | n/a | n/a | **DISCARD** |

## Verification of Space mock mode

With `ANYFLOW2_MOCK=1 python app.py` and gradio 6.33.0, the `/t2va` and `/ref2va` endpoints were driven through `gradio_client`. The checks covered 1 image, 5 images (rejected: "at most 4"), video only, an empty caption and no references. Gallery payloads in the gradio 6 `{"image": ..., "caption": ...}` shape are handled correctly by `_gallery_paths`.

## Converter / loader assessment

A diffusers or safetensors converter for AnyFlow 2.0 is **not** high-value right now:

1. The released adapters load cleanly through the repo's own PEFT path (F5).
2. diffusers 0.42.1 has no AnyFlow 2.0 classes. AnyFlow 2.0's continuous-basis head (`basis_proj`, 128 bases) and `r_timestep` forward are repo-local, so a diffusers-native loader would need upstream diffusers model and pipeline classes first. That is the PR 5 / `diffusers#13745` pattern, and the maintainers must drive it.
3. The only third-party safetensors (tela) is a lossless relabel (F7).

Revisit if the maintainers upstream AnyFlow 2.0 classes to diffusers.

## Reproduce

```bash
python tools/remote_pt_keys.py https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections/resolve/main/H3-T2VA-33B/AnyFlow2-H3-T2VA-33B-4step.pt > /tmp/hf/AnyFlow2-H3-T2VA-33B-4step.keys.json
# download transformer/config.json files for Wan2.1-T2V-14B-Diffusers and MiniMax-H3 (transformer, transformer_ref) into /tmp/hf (see script)
python tools/meta_key_contract.py AnyFlow2.0 wan flux1 h3_t2va h3_ref2va   # -> ALL_MATCH
python tools/bench_ref_decode.py <app.py> <long_reference.mp4>             # F2 before/after
```
