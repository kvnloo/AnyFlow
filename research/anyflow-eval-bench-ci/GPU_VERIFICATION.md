# GPU verification checklist for `groot` (before any upstream promotion)

Goal: prove that real 4-step inference works for Wan2.1 / FLUX / H3 on our hardware, and that the two fixes behave correctly in practice. Run everything from `AnyFlow2.0/` on branch `research/anyflow-eval-bench-ci`, which includes both fixes. Record every command's exit code, wall time and peak VRAM in the PR thread.

## 0. Preflight

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi | head -4            # the cu128 wheels need a driver that supports CUDA >= 12.8
df -h .                         # Wan 14B + H3 + LoRAs need several hundred GB
which sbatch || echo "no slurm" # expected: no slurm, which exercises fix #1 for real
```

Rough bf16 weight sizes, from parameter counts only (measure, don't trust): FLUX.1 ≈ 24 GB transformer + ≈ 9.5 GB T5-XXL; Wan2.1-14B ≈ 28 GB + ≈ 11 GB umT5-XXL; H3-33B ≈ 66 GB plus a Qwen3-VL text encoder and the video/audio VAEs. `demo.py` puts every component on one device, so H3 may not fit on an 80 GB card. Record any OOM as a finding; don't patch around it.

## 1. Environment (README steps 1–2, verbatim)

```bash
conda create -n anyflow2 python=3.11 -y && conda activate anyflow2
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt --no-build-isolation
pip freeze > /tmp/groot-freeze.txt   # attach to the receipt
```

## 2. CPU suite on groot (same result expected as the sandbox)

```bash
python -m pytest tests -q            # expect: 74 passed, 1 xfailed
```

## 3. Weights (README "Download base models / LoRAs")

```bash
hf download dc-ai/AnyFlow2-LoRA-Collections --local-dir experiments/pretrained_models/AnyFlow2-LoRA-Collections
hf download Wan-AI/Wan2.1-T2V-14B-Diffusers --local-dir experiments/pretrained_models/Wan2.1-T2V-14B-Diffusers
hf download black-forest-labs/FLUX.1-dev --local-dir experiments/pretrained_models/FLUX.1-dev
hf download black-forest-labs/flux-3-image-klein-base --local-dir experiments/pretrained_models/flux-3-image-klein-base
hf download black-forest-labs/flux-3-image-klein-pup  --local-dir experiments/pretrained_models/flux-3-image-klein-pup
hf download MiniMaxAI/MiniMax-H3 --exclude "FL2VA/*" "Ref2VA/*" --local-dir experiments/pretrained_models/MiniMax-H3
```

## 4. Real 4-step inference (`demo.py`, seed 1, one GPU)

Run each task twice (A, then B) to check determinism, and sample VRAM in parallel:

```bash
for task in flux1_t2i flux3_t2i wan_t2v h3_t2va h3_ref2va; do
  for run in A B; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /tmp/vram_${task}_${run}.txt & SMI=$!
    /usr/bin/time -v python demo.py task=$task save_dir=results/groot_$run 2> /tmp/time_${task}_${run}.txt
    echo "$task $run exit=$?"; kill $SMI
    echo "peak_MiB=$(sort -n /tmp/vram_${task}_${run}.txt | tail -1) wall=$(grep Elapsed /tmp/time_${task}_${run}.txt)"
  done
done
```

Output checks. Each should print `OK`:

```bash
python - <<'EOF'
import json, subprocess, numpy as np
from PIL import Image
expect = {  # from demo.py
    'flux1_t2i.png': dict(size=(1024, 1024)), 'flux3_t2i.png': dict(size=(1024, 1024)),
    'wan_t2v.mp4': dict(w=832, h=480, frames=81, fps=16, audio=False),
    'h3_t2va.mp4': dict(w=1344, h=768, frames=124, fps=24, audio=True),
    'h3_ref2va.mp4': dict(w=1344, h=768, frames=124, fps=24, audio=True),
}
def frames(path):
    import decord
    reader = decord.VideoReader(path)
    return reader.get_batch(range(len(reader))).asnumpy().astype(np.float32) / 255
for name, e in expect.items():
    a, b = f'results/groot_A/{name}', f'results/groot_B/{name}'
    if name.endswith('.png'):
        x, y = (np.asarray(Image.open(p), dtype=np.float32) / 255 for p in (a, b))
        assert Image.open(a).size == e['size'], name
    else:
        info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', a]))
        v = [s for s in info['streams'] if s['codec_type'] == 'video'][0]
        assert (v['width'], v['height']) == (e['w'], e['h']), name
        assert int(v['nb_frames']) == e['frames'] and eval(v['r_frame_rate']) == e['fps'], name
        assert any(s['codec_type'] == 'audio' for s in info['streams']) == e['audio'], name
        x, y = frames(a), frames(b)
    assert np.isfinite(x).all() and x.std() > 0.02, f'{name}: blank/NaN output'
    print(name, 'OK', 'A/B max|diff| =', float(np.abs(x - y).max()))
EOF
```

Look at each output by eye: is it a coherent subject that matches the prompt, with no checkerboard or grey frames? Note the A/B diff. Seeded runs should be near-identical; large drift points to nondeterministic kernels, not a bug.

## 5. Eval-pipeline smoke (Wan, 1 GPU, 2 VBench prompts × 5 seeds)

Build tiny subsets and override them through `anyflow.main`'s OmegaConf CLI merge:

```bash
python - <<'EOF'
import json
vb = json.load(open('assets/benchmark/vbench/vbench_full_info.json'))[:2]
json.dump(vb, open('/tmp/vbench_2.json', 'w'))
json.dump(json.load(open('assets/validation/wan/eval_caption_t2v.json'))[:1], open('/tmp/wan_sample_1.json', 'w'))
EOF
CFG=options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml
torchrun --nnodes 1 --nproc_per_node=1 --master_port 12345 -m anyflow.main config_path=$CFG \
    datasets.val_vbench.json_path=/tmp/vbench_2.json datasets.sample.prompt_path=/tmp/wan_sample_1.json 2>&1 | tee /tmp/wan_eval.log
OUT=results/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16/visualization/val_vbench/iter_final/sample_step_4
ls $OUT/samples/*.mp4 | wc -l                                   # expect 10
grep -c "Run scoring separately with torchrun -m anyflow.metrics.run_eval" /tmp/wan_eval.log   # fix #1: expect 1
grep -c "sbatch: not found\|submitted external evaluation" /tmp/wan_eval.log                    # fix #1: expect 0
```

Without fix #1 (on `main`), the same run logs `sh: 1: sbatch: not found` followed by `Wrote and submitted external evaluation script`. Run it once on `main` too, for a before/after receipt.

Diversity metric on real videos. This downloads V-JEPA2-L and VideoMAEv2-giant at pinned revisions:

```bash
python -m anyflow.metrics.diversity save_root_dir=$OUT metadata_path=/tmp/vbench_2.json
# expect diversity_results.json with num_prompts=2, num_videos=10, finite vjepa2_/videomaev2_{cosine,l2} > 0
```

Optional full scoring: install `guyuchao/anyflow2-vbench` into its own env per the README, then run:
`torchrun --nproc_per_node=1 -m anyflow.metrics.run_eval config_path=$CFG benchmark_name=val_vbench save_root_dir=$OUT`.
On 10 videos the VBench numbers are not meaningful. This only checks that the pipeline runs end to end.

## 6. Promotion gate

- [ ] §2 CPU suite green on groot
- [ ] §4: all 5 tasks finish, or an OOM is documented with peak VRAM. Output checks print `OK`, and the visuals are sane
- [ ] §5: 10 samples written. Fix #1 log lines are present on the branch and absent on `main`. `diversity_results.json` is finite
- [ ] Fix #2 needs a Slurm cluster. If none is available, the sandbox evidence stands (`KeyError: 'RANK'` before, torchrun after)
- [ ] Attach `/tmp/groot-freeze.txt`, peak VRAM and wall time per task to the fork PRs before any upstream promotion
