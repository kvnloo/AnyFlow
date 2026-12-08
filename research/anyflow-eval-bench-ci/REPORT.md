# Lane 4 — `anyflow-eval-bench-ci` research report

- Upstream: `NVlabs/AnyFlow` `main` @ `4574824f514fbd34db6e67e4e80ba52dd31e254c` (fork `kvnloo/AnyFlow` `main` identical)
- Scope: `AnyFlow2.0/anyflow/metrics/*`, `anyflow/data/*`, `anyflow/main.py`, `main.sh`, `slurm/`, `slurm.sh`, `requirements.txt`, `.pre-commit-config.yaml`
- Environment: Ubuntu sandbox, CPU only, Python 3.11.15, torch 2.15.0+cpu, diffusers 0.42.1, transformers 5.14.1, peft 0.20.0 (the pins from `requirements.txt`), Slurm 23.11.4 single node (installed locally to check Slurm behavior)

## Findings

Gate: Q1 behavior + repro, Q2 requirement (real contract), Q3 impact, Q4 minimal fix + RED->GREEN, Q5 policy/taste.

| # | Finding | Q1 | Q2 | Q3 | Q4 | Q5 | Disposition |
|---|---|---|---|---|---|---|---|
| 1 | **Eval stage runs `sbatch` on hosts without Slurm and logs a false "submitted" message.** All 5 shipped test configs set `val.eval_cfg.<bench>.env: miniforge3-aarch64/envs/...`. `main.py:106` writes `run_eval.sh` and calls `os.system('sbatch …')`, which prints `sh: 1: sbatch: not found`. It then logs `Wrote and submitted external evaluation script` and never prints the `torchrun -m anyflow.metrics.run_eval …` hint. | ✅ `tests/test_eval_dispatch.py` | ✅ README "Generate benchmark samples / Single-machine evaluation" is a documented path | Single-node users (e.g. `groot`) are told scoring was submitted when it wasn't, and the only manual-scoring command is hidden | ✅ 1 line: `… .get('env') and shutil.which('sbatch')`. Slurm hosts are unchanged (control test with a fake `sbatch`) | ✅ | **READY_FOR_HUMAN_REVIEW**: `fix/eval-dispatch-no-sbatch` |
| 2 | **The Slurm launcher emits commands the entrypoints can't run.** (a) `interactive=true` raises `AttributeError: 'SlurmBase' object has no attribute 'yaml_path'`, and would have printed `yaml=…`, which `anyflow.main` doesn't read. (b) `gpus_per_node=1` emits `python -m …`, but `dist_init()` reads `os.environ['RANK']` and fails with `KeyError: 'RANK'`. (b) also affects the auto-submitted eval job after single-GPU generation, because `write_eval_script` sets `gpus_per_node=LOCAL_WORLD_SIZE=1`. | ✅ `tests/test_slurm.py`, plus `python -m anyflow.metrics.run_eval …` failing with `KeyError: 'RANK'` | ✅ public `SlurmBaseConfig.interactive` and `gpus_per_node` fields | Single-GPU Slurm jobs die at startup; the interactive helper crashes | ✅ 3+/8−: always use `torchrun` and print `config_path=` | ✅ | **READY_FOR_HUMAN_REVIEW**: `fix/slurm-interactive-config-path` |
| 3 | `run_eval.build_evaluator('val_vbench_i2v')` reads `cfg['val']['eval_cfg']['vbench_i2v']['resolution']`, but `main.py` indexes `eval_cfg['val_vbench_i2v']`. A config needs both keys or it hits a `KeyError` | ✅ strict `xfail` test | ⚠️ no shipped I2V config or documented I2V eval | Latent | trivial (`eval_cfg[benchmark_name]`) | ⚠️ unsolicited | **CHECK** (wait until an I2V test config ships) |
| 4 | The shipped test configs hard-code an internal aarch64 cluster env (`miniforge3-aarch64/envs/anyflow2_*`). This is the root cause of #1. On a Slurm host the generated script prepends a nonexistent relative `PATH` entry | ✅ | ⚠️ README says to set `env` yourself | Covered by #1 off-Slurm | config-only | ⚠️ maintainer workflow | **CHECK** |
| 5 | The repo fails its own pre-commit: `pre-commit run --all-files` changes 58 files (isort, quotes, EOF, requirements order) and reports 65× E501. `AnyFlow2.0/.pre-commit-config.yaml` is dead: pre-commit only reads the repo-root config, and `exclude: '^assets/'` can never match `AnyFlow2.0/assets` | ✅ | ⚠️ README step 3 is "optional" | Hooks rewrite unrelated files on first commit | ❌ the fix is a mass reformat | ❌ giant-refactor smell (cf. closed `#9`) | **CHECK**: CI uses a pyflakes-only gate instead (1 pre-existing F401) |
| 6 | `#SBATCH --output=<run_dir>/slurm_out/…` while `launch()` only creates `run_dir` | ✅ tested on real Slurm 23.11.4 | — | **None**: Slurm created `slurm_out/` and the job COMPLETED | — | — | **DISCARD** |
| 7 | VBench T2V: 4730 samples map to only 4720 output files (`{prompt_en}-{idx}.mp4`) | ✅ | — | **None**: the 2 prompts listed under two dimensions have identical seeds and `aug_prompt_en` (the VBench design) | — | — | **DISCARD** (locked in by test) |
| 8 | `requirements.txt` resolvability | ✅ `uv pip compile` on py3.11 resolves; all pins exist | — | `numpy<2` forces `opencv-python(-headless)==4.11.0.86` via backtracking. torch, `--no-build-isolation` for detectron2, and the benchmark envs are documented in the README | — | — | **DISCARD** |
| 9 | VBench fork contract (`guyuchao/VBench@1352764`) | ✅ `evaluate()` returns `{dim: results[0]}` and caches `{dim: [score, per_video]}`, so the `[0]` read in `vbench*.py` is correct. Normalization ranges and weights (quality /6.5, semantic /9, 0.8/0.2) match official VBench | — | — | locked in by tests | — | **DISCARD** (no bug) |
| 10 | `PromptDataset` with an `image` entry and no `preprocess_cfg` raises `AttributeError: self.transform` | ✅ by reading | ❌ no shipped prompt file has `image` | — | — | — | **DISCARD** |

Cross-lane note for Lane 1 (not verified here): the FLUX.1 and FLUX.3 train configs set `train.total_iter: 5000`, but the README training table says "3,000 iter". The config names say `1k` and `5k`.

## Evidence

```
# 1 RED (main.py @ 4574824)
sh: 1: sbatch: not found
INFO far:main.py:110 Wrote and submitted external evaluation script for val_vbench: …/sample_step_4/run_eval.sh.
FAILED tests/test_eval_dispatch.py::test_eval_without_sbatch_logs_manual_command
1 failed, 1 passed
# 1 GREEN
2 passed

# 2 RED (slurm/base.py @ 4574824)
$ python -m slurm.base config_path=options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml interactive=true
AttributeError: 'SlurmBase' object has no attribute 'yaml_path'
$ python -m anyflow.metrics.run_eval config_path=… benchmark_name=val_vbench save_root_dir=/tmp/se   # what gpus_per_node=1 runs
KeyError: 'RANK'
FAILED tests/test_slurm.py::test_interactive_prints_runnable_command - AttributeError
FAILED tests/test_slurm.py::test_single_gpu_script_uses_torchrun
FAILED tests/test_slurm.py::test_single_gpu_eval_script_uses_torchrun
3 failed, 1 passed
# 2 GREEN
4 passed
$ torchrun --nnodes=1 --nproc_per_node=1 -m anyflow.metrics.run_eval …   # gets past RANK; on a CPU host it stops at CUDA, as expected
[run_eval] before dist_init rank=0 local_rank=0

# 6 Slurm 23.11.4: job with --output=/tmp/slurmtest/run_a/slurm_out/%j.out and no slurm_out/
JobId=7 JobName=t_run_a  JobState=COMPLETED ExitCode=0:0   ; slurm_out/7.out created
```

## Zero-GPU CPU smoke suite (`AnyFlow2.0/tests/`)

Run with `cd AnyFlow2.0 && python -m pytest tests -q`: **74 passed, 1 xfailed in ~4 s** on a 4-vCPU sandbox. No weights, no GPU, no network.

| File | What it locks in |
|---|---|
| `test_configs.py` | All 10 train/test configs load. `train_pipeline`, `val_pipeline`, every `model_type` and every dataset `type` resolve in the registries (this imports every trainer, pipeline and model). Every `val_*` dataset has an `eval_cfg` entry and builds. Every `assets/` path exists |
| `test_datasets.py` | The benchmark datasets write unique output paths (ImageBench 10952, VABench 5117, VBench-I2V 1118). VBench T2V collisions are identical (#7). The T2V layout matches `diversity.build_video_groups` (944 prompts × 5). `TextPromptDataset` resolution buckets |
| `test_sampler.py` | `DistributedRangedSampler`: ranks cover the dataset with and without shuffle, chunked or not, including n < world. Resume via `set_iter_index` replays the same order. Seeded shuffle. `DistributedResolutionBatchSampler` gives single-resolution global batches, disjoint ranks, resume, and errors on an empty bucket |
| `test_schedulers.py` | FlowMap (Wan/FLUX) and H3 timestep conventions (range, monotonicity, length, for 1/2/4/8 steps × shift/final_step_size_scale). Euler steps with the exact velocity reach x0. Local re-noise matches the marginal variance (`(keep·s)² + σ² = t²`). Argument validation |
| `test_metrics.py` | `pairwise_distances` against hand-computed cosine/L2 values, and rejection of wrong count, zero or NaN features. `build_video_groups` dedup and missing-file reporting. VBench quality/semantic/overall weights, with fake cached results. VBench-I2V bounds. Unknown benchmark. #3 as a strict xfail |
| `test_eval_dispatch.py` | #1 (with and without `sbatch` on PATH) |
| `test_slurm.py` | #2, plus the multi-node script contract |

CI feasibility: `.github/workflows/anyflow2-cpu-smoke.yml` uses ubuntu-latest, uv, Python 3.11, CPU torch, and `tests/requirements-ci.txt`. That file is `requirements.txt` minus detectron2/dreamsim/VBench/pre-commit, so the install needs no compiler or GPU. There is a non-blocking pyflakes step. Keep this fork-local: upstream has no tests or CI and has not asked for them.

## GPU verification plan

See [`GPU_VERIFICATION.md`](GPU_VERIFICATION.md).
