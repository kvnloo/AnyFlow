from omegaconf import OmegaConf

from slurm.base import SlurmBase, SlurmBaseConfig
from slurm.eval_metrics import SlurmEvalMetrics, SlurmEvalMetricsConfig

CONFIG = 'options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml'


def test_interactive_prints_runnable_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'cfg.yml').write_text('mode: eval\n')
    SlurmBase(SlurmBaseConfig(config_path='cfg.yml', interactive=True, gpus_per_node=4)).launch()
    out = capsys.readouterr().out
    assert 'torchrun --nnodes=1 --nproc_per_node=4 -m anyflow.main config_path=cfg.yml' in out
    # anyflow.main reads OmegaConf.from_cli().config_path
    assert OmegaConf.from_cli(out.split()[-1:]).config_path == 'cfg.yml'


def test_single_gpu_script_uses_torchrun():
    # dist_init() requires RANK/LOCAL_RANK/WORLD_SIZE, which plain `python` does not set.
    script = SlurmBase(SlurmBaseConfig(config_path=CONFIG, gpus_per_node=1)).generate_bash_script()
    assert 'torchrun --nnodes=1 --nproc_per_node=1 ' in script
    assert '\npython -m' not in script


def test_single_gpu_eval_script_uses_torchrun(tmp_path):
    cfg = SlurmEvalMetricsConfig(config_path=CONFIG, gpus_per_node=1, benchmark_name='val_vbench',
                                 save_root_dir=str(tmp_path), eval_env='/envs/vbench')
    script = SlurmEvalMetrics(cfg).generate_bash_script()
    assert 'torchrun --nnodes=1 --nproc_per_node=1 ' in script
    assert f'-m anyflow.metrics.run_eval config_path={CONFIG} benchmark_name=val_vbench save_root_dir={tmp_path}\n' in script


def test_batch_script_matches_cli_contract():
    script = SlurmBase(SlurmBaseConfig(config_path=CONFIG, num_nodes=2, account='acct', partition='batch')).generate_bash_script()
    assert script.startswith('#!/bin/bash\n')
    assert '#SBATCH -N 2' in script and '#SBATCH -A acct' in script
    assert '--rdzv_endpoint $head_node_ip:$TORCHRUN_PORT' in script
    assert f'-m anyflow.main config_path={CONFIG}\n' in script
