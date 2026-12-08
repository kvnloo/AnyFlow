import logging
import os
from types import SimpleNamespace

import pytest

from anyflow.main import BaseTrainer


def run_eval_stage(tmp_path, caplog):
    # Mirrors the shipped test configs, which set val.eval_cfg.<bench>.env.
    trainer = BaseTrainer.__new__(BaseTrainer)
    trainer.cfg = {
        'config_path': 'options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml',
        'path': {'visualization': str(tmp_path / 'visualization')},
        'val': {'eval_cfg': {'num_inference_steps': [4], 'val_vbench': {'env': 'miniforge3-aarch64/envs/anyflow2_vbench'}}},
    }
    trainer.sample_dataloader = trainer.i2v_sample_dataloader = trainer.v2v_sample_dataloader = None
    trainer.val_dataloaders = {'val_vbench': SimpleNamespace(dataset=[])}
    trainer.train_pipeline = SimpleNamespace(validate=lambda *args: None)
    trainer.global_step = 'final'
    with caplog.at_level(logging.INFO, logger='far'):
        trainer.evaluate()
    return tmp_path / 'visualization' / 'val_vbench' / 'iter_final' / 'sample_step_4'


def test_eval_without_sbatch_logs_manual_command(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv('PATH', str(tmp_path))
    save_root_dir = run_eval_stage(tmp_path, caplog)
    assert not os.path.exists(save_root_dir / 'run_eval.sh')
    assert 'torchrun -m anyflow.metrics.run_eval' in caplog.text
    assert 'submitted' not in caplog.text


@pytest.mark.skipif(os.name != 'posix', reason='fake sbatch is a shell script')
def test_eval_with_sbatch_still_submits(tmp_path, monkeypatch, caplog):
    sbatch = tmp_path / 'sbatch'
    sbatch.write_text('#!/bin/sh\nexit 0\n')
    sbatch.chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path}:/usr/bin:/bin')
    save_root_dir = run_eval_stage(tmp_path, caplog)
    assert os.path.exists(save_root_dir / 'run_eval.sh')
    assert os.path.exists(save_root_dir / 'eval_job.json')
    assert 'submitted external evaluation script' in caplog.text
