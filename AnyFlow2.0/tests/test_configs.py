"""Every shipped config resolves to registered classes and loadable assets (no GPU, no weights)."""
import glob
import os

import pytest
from omegaconf import OmegaConf

import anyflow.models  # noqa: F401  (registers models)
import anyflow.pipelines  # noqa: F401
import anyflow.trainers  # noqa: F401
from anyflow.data import build_dataset
from anyflow.utils.registry import DATASET_REGISTRY, MODEL_REGISTRY, PIPELINE_REGISTRY, TRAINER_REGISTRY

CONFIGS = sorted(glob.glob('options/*/*/*.yml'))


def load(path):
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def test_configs_found():
    assert len(CONFIGS) == 10


@pytest.mark.parametrize('path', CONFIGS)
def test_config_registry_names(path):
    cfg = load(path)
    assert cfg['mode'] in ('train', 'eval')
    assert TRAINER_REGISTRY.get(cfg['train']['train_pipeline'])
    assert PIPELINE_REGISTRY.get(cfg['val']['val_pipeline'])
    for name, model_cfg in cfg['models'].items():
        if isinstance(model_cfg, dict) and 'model_type' in model_cfg:
            assert MODEL_REGISTRY.get(model_cfg['model_type']), name
    for name, dataset in cfg['datasets'].items():
        assert DATASET_REGISTRY.get(dataset['type']), name


@pytest.mark.parametrize('path', [p for p in CONFIGS if '/test/' in p])
def test_eval_config_benchmarks(path):
    cfg = load(path)
    val_sets = [name for name in cfg['datasets'] if name.startswith('val')]
    assert val_sets
    for name in val_sets:
        # anyflow.main indexes eval_cfg[benchmark_name] for every val_* dataset.
        assert name in cfg['val']['eval_cfg'], name
        dataset_cfg = {k: v for k, v in cfg['datasets'][name].items() if k != 'dataloader_cfg'}
        assert len(build_dataset(dataset_cfg)) > 0


@pytest.mark.parametrize('path', CONFIGS)
def test_local_asset_paths_exist(path):
    cfg = load(path)
    for name, dataset in cfg['datasets'].items():
        for key in ('prompt_path', 'json_path'):
            value = dataset.get(key)
            if value and value.startswith('assets/'):
                assert os.path.isfile(value), (name, value)
