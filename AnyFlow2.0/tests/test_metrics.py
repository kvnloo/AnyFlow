import json
import math
import sys
import types

import pytest
import torch

from anyflow.metrics.diversity import build_video_groups, pairwise_distances


def test_pairwise_distances_known_values():
    features = [torch.tensor([1., 0.]), torch.tensor([0., 1.]), torch.tensor([-1., 0.]), torch.tensor([0., -1.]), torch.tensor([2., 0.])]
    out = pairwise_distances(features)
    pairs = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    cos = [1, 2, 1, 0, 1, 2, 1, 1, 2, 1]
    l2 = [math.dist(features[i].tolist(), features[j].tolist()) for i, j in pairs]
    assert out['cosine'] == pytest.approx(sum(cos) / 10)
    assert out['l2'] == pytest.approx(sum(l2) / 10)


@pytest.mark.parametrize('features', [[torch.ones(4)] * 4, [torch.ones(4)] * 4 + [torch.zeros(4)], [torch.ones(4)] * 4 + [torch.full((4,), float('nan'))]])
def test_pairwise_distances_rejects_bad_input(features):
    with pytest.raises(ValueError):
        pairwise_distances(features)


def test_build_video_groups(tmp_path):
    meta = tmp_path / 'meta.json'
    meta.write_text(json.dumps([{'prompt_en': 'a'}, {'prompt_en': 'a'}, {'prompt_en': 'b'}]))
    (tmp_path / 'samples').mkdir()
    for prompt in 'ab':
        for seed in range(5):
            (tmp_path / 'samples' / f'{prompt}-{seed}.mp4').touch()
    assert list(build_video_groups(tmp_path, meta)) == ['a', 'b']
    (tmp_path / 'samples' / 'b-4.mp4').unlink()
    with pytest.raises(FileNotFoundError, match='b-4.mp4'):
        build_video_groups(tmp_path, meta)


def fake_vbench(monkeypatch, module, cls):
    fake = types.ModuleType(module)
    setattr(fake, cls, lambda *args: None)
    monkeypatch.setitem(sys.modules, module, fake)


def write_cached(tmp_path, values):
    info = tmp_path / 'vbench_info'
    info.mkdir()
    for dim, value in values.items():
        (info / f'{dim}_eval_results.json').write_text(json.dumps({dim: [value, []]}))


def test_vbench_scores_follow_official_weights(tmp_path, monkeypatch):
    from anyflow.metrics.vbench import VBenchEvaluator
    fake_vbench(monkeypatch, 'vbench', 'VBench')
    values = {dim: 0.5 for dim in VBenchEvaluator.DIMENSIONS}
    write_cached(tmp_path, values)
    out = VBenchEvaluator(str(tmp_path), 'cpu').evaluate(str(tmp_path))
    norm = {k: (0.5 - lo) / (hi - lo) if lo <= 0.5 <= hi else float(0.5 > hi) for k, (lo, hi) in VBenchEvaluator.METRICS_NORMALIZATION_RANGES.items()}
    quality = sum(norm.get(d, 0.5) * (0.5 if d == 'dynamic_degree' else 1) for d in [
        'subject_consistency', 'background_consistency', 'motion_smoothness', 'temporal_flickering',
        'dynamic_degree', 'aesthetic_quality', 'imaging_quality']) / 6.5
    semantic = sum(norm.get(d, 0.5) for d in [
        'object_class', 'multiple_objects', 'human_action', 'color', 'spatial_relationship',
        'scene', 'appearance_style', 'temporal_style', 'overall_consistency']) / 9
    assert out['quality_score'] == pytest.approx(quality)
    assert out['semantic_score'] == pytest.approx(semantic)
    assert out['overall_score'] == pytest.approx(0.8 * quality + 0.2 * semantic)


def test_vbench_i2v_scores_bounded(tmp_path, monkeypatch):
    from anyflow.metrics.vbench_i2v import VBenchI2VEvaluator
    fake_vbench(monkeypatch, 'vbench2_beta_i2v', 'VBenchI2V')
    write_cached(tmp_path, {dim: 1.0 for dim in VBenchI2VEvaluator.DIMENSIONS})
    out = VBenchI2VEvaluator(str(tmp_path), '7-4', 'cpu').evaluate(str(tmp_path))
    assert out['quality_score'] == pytest.approx(1.0)
    assert out['i2v_score'] == pytest.approx(1.0)
    assert out['overall_score'] == pytest.approx(1.0)


def test_run_eval_rejects_unknown_benchmark():
    from anyflow.metrics.run_eval import build_evaluator
    with pytest.raises(NotImplementedError):
        build_evaluator({}, 'val_unknown', '/tmp', 'cpu')


@pytest.mark.xfail(strict=True, reason='CHECK: run_eval reads eval_cfg.vbench_i2v but anyflow.main reads eval_cfg.val_vbench_i2v')
def test_run_eval_vbench_i2v_uses_benchmark_key(monkeypatch, tmp_path):
    from anyflow.metrics.run_eval import build_evaluator
    fake_vbench(monkeypatch, 'vbench2_beta_i2v', 'VBenchI2V')
    cfg = {'val': {'eval_cfg': {'val_vbench_i2v': {'resolution': '7-4', 'env': '/envs/vbench'}}}}
    build_evaluator(cfg, 'val_vbench_i2v', str(tmp_path), 'cpu')
