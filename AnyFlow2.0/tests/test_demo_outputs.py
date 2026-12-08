# SPDX-License-Identifier: Apache-2.0
"""Re-running a demo task must replace its previous output (CPU-only, base models mocked)."""

import os
import types

import av
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def first_frame_mean(path):
    with av.open(path) as container:
        return next(container.decode(video=0)).to_ndarray(format='rgb24').mean()


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.chdir(ROOT)
    import demo
    return demo


def run_wan_t2v(demo, monkeypatch, save_dir, value):
    """Run demo.inference_wan_t2v with every model load mocked; the pipeline returns a constant-colour video."""
    frames = np.full((9, 32, 32, 3), value, dtype=np.float32)

    class FakePipeline:

        def __call__(self, **kwargs):
            return types.SimpleNamespace(frames=[frames])

        def to(self, device):
            return self

    fake_transformer = types.SimpleNamespace(setup_continuous_basis_model=lambda **kwargs: None)
    monkeypatch.setattr(demo.WanAnyFlow2Transformer3DModel, 'from_pretrained', lambda *args, **kwargs: fake_transformer)
    monkeypatch.setattr(demo, 'load_lora', lambda transformer, *args, **kwargs: transformer)
    monkeypatch.setattr(demo.WanAnyFlow2Pipeline, 'from_pretrained', lambda *args, **kwargs: FakePipeline())
    demo.inference_wan_t2v(save_dir)


def test_rerunning_video_task_replaces_previous_output(demo, monkeypatch, tmp_path):
    output = tmp_path / 'wan_t2v.mp4'

    run_wan_t2v(demo, monkeypatch, str(tmp_path), 0.0)  # first prompt: black video
    assert first_frame_mean(output) < 10

    run_wan_t2v(demo, monkeypatch, str(tmp_path), 1.0)  # edited prompt: white video
    assert first_frame_mean(output) > 245, 'second run kept the stale video from the first run'


def test_encode_video_still_skips_existing_outputs_by_default(tmp_path):
    from anyflow.utils.vis_util import encode_video

    output = str(tmp_path / 'sample.mp4')
    encode_video(np.zeros((9, 32, 32, 3), dtype=np.float32), fps=16, output_path=output)
    encode_video(np.ones((9, 32, 32, 3), dtype=np.float32), fps=16, output_path=output)
    assert first_frame_mean(output) < 10
