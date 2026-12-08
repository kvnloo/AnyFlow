# SPDX-License-Identifier: Apache-2.0
"""CPU smoke test: the pinned diffusers must provide the FlowMap scheduler API used by AnyFlow1.0."""

import importlib

import pytest
import torch


@pytest.mark.parametrize('module', ['anyflow.pipelines', 'anyflow.trainers', 'anyflow.main'])
def test_package_imports(module):
    importlib.import_module(module)


def test_flowmap_scheduler_step_returns_prev_sample():
    from anyflow.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler

    scheduler = FlowMapDiscreteScheduler(shift=5.0)
    scheduler.set_timesteps(4)
    assert len(scheduler.timesteps) == 4 and float(scheduler.timesteps[0]) == 1000.0

    sample, velocity = torch.randn(1, 3, 4, 2, 2), torch.randn(1, 3, 4, 2, 2)
    t, r = scheduler.timesteps[0].expand(1, 3), scheduler.timesteps[1].expand(1, 3)
    prev = scheduler.step(velocity, t, sample, r).prev_sample
    delta = (scheduler.timesteps[0] - scheduler.timesteps[1]).float() / 1000
    torch.testing.assert_close(prev, sample - delta * velocity)
