import pytest
import torch

from anyflow.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler

STEPS = (1, 2, 4, 8)
SETTINGS = [(1.0, 1.0), (10.0, 0.3), (3.0, 1.0)]


def x0_and_noise():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, 3, 4, generator=generator), torch.randn(2, 3, 4, generator=generator)


@pytest.mark.parametrize('shift,scale', SETTINGS)
def test_flowmap_timesteps(shift, scale):
    # Wan/FLUX convention: timesteps in (0, 1000], decreasing, terminal 0 implicit.
    scheduler = FlowMapDiscreteScheduler(shift=shift, final_step_size_scale=scale)
    for steps in STEPS:
        scheduler.set_timesteps(steps, device='cpu')
        t = scheduler.timesteps
        assert t.shape[0] == steps and t[0] == 1000 and t[-1] > 0
        assert torch.all(t[:-1] > t[1:])


@pytest.mark.parametrize('shift,scale', SETTINGS)
def test_h3_timesteps(shift, scale):
    # H3 convention: t' = 1 - sigma in [0, 1], increasing, terminal 1 included.
    scheduler = H3FlowMapDiscreteScheduler(shift=shift, final_step_size_scale=scale)
    for steps in STEPS:
        scheduler.set_timesteps(steps, device='cpu')
        t = scheduler.timesteps
        assert t.shape[0] == steps + 1 and t[0] == 0 and t[-1] == 1
        assert torch.all(t[:-1] < t[1:])


@pytest.mark.parametrize('steps', STEPS)
def test_flowmap_exact_velocity_reaches_x0(steps):
    # x_t = t*noise + (1-t)*x0 and v = noise - x0, so Euler steps with the true v land on x0.
    scheduler = FlowMapDiscreteScheduler(shift=10.0, final_step_size_scale=0.3)
    scheduler.set_timesteps(steps, device='cpu')
    x0, noise = x0_and_noise()
    sample = scheduler.scale_noise(x0, scheduler.timesteps[:1].repeat(2), noise)
    for t in scheduler.timesteps:
        sample = scheduler.step(noise - x0, t.repeat(2), sample, return_dict=False)[0]
    torch.testing.assert_close(sample, x0, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('steps', STEPS)
def test_h3_exact_velocity_reaches_x0(steps):
    scheduler = H3FlowMapDiscreteScheduler(shift=5.0)
    scheduler.set_timesteps(steps, device='cpu')
    x0, noise = x0_and_noise()
    sample = noise
    for t in scheduler.timesteps[:-1]:
        sample = scheduler.step(x0 - noise, t.repeat(2), sample, return_dict=False)[0]
    torch.testing.assert_close(sample, x0, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('cls', [FlowMapDiscreteScheduler, H3FlowMapDiscreteScheduler])
def test_local_noise_preserves_marginal(cls):
    # Re-noising x_s -> x_t must match the marginal x_t = t*noise + (1-t)*x0 in variance.
    scheduler = cls()
    s, t = torch.tensor([0.3]), torch.tensor([0.7])
    if cls is FlowMapDiscreteScheduler:
        s, t = s * 1000, t * 1000
    scale = scheduler._local_noise_scale(s, t, torch.zeros(1, 1)).item()
    keep = (1 - 0.7) / (1 - 0.3)
    assert (keep * 0.3) ** 2 + scale ** 2 == pytest.approx(0.7 ** 2, rel=1e-5)


def test_invalid_final_step_scale():
    with pytest.raises(ValueError):
        FlowMapDiscreteScheduler(final_step_size_scale=0.0)
    with pytest.raises(ValueError):
        FlowMapDiscreteScheduler(final_step_size_scale=0.5, shift_terminal=0.1)
