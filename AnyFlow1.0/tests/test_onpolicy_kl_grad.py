# SPDX-License-Identifier: Apache-2.0
"""CPU regression test for NVlabs/AnyFlow#11: DMD scheduler output must be unwrapped via `.prev_sample`."""

import pytest
import torch
from diffusers.configuration_utils import FrozenDict

from anyflow.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from anyflow.trainers.trainer_far_wan_anyflow_onpolicy import FAR_Wan_AnyFlow_OnPolicy_Trainer
from anyflow.trainers.trainer_wan_anyflow_onpolicy import Wan_AnyFlow_OnPolicy_Trainer


class _ConstVelocity(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        return (torch.full_like(hidden_states, self.value) + encoder_hidden_states.mean(),)


@pytest.mark.parametrize('trainer_cls', [FAR_Wan_AnyFlow_OnPolicy_Trainer, Wan_AnyFlow_OnPolicy_Trainer])
@pytest.mark.parametrize('real_guidance_scale', [None, 2.0])
def test_compute_kl_grad_uses_prev_sample(trainer_cls, real_guidance_scale):
    trainer = object.__new__(trainer_cls)
    torch.nn.Module.__init__(trainer)
    trainer._internal_dict = FrozenDict(dmd_cfg={'real_guidance_scale': real_guidance_scale})
    trainer.dmd_scheduler = FlowMapDiscreteScheduler(shift=5.0)
    trainer.discriminator, trainer.real_score = _ConstVelocity(0.5), _ConstVelocity(-0.25)
    trainer.negative_embedding = torch.full((1, 4, 8), 1.0)

    torch.manual_seed(0)
    noisy_latent = torch.randn(1, 4, 3, 2, 2)  # b c f h w; FAR transposes, Wan uses dims as-is
    pred_video = torch.randn_like(noisy_latent)
    timesteps = torch.tensor([600.0])
    prompt_embeds = torch.zeros(1, 4, 8)

    grad = trainer._compute_kl_grad(noisy_latent, pred_video, timesteps, prompt_embeds)

    sigma = 0.6
    fake = noisy_latent - sigma * 0.5
    real = noisy_latent - sigma * -0.25
    if real_guidance_scale:
        real_uncond = noisy_latent - sigma * 0.75
        real = real + (real - real_uncond) * real_guidance_scale
    expected = (fake - real) / (pred_video - real).abs().mean(dim=[1, 2, 3, 4], keepdim=True)
    assert isinstance(grad, torch.Tensor)
    torch.testing.assert_close(grad, expected)
