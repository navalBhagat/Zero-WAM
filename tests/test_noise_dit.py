"""Flow direction, objective, gradients and portable checkpoint coverage."""
from dataclasses import asdict
from types import MethodType

import torch

from wan_va.noise_inversion.adapter import AdapterConfig, load_adapter
from wan_va.noise_inversion.dit import NoiseFlowAdapter


def inputs():
    noise = torch.randn(1, 48, 2, 4, 4)
    return noise, noise.clone(), noise.clone(), torch.randn(1, 30, 2, 16, 1)


def model():
    return NoiseFlowAdapter(AdapterConfig(
        architecture="dit", width=32, layers=1, heads=4, context_tokens=8, flow_steps=4,
    ))


def test_identity_gradients_checkpoint(tmp_path):
    adapter = model()
    noise, demo, robot, actions = inputs()
    assert torch.equal(adapter(noise, demo, robot, actions), noise)
    loss, _ = adapter.flow_loss(noise, noise * 0.5, torch.ones_like(noise), demo, robot, actions)
    loss.backward()
    assert adapter.output.weight.grad.abs().sum() > 0
    path = tmp_path / "adapter.pt"
    torch.save(dict(config=asdict(adapter.config), model=adapter.state_dict()), path)
    restored = load_adapter(path, "cpu")
    assert isinstance(restored, NoiseFlowAdapter)
    assert torch.equal(restored(noise, demo, robot, actions), noise)


def test_negative_time_steps_reach_corrected_endpoint():
    adapter = model()
    noise, demo, robot, actions = inputs()
    target = noise * 0.5
    times = []

    def velocity(self, state, t, context, chunk=0):
        times.append(float(t[0]))
        return noise - target

    adapter.velocity = MethodType(velocity, adapter)
    assert torch.allclose(adapter(noise, demo, robot, actions, chunk=1), target, atol=1e-6)
    assert times == [1, 0.75, 0.5, 0.25]
    mask = torch.ones_like(noise)
    loss, _ = adapter.flow_loss(noise, target, mask, demo, robot, actions)
    assert loss == 0
