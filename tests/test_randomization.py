"""Randomization added for sim-to-real: actuator gains, latency and observation noise (no simulator needed)."""
import math

import torch
import pytest

from shared.assembly.policy_runtime import ObservationNoise, TargetDelay, TargetLag


def test_latency_sends_each_environment_its_targets_that_many_decisions_late():
    torch.manual_seed(0)
    delay = TargetDelay({'arm': (0, 2)}, num_envs=3, device='cpu')
    delay.delays['arm'][:] = torch.tensor([0, 1, 2])
    sent = [delay({'arm': torch.full((3, 1), float(step))}, {'arm': 'arm'})['arm'][:, 0].tolist() for step in range(5)]
    # Step 0 fills the line (no stale targets), then each environment lags by its own delay.
    assert sent == [[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 2, 1], [4, 3, 2]]


def test_latency_never_sends_the_previous_episode_after_a_reset():
    delay = TargetDelay({'arm': (2, 2)}, num_envs=2, device='cpu')
    for step in range(4):
        delay({'arm': torch.full((2, 1), float(step))}, {'arm': 'arm'})
    delay.reset(torch.tensor([1]))
    sent = delay({'arm': torch.full((2, 1), 10.)}, {'arm': 'arm'})['arm'][:, 0].tolist()
    assert sent == [2., 10.]  # env 0 keeps lagging; env 1 restarts on its first new target
    assert delay({'arm': torch.full((2, 1), 11.)}, {'arm': 'arm'})['arm'][1, 0] == 10.


def test_latency_leaves_robots_without_it_alone():
    delay = TargetDelay({'arm': (3, 3)}, num_envs=1, device='cpu')
    delay({'arm': torch.zeros(1, 1), 'dog': torch.zeros(1, 1)}, {'arm': 'arm', 'dog': 'dog'})
    out = delay({'arm': torch.ones(1, 1), 'dog': torch.ones(1, 1)}, {'arm': 'arm', 'dog': 'dog'})
    assert out['dog'].item() == 1. and out['arm'].item() == 0.


def test_lag_eases_each_environment_toward_its_target_with_its_own_time_constant():
    lag = TargetLag({'arm': (0.1, 0.2)}, num_envs=2, dt=0.005, device='cpu')
    lag.alphas['arm'][:] = 1 - torch.exp(-0.005 / torch.tensor([[0.1], [0.2]]))
    lag({'arm': torch.zeros(2, 1)}, {'arm': 'arm'})
    for _ in range(19):
        out = lag({'arm': torch.ones(2, 1)}, {'arm': 'arm'})['arm'][:, 0]
    # After 19 physics steps (95 ms) a first-order lag has covered 1 - exp(-t/tau) of the step.
    assert out.tolist() == pytest.approx([1 - math.exp(-0.095 / 0.1), 1 - math.exp(-0.095 / 0.2)], rel=1e-3)


def test_lag_restarts_on_the_first_target_after_a_reset_and_leaves_other_robots_alone():
    lag = TargetLag({'arm': (0.15, 0.15)}, num_envs=2, dt=0.005, device='cpu')
    for _ in range(3):
        lag({'arm': torch.zeros(2, 1), 'dog': torch.zeros(2, 1)}, {'arm': 'arm', 'dog': 'dog'})
    lag.reset(torch.tensor([1]))
    out = lag({'arm': torch.ones(2, 1), 'dog': torch.ones(2, 1)}, {'arm': 'arm', 'dog': 'dog'})
    assert out['arm'][1, 0] == 1. and 0 < out['arm'][0, 0] < 0.1 and out['dog'].eq(1.).all()


def test_latency_time_constant_is_optional_and_checked():
    from types import SimpleNamespace

    from shared.assembly import randomization as module
    root = SimpleNamespace(name='world')
    description = SimpleNamespace(root=root, index=lambda: {'world/arm': (SimpleNamespace(factory='piper_x', kind='robot'),)})
    original = module._driven
    module._driven = lambda node: True
    try:
        lagged = module.resolve({'arm': {'latency': {'steps': [1, 2], 'time_constant_s': [0.1, 0.2]}}}, description)
        assert module.latency_steps(lagged) == {'arm': (1, 2)} and module.latency_lags(lagged) == {'arm': (0.1, 0.2)}
        plain = module.resolve({'arm': {'latency': {'steps': [0, 1]}}}, description)
        assert module.latency_lags(plain) == {}
        for bad in ({'time_constant_s': [0.1, 0.2]}, {'steps': [0, 1], 'time_constant_s': [0, 0.2]},
                    {'steps': [0, 1], 'tau': [0.1, 0.2]}):
            with pytest.raises(ValueError):
                module.resolve({'arm': {'latency': bad}}, description)
    finally:
        module._driven = original


def test_observation_noise_keeps_its_bias_for_the_episode_and_redraws_it_at_reset():
    torch.manual_seed(0)
    noise = ObservationNoise({'bias': 1.0}, torch.zeros(4, 3), period=.02)
    first = noise.offset.clone()
    for _ in range(5):
        noise.advance()
    assert torch.equal(noise.offset, first)  # bias only: constant within the episode
    noise.reset(torch.tensor([0]))
    assert not torch.equal(noise.offset[0], first[0]) and torch.equal(noise.offset[1:], first[1:])


def test_observation_noise_drift_wanders_slowly_with_the_declared_spread():
    torch.manual_seed(0)
    noise = ObservationNoise({'drift': 0.5, 'drift_time': 1.0}, torch.zeros(4096, 1), period=.02)
    before = noise.offset.clone()
    noise.advance()
    step = (noise.offset - before).abs().mean()
    for _ in range(300):
        noise.advance()
    assert step < .15 and noise.offset.std() == pytest.approx(.5, rel=.1)


def test_declarations_are_checked_against_the_scene():
    from shared.assembly.randomization import _noise, _steps
    assert _steps('latency', [0, 3]) == (0, 3)
    for bad in ([1.5, 2], [2, 1], [-1, 1]):
        with pytest.raises(ValueError, match='whole numbers'):
            _steps('latency', bad)
    with pytest.raises(ValueError, match='drift_time'):
        _noise('noise', {'position': {'drift': .01}})
    with pytest.raises(ValueError, match='nonnegative'):
        _noise('noise', {'position': {'white': -1}})


pytestmark = pytest.mark.group_isaaclab3  # runs in the [isaaclab3] dependency group
