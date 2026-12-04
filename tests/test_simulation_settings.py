"""Physics engine / renderer choices the editor writes into a project's train.yaml."""
import pytest

from shared.assembly.editing import (hardware_settings, simulation_settings, write_hardware_settings,
                                     write_simulation_settings)

RECIPE = """defaults:
  - state_ppo
  - _self_
env:
  train:
    init_params:
      backend: isaaclab3
      # kept as written
      physics: ovphysx  # chosen for the apple grasp
    total_num_envs: 4
actor:
  model:
    obs_dim: null
"""


def test_choices_come_from_the_backend_and_only_their_lines_change(tmp_path):
    (tmp_path / 'scene.yaml').write_text('schema_version: 1\nname: world\nentities: []\n')
    (tmp_path / 'train.yaml').write_text(RECIPE)
    scene = tmp_path / 'scene.yaml'
    backend, choices, current = simulation_settings(scene)
    assert backend == 'isaaclab3' and set(choices) == {'physics', 'renderer'}
    assert current == {'physics': 'ovphysx', 'renderer': 'newton'}  # renderer: the backend default
    write_simulation_settings(scene, {'physics': 'newton', 'renderer': 'ovrtx'})
    assert (tmp_path / 'train.yaml').read_text() == RECIPE.replace(
        'physics: ovphysx  # chosen', 'physics: newton  # chosen').replace(
        '  # chosen for the apple grasp\n', '  # chosen for the apple grasp\n      renderer: ovrtx\n')
    assert simulation_settings(scene)[2] == {'physics': 'newton', 'renderer': 'ovrtx'}
    with pytest.raises(ValueError, match='physics must be one of'):
        write_simulation_settings(scene, {'physics': 'bullet'})

def test_the_gpus_of_a_run_are_one_placement_line(tmp_path):
    (tmp_path / 'scene.yaml').write_text('schema_version: 1\nname: world\nentities: []\n')
    (tmp_path / 'train.yaml').write_text(RECIPE)
    scene = tmp_path / 'scene.yaml'
    assert hardware_settings(scene) == {'gpus': [0], 'custom': None}  # the shared PPO recipe's placement
    write_hardware_settings(scene, [3, 0, 1])  # a project without a cluster block gets one
    assert (tmp_path / 'train.yaml').read_text() == RECIPE + 'cluster:\n  component_placement:\n    actor,env,rollout: 0-1,3\n'
    write_hardware_settings(scene, [2])  # then only that line changes
    assert hardware_settings(scene)['gpus'] == [2] and (tmp_path / 'train.yaml').read_text().count('cluster:') == 1
    with pytest.raises(ValueError, match='至少选一块'):
        write_hardware_settings(scene, [])
    # Components placed apart are shown, not rewritten.
    (tmp_path / 'train.yaml').write_text(RECIPE + 'cluster:\n  component_placement:\n    actor: 0\n    env,rollout: 1\n')
    assert hardware_settings(scene) == {'gpus': [], 'custom': 'actor: 0；env,rollout: 1'}
    with pytest.raises(ValueError, match='不同的卡'):
        write_hardware_settings(scene, [0])


pytestmark = pytest.mark.group_core  # runs in the [core] dependency group
