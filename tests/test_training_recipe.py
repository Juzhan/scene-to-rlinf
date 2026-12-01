"""The training page's settings: the recipe's steps and rates, the starting points (档位) and domain randomization,
read from and written into a project's train.yaml."""
import pytest

from shared.assembly.editing import (
    CUSTOM, TIERS, TRAINING_FIELDS, tier_of, training_recipe, write_randomization, write_training_recipe)
from shared.assembly.randomization import KINDS, default, entries, spec_of

RECIPE = """defaults:
  - state_ppo
  - _self_
runner:
  max_epochs: 1500  # long enough
  save_interval: 50
  keep_last_checkpoints: 1
algorithm:
  update_epoch: 5
env:
  train:
    total_num_envs: 64
    max_steps_per_rollout_epoch: 16
    max_episode_steps: 400
    init_params:
      backend: isaaclab3
      physics: newton
actor:
  optim:
    lr: 0.001
    value_lr: 0.001
  model:
    hidden_dims: [128, 128]
    action_std: 1.0
"""
SCENE = """schema_version: 1
name: world
entities:
  - name: robot
    factory: go2
    parameters: {}
"""


def project(tmp_path):
    (tmp_path / 'scene.yaml').write_text(SCENE)
    (tmp_path / 'train.yaml').write_text(RECIPE)
    return tmp_path / 'scene.yaml'


def test_the_recipe_reads_the_run_steps_and_its_rates(tmp_path):
    found = training_recipe(project(tmp_path))
    values = {field['name']: field['value'] for field in found['fields']}
    assert values == {'total_num_envs': 64, 'max_steps_per_rollout_epoch': 16, 'max_episode_steps': 400,
                      'max_epochs': 1500, 'save_interval': 50, 'keep_last_checkpoints': 1, 'update_epoch': 5,
                      'lr': 0.001, 'value_lr': 0.001, 'action_std': 1.0, 'keep_old_weights': True}
    assert found['randomization'] == []
    assert all(field['label'] and (field.get('boolean') or field['min'] <= field['value'] <= field['max'])
               for field in found['fields'])
    # Only the lines of the settings written change; a comment after a value stays.
    write_training_recipe(project(tmp_path), {'max_epochs': 20, 'lr': 0.0005})
    text = (tmp_path / 'train.yaml').read_text()
    assert 'max_epochs: 20  # long enough' in text and 'lr: 0.0005\n' in text and 'value_lr: 0.001' in text
    # 保留中间权重 comes from the shared recipe until the project writes it
    write_training_recipe(tmp_path / 'scene.yaml', {'keep_old_weights': False})
    assert 'keep_old_weights: false' in (tmp_path / 'train.yaml').read_text()
    assert not {f['name']: f['value'] for f in training_recipe(tmp_path / 'scene.yaml')['fields']}['keep_old_weights']
    assert set(text.splitlines()) ^ set(RECIPE.splitlines()) == {'  max_epochs: 1500  # long enough', '  max_epochs: 20  # long enough',
                                                                '    lr: 0.001', '    lr: 0.0005'}
    with pytest.raises(ValueError, match='整数'):
        write_training_recipe(project(tmp_path), {'total_num_envs': 2.5})
    with pytest.raises(ValueError, match='之间'):
        write_training_recipe(project(tmp_path), {'total_num_envs': 0})
    with pytest.raises(ValueError, match='未知'):
        write_training_recipe(project(tmp_path), {'nope': 1})


def test_a_setting_the_project_leaves_to_the_shared_recipe_is_shown_and_can_be_written(tmp_path):
    scene = project(tmp_path)
    (tmp_path / 'train.yaml').write_text(RECIPE.split('actor:')[0] + 'actor:\n  global_batch_size: 64\n')
    rates = {field['name']: field for field in training_recipe(scene)['fields'] if field['name'] in ('lr', 'value_lr')}
    assert all(field['inherited'] and field['value'] > 0 for field in rates.values())
    write_training_recipe(scene, {'lr': 0.0005})
    write_training_recipe(scene, {'value_lr': 0.0004})
    found = {field['name']: field for field in training_recipe(scene)['fields']}
    assert (found['lr']['value'], found['value_lr']['value']) == (0.0005, 0.0004)
    assert not found['lr']['inherited'] and found['total_num_envs']['value'] == 64
    assert 'global_batch_size: 64' in (tmp_path / 'train.yaml').read_text()


def test_a_starting_point_is_the_numbers_it_sets(tmp_path):
    """档位 are values, not a name kept in the file: choosing one writes its numbers, and it reads back while they match."""
    quick = next(tier for tier in TIERS if tier['name'] == 'quick')
    assert tier_of({'total_num_envs': 64, 'max_epochs': 1500, 'save_interval': 50,
                    'max_steps_per_rollout_epoch': 16}) == 'custom'
    scene = project(tmp_path)
    write_training_recipe(scene, quick['values'])
    values = {field['name']: field['value'] for field in training_recipe(scene)['fields']}
    assert tier_of(values) == 'quick' and CUSTOM['name'] == 'custom'
    write_training_recipe(scene, {'max_epochs': 21})
    values = {field['name']: field['value'] for field in training_recipe(scene)['fields']}
    assert tier_of(values) == 'custom'  # one number away from the starting point
    for tier in TIERS:  # every starting point only names settings the editor has
        assert set(tier['values']) <= {field['name'] for field in TRAINING_FIELDS}


def test_the_randomization_table_is_readable_and_written_back(tmp_path):
    scene = project(tmp_path)
    rows = [{'kind': 'mass', 'entity': 'robot', 'args': {'operation': 'scale', 'range': [0.8, 1.2]}},
            {'kind': 'friction', 'entity': 'robot', 'args': {'range': [0.4, 1.0]}},
            {'kind': 'push', 'entity': 'robot', 'args': {'interval': [8, 12], 'x': [-0.5, 0.5]}},
            {'kind': 'actuator', 'entity': 'robot', 'args': {'stiffness': [0.5, 1.0], 'damping': [0.5, 1.5]}},
            {'kind': 'latency', 'entity': 'robot', 'args': {'steps': [0, 2]}},
            {'kind': 'noise', 'entity': 'robot', 'args': {'bias': 0.003, 'drift': 0.0, 'drift_time': 0.0, 'white': 0.001}}]
    assert set(KINDS) == {row['kind'] for row in rows} and all(default(kind) for kind in KINDS)
    assert write_randomization(scene, rows)
    text = (tmp_path / 'train.yaml').read_text()
    assert ('      randomization:\n        robot:\n          mass:\n            scale: [0.8, 1.2]\n'
            '          friction: [0.4, 1]\n') in text
    assert '          push:\n            interval_s: [8, 12]\n            velocity:\n              x: [-0.5, 0.5]\n' in text
    assert '          latency:\n            steps: [0, 2]\n' in text
    back = training_recipe(scene)['randomization']
    assert [row['kind'] for row in back] == [row['kind'] for row in rows]
    assert spec_of(back) == spec_of(rows)
    # Written again without one row: that property leaves the file, the rest stay.
    assert write_randomization(scene, rows[1:])
    assert 'mass' not in (tmp_path / 'train.yaml').read_text().split('randomization:')[1]
    assert write_randomization(scene, [])  # an empty table removes the block
    assert 'randomization' not in (tmp_path / 'train.yaml').read_text()
    assert training_recipe(scene)['randomization'] == []


def test_a_property_the_fields_do_not_cover_is_read_and_kept(tmp_path):
    """A per-body mass, a com, extra push axes: shown as they are (not editable here) and written back unchanged."""
    scene = project(tmp_path)
    spec = {'robot': {'mass': {'bodies': ['base'], 'add': [-1.0, 3.0]},
                      'com': {'bodies': ['base'], 'x': [-0.03, 0.03]}}}
    (tmp_path / 'train.yaml').write_text(RECIPE.split('      physics: newton\n')[0] + '      physics: newton\n'
                                         '      randomization:\n        robot:\n          mass:\n'
                                         '            bodies: [base]\n            add: [-1, 3]\n'
                                         '          com:\n            bodies: [base]\n            x: [-0.03, 0.03]\n'
                                         + RECIPE.split('      physics: newton\n')[1])
    rows = training_recipe(scene)['randomization']
    assert [(row['kind'], row.get('property'), row['entity']) for row in rows] == [('raw', 'mass', 'robot'), ('raw', 'com', 'robot')]
    assert all(row['kind'] == 'raw' and row['note'] and row['raw'] for row in rows)
    assert [row['label'] for row in rows] == ['质量', '质心']
    assert entries(spec) == rows
    write_randomization(scene, rows)
    assert spec_of(training_recipe(scene)['randomization']) == spec


def test_what_a_robot_alone_can_have_is_refused_for_a_box(tmp_path):
    scene = project(tmp_path)
    (tmp_path / 'scene.yaml').write_text(SCENE + """  - name: box
    factory: box
    parameters: {}
""")
    assert write_randomization(scene, [{'kind': 'actuator', 'entity': 'robot',
                                       'args': {'stiffness': [0.5, 1.0], 'damping': [0.5, 1.5]}}])
    with pytest.raises(ValueError, match='only a robot driven by the policy|unknown entity'):
        write_randomization(scene, [{'kind': 'actuator', 'entity': 'box',
                                     'args': {'stiffness': [0.5, 1.0], 'damping': [0.5, 1.5]}}])
    with pytest.raises(ValueError, match='unknown entity'):
        write_randomization(scene, [{'kind': 'friction', 'entity': 'nope', 'args': {'range': [0, 1]}}])


pytestmark = pytest.mark.group_core  # runs in the [core] dependency group
