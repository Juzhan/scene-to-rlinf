"""Presets: what they declare, what they write, and that a generated file passes the project's own check."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import shared.presets as presets

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.group_import
# What the editor passes for go2_goal (preset_context): its one driven robot and standing pose, joint_position order.
GO2 = {'robots': [('robot', 'joint_position', [.1, -.1, .1, -.1, .8, .8, 1., 1., -1.5, -1.5, -1.5, -1.5])]}


def test_every_preset_declares_what_the_interface_needs():
    for kind in presets.KINDS:
        entries = presets.catalog(kind)
        assert entries, kind
        for entry in entries:
            assert entry['label'] and entry['description']
            assert all({'name', 'label', 'help'} <= set(slot) for slot in entry['slots'])
            if kind == 'task':  # a condition is about a subject, and says which reading that subject must have
                assert [slot['name'] for slot in entry['slots']][0] == 'subject'
                assert entry['subject'] in ('position', 'orientation', 'joint')
            for parameter in entry['parameters']:
                assert {'name', 'label', 'default'} <= set(parameter)
                assert parameter['default'] is not None  #渲染 without the interface must work


REACH = {'name': 'reach_point', 'slots': {'subject': 'entity:robot', 'target': 'destination'}}


def write(tmp_path, *args, **kwargs):
    task = tmp_path / 'task.py'
    result = presets.apply_task(tmp_path, *args, **kwargs)
    return result, task.read_text() if task.is_file() else ''


def test_a_task_is_one_compose_statement_the_card_reads_back(tmp_path):
    """task.py is plain Python -- Task = compose(...) of shared/tasks.py -- and the card reads it back as written."""
    result, text = write(tmp_path, [{**REACH, 'parameters': {'within': 0.3}}], {'hold': 1.0}, [{'category': 'robot'}])
    assert result['written'] and result['state'] == 'missing'
    assert "Near('robot', 'destination', within=0.3)," in text and 'hold=1,' in text
    assert "failures=[Tipped('robot')]," in text and 'penalty=5,' in text and 'rewards=' not in text  # its own terms
    assert 'from shared.tasks import Near, Tipped, compose' in text
    compile(text, 'task.py', 'exec')
    read = presets.describe(tmp_path / 'task.py')
    assert read['state'] == 'card' and read['parameters'] == {'links': [], 'mode': 'reach', 'hold': 1.0}
    assert read['conditions'] == [{'name': 'reach_point', 'label': '靠近某点', 'parameters': {'within': 0.3},
                                   'slots': {'subject': 'entity:robot', 'target': 'destination'}}]
    # A number changed by hand is what the card shows next; the rest of the file stays as the person left it.
    task = tmp_path / 'task.py'
    task.write_text(text.replace('within=0.3', 'within=0.4') + '\n\nNOTE = 1  # mine\n')
    assert presets.describe(task)['conditions'][0]['parameters'] == {'within': 0.4}
    presets.apply_task(tmp_path, [{**REACH, 'parameters': {'within': 0.5}}], {'hold': 2.0}, [{'category': 'robot'}])
    assert 'within=0.5' in task.read_text() and 'hold=2,' in task.read_text() and 'NOTE = 1  # mine' in task.read_text()


def test_a_task_the_card_cannot_read_is_read_only(tmp_path):
    """Anything but the compose form the card knows -- an evaluate of its own, a term it does not know -- is shown
    read-only and not written over without confirmation (then kept as task.py.bak)."""
    task = tmp_path / 'task.py'
    write(tmp_path, [REACH], contexts=[{'category': 'robot'}])
    task.write_text(task.read_text().replace("Near('robot'", "my_condition() & Near('robot'"))
    found = presets.describe(task)
    assert found['state'] == 'readonly' and 'my_condition()' in found['reason'], found
    refused = presets.apply_task(tmp_path, [REACH])
    assert not refused['written'] and refused['state'] == 'readonly' and 'my_condition' in task.read_text()
    own = ('"""my task"""\nfrom shared.predicates import distance\n\n\n'
           'def evaluate(obs):\n    return {"reward": -distance(obs.robot, obs.goal)}\n')
    task.write_text(own)
    found = presets.describe(task)
    assert found['state'] == 'readonly' and found['summary'] == {'reads': ['goal', 'robot'], 'uses': ['distance']}
    assert presets.apply_task(tmp_path, [REACH], force=True)['written']
    assert (tmp_path / 'task.py.bak').read_text() == own and presets.describe(task)['state'] == 'card'
    assert presets.state(tmp_path / 'other' / 'task.py') == 'missing'


def test_conditions_combine_and_each_reads_only_its_subject(tmp_path):
    """A task is several conditions; each is about one subject (an entity, a frame or a joint by name)."""
    assert presets.subject_of({'subject': 'entity:cube'}) == {'kind': 'entity', 'native': 'cube', 'index': None}
    assert presets.subject_of({'subject': 'joint:robot:FL_hip_joint'})['index'] == 'FL_hip_joint'
    assert presets.subject_of({'subject': 'frame:tcp'}) == {'kind': 'frame', 'native': 'tcp', 'index': None}
    for bad in ({}, {'subject': 'robot'}, {'subject': 'joint:robot'}, {'subject': ''}):
        with pytest.raises(ValueError, match='主体'):
            presets.subject_of(bad)
    conditions = [{'name': 'inside_region', 'slots': {'subject': 'entity:cube', 'region': 'tray'}},
                  {'name': 'orientation', 'slots': {'subject': 'entity:cube'}},
                  {'name': 'reach_point', 'slots': {'subject': 'frame:tcp', 'target': 'goal'}},
                  {'name': 'joint_angle', 'slots': {'subject': 'joint:robot:FL_hip_joint'}}]
    contexts = [{'category': 'object'}, {'category': 'object'}, {'category': 'sensor'}, {'category': 'robot'}]
    _, text = write(tmp_path, conditions, contexts=contexts)
    compile(text, 'task.py', 'exec')
    assert ("Inside('cube', 'tray')\n    & Aligned('cube', 'up', within=0.3)\n    & Near(Frame('tcp'), 'goal', within=0.25)"
            "\n    & JointAt(Joint('robot', 'FL_hip_joint'), angle=0.8, within=0.1),") in text, text
    # A subject fails as what it is: the object dropping (once, though two conditions are about it), the robot tipping.
    assert "failures=[Dropped('cube'), Tipped('robot')]," in text
    read = presets.describe(tmp_path / 'task.py')
    assert [item['slots']['subject'] for item in read['conditions']] == [
        'entity:cube', 'entity:cube', 'frame:tcp', 'joint:robot:FL_hip_joint']
    with pytest.raises(ValueError, match='至少'):
        write(tmp_path, [])
    # 全程: the conditions must hold all along -- no longer holding fails (a penalty even without a failing subject).
    _, kept = write(tmp_path, [{'name': 'inside_region', 'slots': {'subject': 'entity:ball', 'region': 'zone'}}],
                    {'mode': 'keep'})
    assert "mode='keep'," in kept and 'penalty=5,' in kept
    assert presets.describe(tmp_path / 'task.py')['parameters']['mode'] == 'keep'


def test_the_reward_is_catalog_terms_the_conditions_bring_by_default(tmp_path):
    """The conditions bring ordinary catalog terms (each removable like any other); once the card has its own list it
    is written as ``rewards=[weight * Term(...)]`` and read back; failing costs a penalty once."""
    conditions = [{'name': 'inside_region', 'slots': {'subject': 'entity:ball', 'region': 'zone'}},
                  {'name': 'joint_angle', 'slots': {'subject': 'joint:arm:joint3'}, 'parameters': {'angle': 0.5}}]
    contexts = [{'category': 'object'}, {'category': 'robot'}]
    card = presets.task_reward(conditions, {'mode': 'keep'}, contexts)
    assert [(term['kind'], term['label']) for term in card['terms']] == [
        ('outside', '区域外距离 ball · zone'), ('centre', '离区域中心 ball · zone'),
        ('joint_error', '关节角度误差 arm · joint3 0.5')]
    assert card['failure']['reasons'] == ['ball 掉落', 'arm 倾倒', '条件不成立'] and card['failure']['value'] == 5
    terms = [{'kind': 'distance', 'args': {'from': 'entity:ball', 'to': 'zone'}, 'weight': 8},
             {'kind': 'action', 'args': {}, 'weight': 0.02}, {'kind': 'speed', 'args': {'of': 'entity:ball'}}]
    _, text = write(tmp_path, conditions, {'mode': 'keep'}, contexts,
                    reward={'terms': terms, 'failure': 2, 'role': 'arm_policy'})
    assert "rewards=[8 * Distance('ball', 'zone'), 0.02 * ActionChange('arm_policy'), 0.05 * Speed('ball')]," in text
    assert 'penalty=2,' in text
    read = presets.describe(tmp_path / 'task.py')['reward']
    assert [term['kind'] for term in read['terms']] == ['distance', 'action', 'speed'] and read['failure'] == 2
    with pytest.raises(ValueError, match='奖励项'):
        write(tmp_path, conditions, reward={'terms': [{'kind': 'nope'}]})
    with pytest.raises(ValueError, match='要先选'):
        write(tmp_path, conditions, reward={'terms': [{'kind': 'distance', 'args': {'from': 'entity:ball'}}]})


def test_a_declared_default_fills_a_slot_and_a_bad_parameter_fails_before_writing(tmp_path):
    _, text = write(tmp_path, [{'name': 'reach_point', 'slots': {'subject': 'entity:robot'}}])  # 目标点 defaults
    assert "Near('robot', 'destination'" in text
    with pytest.raises(ValueError, match='抵达距离'):
        write(tmp_path, [{**REACH, 'parameters': {'within': 99}}])
    with pytest.raises(ValueError, match='没有'):
        write(tmp_path, [{'name': 'nope', 'slots': {'subject': 'entity:robot'}}])


def test_an_old_generated_task_is_read_from_its_marker_and_rewritten_as_compose(tmp_path):
    old = ['# 生成自任务条件', '# 整体：方式=保持；保持时间=9，奖励速率=10',
           '# 条件 在区域内（inside_region）：主体=entity:ball 区域=zone', '# 内容哈希：00000000']
    assert presets.describe_task(old)['parameters'] == {'mode': 'keep', 'hold': 9.0, 'speed': 10.0}
    body = '"""old"""\n'
    task = tmp_path / 'task.py'
    task.write_text('\n'.join(old[:-1] + [presets.HASH + presets.body_hash(body)]) + '\n' + body)
    found = presets.describe(task)
    assert found['state'] == 'legacy'
    assert presets.apply_task(tmp_path, found['conditions'], found['parameters'])['written']
    assert presets.describe(task)['state'] == 'card' and not (tmp_path / 'task.py.bak').exists()
    task.write_text('\n'.join(old) + '\n' + body)  # its hash no longer matches: edited by hand
    assert presets.describe(task)['state'] == 'readonly'


def test_generated_files_pass_the_project_check(tmp_path):
    """The real acceptance: a generated task.py and policy.py are files the project itself accepts."""
    import uuid
    project = ROOT / 'projects' / f'zz_preset_{uuid.uuid4().hex[:8]}'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    try:
        presets.apply_task(project, [{**REACH, 'parameters': {'within': 0.3}},
                                     {'name': 'orientation', 'slots': {'subject': 'entity:robot'}}],
                           contexts=[{'category': 'robot'}] * 2, force=True)
        presets.apply(project, 'policy', 'mlp', {}, {'scale': 0.25}, force=True, context=GO2)
        result = subprocess.run([sys.executable, str(ROOT / 'run.py'), 'check', project.name],
                                cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
        assert 'PASS' in result.stdout
    finally:
        shutil.rmtree(project, ignore_errors=True)


def test_flatten_obs_reads_every_field_and_turns_quaternions_continuous():
    """The MLP preset reads inputs by type, not by name: nested views flatten in declaration order."""
    import torch
    from shared.policy import flatten_obs

    class View:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    robot = View(position=torch.zeros(2, 3), orientation=torch.tensor([[1., 0, 0, 0], [-1., 0, 0, 0]]),
                  joint_position=torch.ones(2, 12))
    obs = View(robot=robot, step_dt=torch.full((2, 1), 0.02))
    flat = flatten_obs(obs)
    assert flat.shape == (2, 3 + 6 + 12 + 1)
    # q and -q are the same orientation, so both rows give the same six numbers (no sign flip for a network).
    assert torch.allclose(flat[0, 3:9], flat[1, 3:9])
    with pytest.raises(ValueError, match='没有可展平'):
        flatten_obs(View())


def test_a_generated_file_describes_its_preset_and_parameters():
    """The policy card reads what wrote policy.py and with which parameters (presets.describe)."""
    import tempfile
    project = Path(tempfile.mkdtemp())
    try:
        assert presets.describe(project / 'policy.py') is None  # missing: nothing to describe
        presets.apply(project, 'policy', 'mlp', {}, {'scale': 0.5}, force=True, context=GO2)
        described = presets.describe(project / 'policy.py')
        assert described['kind'] == 'policy' and described['name'] == 'mlp' and described['label'] == '标准网络'
        assert described['slots'] == {} and described['parameters'] == {'scale': 0.5}
        assert described['state'] == 'generated'
        (project / 'policy.py').write_text((project / 'policy.py').read_text().replace('SCALE = 0.5 ', 'SCALE = 0.7 '))
        assert presets.describe(project / 'policy.py')['state'] == 'edited'
        (project / 'policy.py').write_text('"""mine"""\n')
        assert presets.describe(project / 'policy.py') is None
    finally:
        shutil.rmtree(project, ignore_errors=True)


def test_the_mlp_preset_decodes_around_each_robots_nominal_pose():
    """The controllers take absolute targets: an action of 0 holds the nominal pose, and two robots split the action."""
    import importlib.util
    import sys
    import tempfile
    import types
    import torch
    context = {'robots': [('legs', 'joint_position', [.1, -1.5]), ('arm', 'joint_velocity', [0., 0., 0.])]}
    text = presets.render('policy', 'mlp', {}, {'scale': 0.5}, context)
    folder = Path(tempfile.mkdtemp())
    package = types.ModuleType('mlp_case')
    package.__path__ = [str(folder)]
    sys.modules['mlp_case'] = package
    (folder / 'observation.py').write_text('Action = Targets = PolicyObs = object\n')
    (folder / 'policy.py').write_text(text)
    spec = importlib.util.spec_from_file_location('mlp_case.policy', folder / 'policy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    targets = module.decode_action(torch.zeros(4, 5), None)
    assert torch.allclose(targets['legs'], torch.tensor([.1, -1.5]).expand(4, 2))  # not 0 rad: the robot stays standing
    assert targets['arm'].shape == (4, 3) and not targets['arm'].any()
    moved = module.decode_action(torch.ones(1, 5), None)
    assert torch.allclose(moved['legs'], torch.tensor([[.6, -1.]])) and torch.allclose(moved['arm'], torch.full((1, 3), .5))
    with pytest.raises(ValueError, match='没有受策略控制的机器人'):
        presets.render('policy', 'mlp', {}, {'scale': 0.5}, {'robots': []})
    shutil.rmtree(folder, ignore_errors=True)
    sys.modules.pop('mlp_case', None)


def test_flatten_obs_reads_a_typed_view_that_reads_lazily():
    """At run time obs is an ObjectView: its fields are its annotations (nothing is in __dict__ until read)."""
    import torch
    from torch import Tensor
    from shared.assembly.objects import ObjectView
    from shared.policy import flatten_obs

    class Robot(ObjectView):
        joint_position: Tensor
        orientation: Tensor

    class Obs(ObjectView):
        robot: Robot
        step: Tensor

    values = {'robot.joint_position': torch.ones(2, 4), 'robot.orientation': torch.tensor([[1., 0, 0, 0]] * 2),
              'step': torch.zeros(2, 1, dtype=torch.bool)}
    flat = flatten_obs(Obs(values))
    # 4 joints stay 4 numbers (not mistaken for a quaternion), the orientation becomes 6, the flag 1.
    assert flat.shape == (2, 4 + 6 + 1) and flat.dtype == torch.float32
    assert torch.equal(flat[:, :4], torch.ones(2, 4))


def test_the_standard_network_encodes_camera_images_and_numbers():
    """ObsNet is built from the observation type (not the first batch), so a checkpoint loads into it; each camera
    image goes through its own convolution, numbers are joined, and the value network reads the same inputs."""
    import torch
    from torch import Tensor
    from shared.assembly.objects import ObjectView
    from shared.policy import ObsNet, field_paths

    class Camera(ObjectView):
        rgb: Tensor

    class Robot(ObjectView):
        joint_position: Tensor
        orientation: Tensor

    class Obs(ObjectView):
        camera: Camera
        robot: Robot

    assert field_paths(Obs) == ['camera.rgb', 'robot.joint_position', 'robot.orientation']
    values = {'camera.rgb': torch.randint(0, 255, (2, 48, 64, 3), dtype=torch.uint8),
              'robot.joint_position': torch.zeros(2, 12), 'robot.orientation': torch.tensor([[1., 0, 0, 0]] * 2)}
    net = ObsNet(Obs, [32], 12)
    assert list(net.images) == ['camera__rgb']
    out = net(Obs(values))
    assert out.shape == (2, 12)
    fresh = ObsNet(Obs, [32], 12)
    fresh.load_state_dict(net.state_dict())  # before it has seen a batch
    assert torch.allclose(fresh(Obs(values)), out)
    frames = dict(values, **{'camera.rgb': torch.randint(0, 255, (2, 3, 48, 64, 3), dtype=torch.uint8)})
    assert ObsNet(Obs, [32], 12)(Obs(frames)).shape == (2, 12)  # history: frames stacked as channels
    text = presets.render('policy', 'mlp', {}, {'scale': 0.25}, dict(GO2, obs_type='PolicyObs'))
    assert 'ObsNet(PolicyObs, config.hidden_dims, actions)' in text
    assert 'self.value_head = ObsNet(PolicyObs' in text and 'def value(self' in text  # PPO's critic sees images too


def test_links_join_conditions_with_and_or_and_then(tmp_path):
    """Between two conditions: 且 (``&``), 或 (``|``, ``&`` binding first), 然后 (``Then``: stages in order)."""
    import torch
    from shared.assembly.task_memory import TaskMemory
    conditions = [{'name': 'reach_point', 'slots': {'subject': 'frame:tcp', 'target': 'above'}},
                  {'name': 'reach_point', 'slots': {'subject': 'entity:cube', 'target': 'bin'}},
                  {'name': 'inside_region', 'slots': {'subject': 'entity:cube', 'region': 'tray'}}]
    for links, goal in ((['or', 'and'], "Near(Frame('tcp'), 'above', within=0.25)\n    | Near('cube', 'bin', within=0.25)\n    & Inside('cube', 'tray'),"),
                        (['then', 'and'], "Then(\n        Near(Frame('tcp'), 'above', within=0.25),\n        Near('cube', 'bin', within=0.25) & Inside('cube', 'tray'),\n    ),")):
        _, text = write(tmp_path, conditions, {'links': links})
        assert goal in text, text
        assert presets.describe(tmp_path / 'task.py')['parameters']['links'] == links
    with pytest.raises(ValueError, match='全程'):
        write(tmp_path, conditions, {'mode': 'keep', 'links': ['then', 'and']})
    # A grouping the links cannot say is shown read-only.
    task = tmp_path / 'task.py'
    task.write_text(task.read_text().replace("Near('cube', 'bin', within=0.25) & Inside('cube', 'tray')",
                                             "Near('cube', 'bin') & (Inside('cube', 'tray') | Near('cube', 'tray'))"))
    assert presets.describe(task)['state'] == 'readonly'
    # The stage only moves forward, one at a time, once the current stage holds; a reset starts again.
    memory, dt = TaskMemory(), torch.full((2,), 0.02)
    holds = torch.tensor([[True, False, False], [False, True, True]])
    assert memory.stage('s', holds, dt).tolist() == [1, 0]
    assert memory.stage('s', torch.tensor([[False, True, False], [True, False, False]]), dt).tolist() == [2, 1]
    assert memory.stage('s', torch.tensor([[False, False, True], [False, False, False]]), dt).tolist() == [2, 1]
    memory.reset(torch.tensor([0]))
    assert memory.stage('s', torch.zeros(2, 3, dtype=torch.bool), dt).tolist() == [0, 1]


def test_the_blocks_evaluate_a_task():
    """shared/tasks.py runs what task.py says: success after holding, the reward less its terms, failures once."""
    import torch
    from types import SimpleNamespace as N
    from shared.tasks import ActionChange, Distance, Dropped, Frame, Inside, Joint, JointAt, Near, Then, Tipped, compose

    class Arm(N):
        def joint_names(self):
            return ('joint1', 'joint2', 'joint3')
    upright = torch.tensor([[1., 0, 0, 0]] * 2)
    obs = N(ball=N(position=torch.tensor([[0., 0, .5], [0, 0, -1]]), orientation=upright),
            zone=N(position=torch.zeros(2, 3), orientation=upright, size=torch.ones(2, 3)),
            above=N(position=torch.tensor([[0., 0, .5]] * 2)), tcp=N(frame_positions=torch.tensor([[[0., 0, .4]]] * 2)),
            arm=Arm(orientation=upright, joint_position=torch.tensor([[0., 0, .5]] * 2)),
            policy=N(output=torch.ones(2, 2), previous_output=torch.zeros(2, 2)),
            simulation=N(step_dt=torch.full((2, 1), .5)))
    task = compose(Then(Inside('ball', 'zone') & Near(Frame('tcp'), 'above'), JointAt(Joint('arm', 'joint3'), angle=.5)),
                   hold=1, rewards=[2 * Distance('ball', 'above'), 0.5 * ActionChange()],
                   failures=[Dropped('ball'), Tipped('arm')], penalty=1)()
    first = task.evaluate(obs)
    # Env 0: stage 0 holds, so it moves on and pays the stage bonus; env 1 dropped its ball (below the floor).
    assert first['metrics']['stage'].tolist() == [1., 0.] and first['failure'].tolist() == [False, True]
    assert torch.allclose(first['reward'], torch.tensor([10 + 10 - 1., 10 - 2 * 1.5 - 1 - 1 / .5]))
    assert task.evaluate(obs)['success'].tolist() == [True, False]  # held for 1 s (two steps of 0.5 s)
    touch = compose(Inside('ball', 'zone'), hold=0)().evaluate(obs)  # touching is enough, but it must touch
    assert touch['success'].tolist() == [True, False]
    keep = compose(Inside('ball', 'zone'), mode='keep')().evaluate(obs)
    assert keep['failure'].tolist() == [False, True]
