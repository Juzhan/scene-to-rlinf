from pathlib import Path
import shutil
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
from shared.assembly.object_schema import generate


def lift_copy(tmp_path):
    target = tmp_path / 'lift'
    shutil.copytree(ROOT / 'projects/assembly_lift', target, ignore=shutil.ignore_patterns('__pycache__'))
    return target


def test_observation_types_declare_function_contracts(tmp_path):
    pytest.importorskip("torch")  # the generated module annotates tensors, so it imports torch to be exec'd
    project = lift_copy(tmp_path)
    text = generate(project / 'scene.yaml', write=False)
    assert "PlannerOutput = Tensor  # ['B', 3], 固定组件" in text
    assert "ExecutorOutput = Tensor  # ['B', 8], 训练组件 forward 返回" in text
    # Regex joint selections have no known count before inspect: left as None.
    assert "    arm: Tensor  # ['B', 7], joint_position, robot: panda_joint1, panda_joint2, panda_joint3, panda_joint4, panda_joint5, panda_joint6, panda_joint7\n" in text
    assert 'class TaskResult(TypedDict, total=False)' in text
    assert [path.name for path in project.glob('*.md')] == ['README.md']
    namespace = {}
    exec(compile(text, 'observation.py', 'exec'), namespace)
    assert set(namespace['ExecutorTargets'].__annotations__) == {'arm', 'gripper'}


def test_auto_executor_dimension_counts_listed_joints(tmp_path):
    project = lift_copy(tmp_path)
    scene = project / 'scene.yaml'
    scene.write_text(scene.read_text().replace('dimension: 8', 'dimension: auto'))
    text = generate(scene, write=False)
    assert "ExecutorOutput = Tensor  # ['B', 9]" in text  # 7 arm + 2 finger joints, listed by name.
    assert "    output: Tensor  # ['B', 9], float, 本步输出（解码前动作）" in text


def test_regex_joint_selection_is_rejected():
    from shared.assembly.control import require_listed_joints
    listed = {'arm': {'type': 'joint_position', 'asset_name': 'robot', 'joint_names': ['panda_joint1']}}
    require_listed_joints(listed)
    with pytest.raises(ValueError, match='逐个列出'):
        require_listed_joints({'arm': {**listed['arm'], 'joint_names': ['panda_joint[1-7]']}})


def test_editor_save_refreshes_observation_types(tmp_path):
    from shared.assembly.editing import SceneDocument
    project = lift_copy(tmp_path)
    document = SceneDocument(project / 'scene.yaml')
    document.data['control']['output']['gripper']['joint_names'] = ['panda_finger_joint1']
    assert document.save()
    text = (project / 'observation.py').read_text()
    assert "    gripper: Tensor  # ['B', 1], joint_position, robot: panda_finger_joint1\n" in text
    assert not (project / 'PROJECT_CONTEXT.md').exists()


def test_new_environment_is_a_trainable_template_copy(tmp_path, monkeypatch):
    from shared.assembly import starter
    monkeypatch.setattr(starter, 'PROJECTS', tmp_path)
    scene = starter.create_draft('fresh_env')
    try:
        text = scene.read_text()
        assert not text.lstrip().startswith('{')  # Block YAML, as written by run.py new.
        data = yaml.safe_load(text)
        # No policy.output: the policy drives every joint of each robot (control.automatic_outputs).
        assert 'output' not in data['policy'] and list(data['policy']['layers']) == ['policy']
        assert {'policy.py', 'task.py', 'train.yaml', 'observation.py'} <= {path.name for path in scene.parent.iterdir()}
        published = starter.publish_draft(scene, 'fresh_env')
        assert published == tmp_path / 'fresh_env/scene.yaml' and published.read_text() == text
        assert not scene.parent.parent.exists()
        with pytest.raises(FileExistsError):
            starter.create_draft('fresh_env')
    finally:
        shutil.rmtree(scene.parent.parent, ignore_errors=True)


def test_publishing_a_draft_keeps_the_exported_meshes(tmp_path, monkeypatch):
    """The draft's .cache goes away with its temporary directory: the copied manifest must name the copies, or every
    entity is drawn as a placeholder box (and a fixed child loses the link frames that place it) until a re-export."""
    import json

    from shared.assembly import starter

    monkeypatch.setattr(starter, 'PROJECTS', tmp_path)
    scene = starter.create_draft('mesh_kept')
    try:
        cache = scene.parent / '.cache'
        cache.mkdir()
        exported = cache / 'abc.light-v7.mesh.json.gz'
        exported.write_text('{}')
        (cache / 'scene_visuals.json').write_text(json.dumps({'entities': {
            'world/robot': {'key': 'abc', 'path': str(exported)}}}))
        published = starter.publish_draft(scene, 'mesh_kept')
        record = json.loads((published.parent / '.cache/scene_visuals.json').read_text())['entities']['world/robot']
        assert record['path'] == str(published.parent / '.cache' / exported.name)
        assert Path(record['path']).is_file()
    finally:
        shutil.rmtree(scene.parent.parent, ignore_errors=True)


def test_edit_opens_browser_by_default(monkeypatch, tmp_path):
    import run
    from shared.assembly import runtimes
    python = tmp_path / 'python'
    python.touch()
    # One interpreter override; the fake path only has to be chosen and launched.
    monkeypatch.setenv(runtimes.OVERRIDE, str(python))
    monkeypatch.setattr(runtimes, 'missing', lambda groups, python=None, root=None: [])
    launched = []
    monkeypatch.setattr(run.subprocess, 'call', lambda command, **kwargs: launched.append(command) or 0)
    for extra in ([], ['--web'], ['--port', '8091']):
        monkeypatch.setattr(sys, 'argv', ['run.py', 'edit', 'piper_pick', *extra])
        with pytest.raises(SystemExit):
            run.main()
        command = launched.pop()
        assert command[:2] == [str(python), str(run.ROOT / 'tools/web_editor.py')]
        assert command[2:4] == ['--scene', str(run.ROOT / 'projects/piper_pick/scene.yaml')]
        assert command[4:] == (['--port', '8091'] if '--port' in extra else [])

pytestmark = pytest.mark.group_core  # runs in the [core] dependency group
