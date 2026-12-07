"""Browser editor: shared frame math, Blender-free previews and headless round trips."""
import gzip
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from shared.assembly import frames
from shared.assembly.mesh_preview import TRIANGLE_BUDGET, simplify_manifest

ROOT = Path(__file__).resolve().parents[1]
# The editor shares the simulator environment; headless round trips run under this interpreter.
EDITOR_PYTHON = Path(sys.executable)


def test_pose_and_euler_round_trip():
    pose = {'position': [0.3, -0.2, 0.5], 'orientation': list(frames.matrix_quat(frames.euler_matrix((10, -20, 30))))}
    assert frames.same_pose(frames.matrix_pose(frames.pose_matrix(pose)), pose)
    assert np.allclose(frames.matrix_euler(frames.euler_matrix((10, -20, 30))), (10, -20, 30))


def test_fixed_connection_offsets_are_inverse():
    parent_pose = {'position': [0.1, 0.0, 0.06], 'orientation': [1.0, 0.0, 0.0, 0.0]}
    child_pose = {'position': [0.0, 0.0, 0.02], 'orientation': list(frames.matrix_quat(frames.euler_matrix((0, 0, 90))))}
    body_local = frames.transform((0.0, 0.0, 0.1))
    local = frames.fixed_child_local(parent_pose, child_pose, body_local)
    assert frames.same_pose(frames.fixed_parent_pose(local, body_local, child_pose), parent_pose)


def test_forward_kinematics_reproduces_exported_frames():
    exported = {'base': frames.IDENTITY_POSE,
                'link': {'position': [0.0, 0.0, 0.2], 'orientation': [1.0, 0.0, 0.0, 0.0]}}
    joint = {'name': 'j', 'parent': 'base', 'child': 'link', 'type': 'revolute', 'axis': 'Z', 'position': 0.0,
             'origin': {'position': [0.0, 0.0, 0.2], 'orientation': [1.0, 0.0, 0.0, 0.0]}}
    unchanged = frames.forward_kinematics(exported, [joint])
    assert np.allclose(unchanged['link'], frames.pose_matrix(exported['link']))
    turned = frames.forward_kinematics(exported, [joint], {'j': np.pi / 2})
    assert np.allclose(turned['link'][:3, 3], (0.0, 0.0, 0.2))
    assert np.allclose(turned['link'][:3, 0], (0.0, 1.0, 0.0))


def test_numpy_preview_keeps_source_parts_and_frames(tmp_path):
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200)), -1).reshape(-1, 2)
    vertices = np.c_[grid, np.zeros(len(grid))].tolist()
    index = np.arange(200 * 200).reshape(200, 200)
    faces = np.c_[index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()].tolist()
    exported = {'base': {'position': [0.1, 0.2, 0.3], 'orientation': [1.0, 0.0, 0.0, 0.0]}}
    source = tmp_path / 'asset.mesh.json.gz'
    with gzip.open(source, 'wt') as stream:
        json.dump({'parts': [{'name': 'big', 'vertices': vertices, 'faces': faces},
                             {'name': 'tiny', 'vertices': [[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'faces': [[0, 1, 2]]}],
                   'frames': exported}, stream)
    original = source.read_bytes()
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'entities': {'world/thing': {'key': 'k', 'path': str(source)}}}))
    simplify_manifest(manifest)
    record = json.loads(manifest.read_text())['entities']['world/thing']
    assert source.read_bytes() == original and record['key'] == 'k' and not record['exact']
    assert record['source_path'] == str(source) and record['triangle_count'] <= TRIANGLE_BUDGET
    with gzip.open(record['path'], 'rt') as stream:
        light = json.load(stream)
    assert [part['name'] for part in light['parts']] == ['big', 'tiny'] and light['frames'] == exported


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_newton_style_floor_tiles_the_square_and_sky_fades_down():
    from tools.web_editor import checker_floor, sky_gradient
    (light, light_faces), (dark, dark_faces) = checker_floor(size=4.0, cell=1.0)
    assert len(light_faces) == len(dark_faces) == 16  # 8 cells of each colour, two triangles each
    both = np.vstack([light, dark])
    assert both[:, :2].min() == -2.0 and both[:, :2].max() == 2.0 and not both[:, 2].any()
    sky = sky_gradient((68, 161, 255), (40, 44, 55), height=8)
    assert sky.shape == (8, 4, 3) and tuple(sky[0, 0]) == (68, 161, 255) and tuple(sky[-1, 0]) == (40, 44, 55)


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_headless_editor_round_trip(tmp_path):
    project = tmp_path / 'lift'
    shutil.copytree(ROOT / 'projects/assembly_lift', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    # An older project written for Isaac Lab 2 (urdf_robot, native presets): it must run on that backend.
    recipe = project / 'train.yaml'
    source = recipe.read_text()
    if 'backend:' not in source:
        recipe.write_text(source.replace('    init_params:\n', '    init_params:\n      backend: isaac\n', 1))
    scene = project / 'scene.yaml'
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from tools.web_editor import Editor
from shared.assembly.editing import SceneDocument
scene = {str(scene)!r}
before = open(scene).read()
editor = Editor(scene, port=0, native_preview=False)
editor.save()
assert open(scene).read() == before, 'no-op save rewrote scene.yaml'
editor.select(('entity', 'world/table'))
editor.gizmo.position = (0.6, 0.1, 0.0)
editor._gizmo_moved(None)
editor.save()
pending = {{k: v for k, v in editor.collect().items() if k != 'revision' and v}}
assert not pending, pending
pose = SceneDocument(scene).entities['world/table']['pose']
assert [round(float(v), 6) for v in pose['position']] == [0.6, 0.1, 0.0], pose
saved = open(scene).read()
editor.undo_edit()  # Undo edits the working copy; scene.yaml keeps what was saved.
pose = SceneDocument(editor.scene).entities['world/table']['pose']
assert [round(float(v), 6) for v in pose['position']] != [0.6, 0.1, 0.0], 'undo kept the saved move'
assert editor.scene.read_text() == before, 'undo did not restore the working copy'
assert open(scene).read() == saved and editor.unsaved()
editor.redo_edit()
assert [round(float(v), 6) for v in SceneDocument(editor.scene).entities['world/table']['pose']['position']] == [0.6, 0.1, 0.0]
assert not editor.unsaved()
import tools.web_editor as W
state = editor.ui_state()
assert state['viewers'] == 0 and state['exporting'] in (True, False)  # the page tells a busy export and a missing socket apart
assert W.observation_group('robot.target.linear_velocity', {{'group_label': 'robot'}}) == ('robot', 'target.linear_velocity')
assert W.observation_group('planner.output', {{}}, {{'planner': {{}}}}) == ('planner · 组件接口', 'output')
W.LIBRARY, W.THUMBNAILS = W.Path({str(tmp_path)!r}) / 'library.json', W.Path({str(tmp_path)!r}) / 'thumbs'
editor.start_thumbnails = lambda keys=None: None
assert editor.shelf_items and editor.asset_choice is None  # nothing chosen until a card is picked
editor.import_path.value = 'projects/piper_phone_sim/assets/piper_x.urdf'
editor._import_asset()  # into this project's shelf, never the shared workspace library
library = W.load_library(editor._project_library())
assert library[0]['factory'] == 'urdf_robot' and library[0]['parameters']['urdf_path'].endswith('piper_x.urdf'), library
assert W.load_library(W.LIBRARY) == [], 'a user asset must not reach the workspace library'
assert editor.asset_choice == 'project:piper_x', editor.asset_choice  # this project's shelf
editor._add_asset()
assert any(item.get('factory') == 'urdf_robot' for item in SceneDocument(editor.scene).snapshot()['entities'])
assert open(scene).read() == saved and editor.unsaved(), 'adding an entity wrote scene.yaml before save'
assert {{'abstract:point', 'abstract:box'}} <= {{item['id'] for item in editor.shelf_items}}
editor._choose_asset('abstract:box')
assert editor.asset_size.visible and not editor.asset_parameters.visible
editor.asset_position.value, editor.asset_size.value = (0.5, 0.0, 0.1), (0.2, 0.3, 0.4)
name = editor.entity_name
editor._add_asset()
added = SceneDocument(editor.scene).entities['world/' + name]
assert added['kind'] == 'abstract' and added['shape'] == 'box' and added['size'] == [0.2, 0.3, 0.4], added
editor._remove('world/' + name, editor.deletion_plan('world/' + name))
editor._refresh_native()
assert open(scene).read() == saved, 'delete or mesh refresh wrote scene.yaml before save'
editor.save()
assert open(scene).read() == editor.scene.read_text() != saved and not editor.unsaved()
assert any(item.get('factory') == 'urdf_robot' for item in SceneDocument(scene).snapshot()['entities'])
editor._choose_asset('abstract:point')
assert not editor.asset_size.visible
import json
W.TERRAINS = W.Path({str(tmp_path)!r}) / 'terrains'
(W.TERRAINS / 'stairs').mkdir(parents=True)
(W.TERRAINS / 'stairs' / 'ASSET.json').write_text(json.dumps({{
    'formats': {{'usd': 'assets/terrains/stairs/usd/stairs.usda'}},
    'terrain': {{'label': '台阶', 'size': 8.0, 'spawn_origin': [0.0, 0.0, 1.5]}}}}))
editor._refresh_assets()
tile = editor.gallery_entries['library:terrain_stairs']
assert tile['category'] == 'terrain' and tile['factory'] == 'usd_object' and tile['label'] == '台阶', tile
assert tile['parameters'] == {{'usd_path': 'assets/terrains/stairs/usd/stairs.usda'}}, tile
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_leaving_an_unsaved_environment_removes_its_temporary_directory(tmp_path):
    """create_draft builds a throwaway project in /tmp; leaving it unsaved must not leave the directory behind."""
    from types import SimpleNamespace

    import tools.web_editor as W

    draft = tmp_path / 'rlinf-environment-abc123' / 'my_scene'
    draft.mkdir(parents=True)
    scene = draft / '.scene.yaml.99.editing'
    scene.write_text('')
    W.Editor.discard_copy(SimpleNamespace(scene=scene), drop_draft=True)
    assert not (tmp_path / 'rlinf-environment-abc123').exists()
    project = tmp_path / 'projects' / 'my_scene'
    project.mkdir(parents=True)
    copy = project / '.scene.yaml.99.editing'
    copy.write_text('')
    W.Editor.discard_copy(SimpleNamespace(scene=copy), drop_draft=True)
    assert project.is_dir() and not copy.exists()  # a saved project keeps its own directory


def test_a_project_card_says_what_the_project_has(tmp_path, monkeypatch):
    """The home page's card: robots (an imported one by its name), trained weights, layers, and the newest recorded frame."""
    import tools.web_editor as W

    monkeypatch.setattr(W, 'ROOT', tmp_path)
    project = tmp_path / 'projects' / 'demo'
    (project / 'weights').mkdir(parents=True)
    (project / 'weights' / 'actor.pt').write_bytes(b'w')
    (project / 'scene.yaml').write_text("""entities:
- {name: ground, factory: ground_plane}
- {name: dog, factory: go2, kind: robot}
- {name: arm, factory: usd_object, kind: robot}
policy: {layers: {planner: {}, executor: {}}}
""")
    (project / 'train.yaml').write_text('runner: {logger: {experiment_name: demo_exp}}\n')
    card = W.project_card(project)
    assert (card['robots'], card['weights'], card['layers'], card['thumbnail']) == (['go2', 'arm'], True, 2, False)
    frame = tmp_path / 'outputs' / 'demo_exp' / 'runs' / 'r1' / 'previews' / 'p1' / 'first_frame.png'
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b'png')
    assert W.project_thumbnail(project) == frame and W.project_card(project)['thumbnail']


def test_the_guide_reads_each_step_from_the_project(tmp_path):
    """The guide keeps nothing of its own: robot, task, policy and training are read from the project as it stands."""
    project = tmp_path / 'reach'
    shutil.copytree(ROOT / 'projects/go2_reach', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from tools.web_editor import Editor
editor = Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
steps = {{step['key']: step for step in editor.ui_get('guide', {{}})['steps']}}
assert [steps[key]['done'] for key in ('scene', 'robot', 'task', 'policy', 'train')] == [True, True, True, True, False], steps
assert steps['task']['detail'] == '2 个条件' and steps['policy']['detail'] == '1 层', steps
(editor.task_file()).write_text(open({str(ROOT / 'tools' / 'create.py')!r}).read().split("BLANK_TASK = \'\'\'")[1].split("\'\'\'")[0])
steps = {{step['key']: step for step in editor.ui_get('guide', {{}})['steps']}}
assert not steps['task']['done'], steps  # the blank task returns nothing: not a task yet
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_a_reward_term_says_what_it_measures_now_and_draws_it(tmp_path):
    """The reward card reads 4 on 距离 as points a second per metre: it shows the metres now and draws them in the view."""
    project = tmp_path / 'reach'
    shutil.copytree(ROOT / 'projects/go2_reach', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
from tools.web_editor import Editor
editor = Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
reward = editor.task_state()['reward']
distance = next(i for i, term in enumerate(reward['terms']) if term['kind'] == 'distance')
now = reward['preview'][distance]
head, goal = editor._task_point('frame:head'), editor._task_point('destination')
assert now['live'] and abs(now['value'] - np.linalg.norm(goal - head)) < 1e-3, now
assert abs(now['rate'] - reward['terms'][distance]['weight'] * now['value']) < 1e-3 and reward['alive'] > 0, now
editor._ui_reward_show({{'index': distance}})
assert len(editor.reward_marker) >= 3, editor.reward_marker
editor._ui_reward_show({{'index': None}})
assert editor.reward_marker == []
editor.edit_task({{'op': 'reward', 'index': distance, 'shape': 'closeness', 'weight': 6}})
reward = editor.task_state()['reward']
close, now = reward['terms'][distance], reward['preview'][distance]
assert close['half'] == 0.5 and abs(now['rate'] - 6 * 2 ** (-now['value'] / 0.5)) < 1e-3, (close, now)
editor.save()  # the task card writes the code draft; saving writes the project
assert 'Closeness(Distance(' in open({str(project / 'task.py')!r}).read()
editor.edit_task({{'op': 'reward', 'index': distance, 'shape': 'amount'}})  # back to 按量: a cost per metre again
assert editor.task_state()['reward']['terms'][distance]['weight'] == -4
editor.edit_task({{'op': 'reward', 'index': distance, 'shape': 'closeness'}})  # 贴近 from a cost: points for being close
assert editor.task_state()['reward']['terms'][distance]['weight'] == 10
editor.edit_task({{'op': 'reward', 'remove': 'alive'}})
editor.save()
assert editor.task_state()['reward']['alive'] == 0 and 'alive=0' in open({str(project / 'task.py')!r}).read()
editor.edit_task({{'op': 'reward', 'add': 'alive'}})
editor.edit_task({{'op': 'reward', 'failure': 7}})
state = editor.task_state()['reward']
assert state['alive'] == 10 and state['failure']['value'] == 7, state
editor.undo_edit()  # the task card writes task.py at once; undo takes it back like a scene edit
assert editor.task_state()['reward']['failure']['value'] != 7
editor.redo_edit()
assert editor.task_state()['reward']['failure']['value'] == 7
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_a_condition_shows_who_takes_part_and_whether_it_holds(tmp_path):
    """Hovering a condition: its subject and target labelled in the view, the sphere it must reach, held or not."""
    project = tmp_path / 'dog'
    shutil.copytree(ROOT / 'projects/my_scene_4', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
from tools.web_editor import Editor
editor = Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
rows = editor.task_state()['conditions']
near = next(row for row in rows if row['name'] == 'reach_point')
facing = next(row for row in rows if row['name'] == 'facing')
shown = editor.condition_geometry(near)
dog, target = editor._task_point('entity:anymal_c'), editor._task_point('target')
assert [part[1:] for part in shown['parts']] == [['主体', 'anymal_c'], ['目标', 'target']], shown['parts']
assert abs(shown['value'] - np.linalg.norm(target - dog)) < 1e-6 and shown['limit'] == 0.4 and not shown['holds'], shown
assert shown['arcs'] and all(abs(np.linalg.norm(np.asarray(a) - target) - 0.4) < 1e-6 for a, _ in shown['arcs'])
turned = editor.condition_geometry(facing)
assert [part[1] for part in turned['parts']] == ['主体', '方向'] and turned['unit'] == 'rad' and len(turned['arrows']) == 2
editor._ui_condition_show({{'index': near['index']}})
assert len(editor.condition_marker) >= 5, editor.condition_marker
editor._ui_condition_show({{'index': None}})
assert editor.condition_marker == []
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_gait_terms_are_offered_with_the_feet_and_start_where_the_robot_stands(tmp_path):
    """迈步 fills its feet from the contact sensor (not a task subject); 机身高度差 starts at the body's height now."""
    project = tmp_path / 'dog'
    shutil.copytree(ROOT / 'projects/my_scene_4', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from tools.web_editor import Editor
editor = Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
assert editor.reward_choices()['contact'] == [['entity:feet', 'feet']]
editor.edit_task({{'op': 'reward', 'add': 'height'}})
height = editor.task_state()['reward']['terms'][-1]
assert abs(height['args']['height'] - editor._task_point('entity:anymal_c')[2]) < 1e-3, height
assert (height['weight'], height['half']) == (2, 0.05), height  # a new term starts as points for being close
code = open({str(project / 'task.py')!r}).read()
assert "AirTime('feet', 'anymal_c', 0.5)" in code and 'BodyHeight(' in code, code
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_a_blank_project_with_a_robot_can_add_its_model(tmp_path):
    """A blank project has no policy; once a robot is in, 添加模型 is offered (robot_modes is empty without a policy,
    so the card asks drivable_robots) and writes the standard network reading the robot."""
    import yaml
    from tools.create import create_project
    target, _ = create_project('blank_robot', 'blank', destination=tmp_path)
    scene = yaml.safe_load((target / 'scene.yaml').read_text())
    scene['entities'].append({'name': 'franka_panda', 'factory': 'franka_panda', 'kind': 'robot',
                              'pose': {'position': [0., 0., 0.], 'orientation': [1., 0., 0., 0.]}})
    (target / 'scene.yaml').write_text(yaml.safe_dump(scene, sort_keys=False))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from tools.web_editor import Editor
editor = Editor({str(target / 'scene.yaml')!r}, port=0, native_preview=False)
card = editor.ui_get('inspector', {{}})['scene']
assert card['components'] == [] and card['drivable'] == ['franka_panda'], card
editor._ui_add_model({{}})
card = editor.ui_get('inspector', {{}})['scene']
assert [component['role'] for component in card['components']] == ['policy'], card['components']
inputs = [item['key'] for item in card['components'][0]['inputs']]
assert inputs == ['franka_panda', 'policy'], inputs  # the robot's own readings and its last action
editor.save()  # the model is written to the code draft; saving writes the project
assert 'ObsNet' in open({str(target / 'policy.py')!r}).read()
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_unsaved_edits_can_be_dropped_instead_of_saved(tmp_path):
    """放弃修改 / 不保存: the edits go and the project is as last saved."""
    project = tmp_path / 'reach'
    shutil.copytree(ROOT / 'projects/go2_reach', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from tools.web_editor import Editor
editor = Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
before = sorted(editor.items)
editor.delete_entities([next(path for path, item in editor.items.items() if item.get('category') == 'abstract')])
assert editor.unsaved() and len(editor.items) == len(before) - 1
editor._ui_discard({{}})
assert not editor.unsaved() and sorted(editor.items) == before
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_an_empty_scene_says_what_to_add():
    """A blank project is a room with nothing in it: the load message must not leave the empty view unexplained."""
    from types import SimpleNamespace

    import tools.web_editor as W

    hint = W.Editor._empty_scene_hint
    empty = SimpleNamespace(items={'world/ground': {'factory': 'ground_plane', 'category': 'terrain'},
                                   'world/sky_light': {'factory': 'clear_sky', 'category': 'light'}})
    assert '添加' in hint(empty)
    robot = SimpleNamespace(items={'world/arm': {'factory': 'usd_object', 'category': 'robot'}})
    assert hint(robot) == ''


def test_abandoned_upload_batches_are_discarded_at_startup():
    """The page stages uploads in .cache/imports; a batch nobody finished importing must not stay forever."""
    import time

    import tools.web_editor as W

    staging = W.ROOT / '.cache' / 'imports'
    abandoned, inflight = staging / 'testabandoned1', staging / 'testinflight01'
    try:
        for batch in (abandoned, inflight):
            (batch / 'source').mkdir(parents=True, exist_ok=True)
            (batch / 'source' / 'file.urdf').write_text('')
        old = time.time() - 48 * 3600
        os.utime(abandoned, (old, old))
        W.Editor._discard_stale_uploads(None)
        assert not abandoned.exists() and inflight.exists(), 'cleanup must keep the batch an import is using'
    finally:
        for batch in (abandoned, inflight):
            shutil.rmtree(batch, ignore_errors=True)


def test_urdf_quick_import_names_the_conversion_on_backends_without_it(tmp_path):
    """Only the isaac backend builds a scene from a URDF; isaaclab3/mjlab need the converted USD."""
    from tools.web_editor import Editor

    scene = tmp_path / 'scene.yaml'
    scene.write_text('schema_version: 1\nname: world\nentities: []\n')
    (tmp_path / 'train.yaml').write_text(
        'defaults: [state_ppo, _self_]\nenv:\n  train:\n    init_params:\n      backend: isaaclab3\n')
    editor = Editor(scene, port=0, native_preview=False)
    try:
        import tools.web_editor as W

        editor.import_path.value = 'projects/piper_phone_sim/assets/piper_x.urdf'
        editor._import_asset()  # guarded: the page shows the reason instead of raising
        assert editor.messages and editor.messages[-1]['error']
        assert W.load_library(W.LIBRARY) == []  # nothing registered into the shared library
        assert '不能直接用 URDF 生成实体' in editor.messages[-1]['text']
        assert 'asset import' in editor.messages[-1]['text']
    finally:
        editor.server.stop()


def test_thumbnail_sketch_of_exported_mesh(tmp_path):
    mesh = tmp_path / 'part.mesh.json.gz'
    with gzip.open(mesh, 'wt') as stream:
        json.dump({'parts': [{'name': '/World/box/base/visual', 'vertices': [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
                              'faces': [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]}],
                   'frames': {'base': frames.IDENTITY_POSE}, 'joints': []}, stream)
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from tools.web_editor import render_thumbnail, thumbnail_key
data = render_thumbnail({{'path': {str(mesh)!r}}})
assert data[:8] == b'\\x89PNG\\r\\n\\x1a\\n', data[:8]
assert thumbnail_key('box', {{}}) == 'box' != thumbnail_key('box', {{'size': [1, 1, 1]}})
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_a_scanned_map_is_drawn_as_its_scan_or_its_collision(tmp_path):
    """The map in the editor is the room itself, not a placeholder box; the inspector switches to the colliders."""
    import yaml
    project = tmp_path / 'goal'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    document = yaml.safe_load(scene.read_text())
    document['entities'].append({'name': 'map', 'factory': 'usd_object', 'prim_name': 'Map',
                                 'parameters': {'usd_path': str(tmp_path / 'assets/tiny/usd/tiny.usda')}})
    scene.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
import numpy as np
from shared.scan_map import write_usd
import tools.web_editor as W

asset = Path({str(tmp_path / 'assets/tiny')!r})
grid = np.stack(np.meshgrid(np.linspace(-2, 2, 41), np.linspace(-1.5, 1.5, 31)), -1).reshape(-1, 2)
points = np.c_[grid, np.zeros(len(grid))].astype(np.float32)
rows, columns = 31, 41
index = np.arange(rows * columns).reshape(rows, columns)
quads = np.stack([index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()], 1)
faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
mesh = {{'vertices': points, 'faces': faces}}
colours = np.tile(np.array([.62, .6, .58], np.float32), (len(points), 1))
write_usd(asset / 'usd' / 'tiny.usda', {{'gaussians': {{
    'positions': points, 'rotations': np.tile(np.array([0, 0, 0, 1], np.float32), (len(points), 1)),
    'scales': np.full((len(points), 3), .01, np.float32), 'opacities': np.full(len(points), .9, np.float32),
    'sh': np.tile(np.array([1., 1., 1.], np.float32), (len(points), 1)), 'degree': 0}}}}, mesh,
    name='tiny', tile=2.0)
(asset / 'preview').mkdir(parents=True, exist_ok=True)
np.savez_compressed(asset / 'preview' / 'tiny.npz', points=points, colors=colours,
                    scales=np.full((len(points), 3), .02, np.float32),
                    rotations=np.tile(np.array([0, 0, 0, 1], np.float32), (len(points), 1)),
                    opacities=np.full(len(points), .9, np.float32))

W.MAP_SPLATS_FIRST = 100  # the rest of the map's splats follow per browser
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
info = editor.info['world/map']
appearance = [node for node in info['meshes'] if node.mode == 'appearance']
collision = [node for node in info['meshes'] if node.mode == 'collision']
assert len(appearance) == 1 and len(collision) > 1, (len(appearance), len(collision), [n.mode for n in info['meshes']], info['note'])
# The appearance is the splats themselves: centres, second moments, colours and opacities, as viser draws them.
shape = appearance[0].shape
assert shape['type'] == 'gaussians' and shape['centers'].shape == points.shape
assert shape['covariances'].shape == (len(points), 3, 3) and shape['opacities'].shape == (len(points),)
assert np.allclose(shape['covariances'], np.transpose(shape['covariances'], (0, 2, 1)), atol=1e-6)  # symmetric
assert all(node.shape['type'] == 'mesh' for node in collision)
# One display at a time: the scan is drawn, the colliders are in the tree but not in the view.
assert editor._node_shown(appearance[0]) and not any(editor._node_shown(node) for node in collision)
class Sent:  # what a browser was sent past the first splats
    removed = False
    def remove(self):
        Sent.removed = True
assert len(editor.splat_rest) == 1
next(iter(editor.splat_rest.values()))['sent'].append(Sent())
editor._set_map_display('world/map', 'collision')
assert not editor._node_shown(appearance[0]) and all(editor._node_shown(node) for node in collision)
assert Sent.removed and not editor.splat_rest  # no splats left behind in the browsers
assert appearance[0].handle is None and collision[0].handle is not None  # switching redraws (emit)
# 外观 + 碰撞: both drawn, the colliders see-through, to check that they line up with the scan.
editor._set_map_display('world/map', 'both')
assert editor._node_shown(appearance[0]) and all(editor._node_shown(node) for node in collision)
assert type(appearance[0].handle).__name__ == 'GaussianSplatHandle' and collision[0].handle is not None
# Clicking the room selects the map in the terrain tier (behind robots, objects and sensors), in either display.
hits = dict(editor.hits((0.0, 0.0, 3.0), (0.0, 0.0, -1.0)))
assert hits.get(('entity', 'world/map')) == 2, hits
assert editor._is_map('world/map') and not editor._is_map('world/robot')
# A native export of the map (the editor exports every USD entity) does not replace the scan with its meshes.
exported = Path({str(tmp_path)!r}) / 'map.mesh.json.gz'
exported.write_bytes(b'')
editor.manifest['world/map'] = {{'path': str(exported), 'preview_version': 1}}
editor._build_tree()
assert [node.mode for node in editor.info['world/map']['meshes']].count('appearance') == 1
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_headless_picking_parent_and_axes(tmp_path):
    project = tmp_path / 'lift'
    shutil.copytree(ROOT / 'projects/assembly_lift', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
import tools.web_editor as W
from shared.assembly.editing import SceneDocument
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
gui, handles = editor.server.gui, {{}}
for method in ('add_dropdown', 'add_button'):
    def wrap(label, *args, _original=getattr(gui, method), **kwargs):
        handles[label] = _original(label, *args, **kwargs)
        return handles[label]
    setattr(gui, method, wrap)
cube, table = ('entity', 'world/object'), ('entity', 'world/table')
# Overlapping bodies: clicking the selection again cycles to what lies behind it.
top = editor.info['world/object']['node'].world()[:3, 3] + (0, 0, 2)
first = editor.pick(top, (0, 0, -1))
assert first == cube, first
assert editor.pick(top, (0, 0, -1), cube) == table
assert editor.pick(top, (0, 0, -1), table) == cube
# Only the drawn gizmo handles block selection, not a sphere around the selection.
editor.select(table)
centre = np.asarray(editor.gizmo.position)
x_axis = W.F.quat_matrix(editor.gizmo.wxyz)[:3, 0]
unit = editor._gizmo_unit(centre + (0, 0, 2))  # the fixed-size gizmo's world length seen from 2 m above
assert editor._near_gizmo(centre + x_axis * unit * .8 + (0, 0, 2), (0, 0, -1))
assert not editor._near_gizmo(centre + (-.3, -.3, 2), (0, 0, -1))
# Choosing a parent only previews; 应用 writes it, keeps the world position, the gizmo and the open section.
editor.open_section = '父物体'
editor.select(cube)
world = editor.info['world/object']['node'].world()
assert not handles['应用'].visible and not handles['解除父物体（保留当前位置）'].visible
handles['父物体'].value = next(label for label in handles['父物体'].options if label.startswith('table'))
assert 'world/object' not in SceneDocument(editor.scene).snapshot().get('layout_parents', {{}}), 'applied before 应用'
assert handles['应用'].visible and editor.gizmo.visible
handles['应用'].value = True
assert SceneDocument(editor.scene).snapshot()['layout_parents']['world/object']['entity'] == 'world/table'
assert editor.selected == cube and editor.gizmo.visible and editor.open_section == '父物体', (editor.selected, editor.gizmo.visible, editor.open_section)
assert np.allclose(editor.info['world/object']['node'].world(), world, atol=1e-6)
assert not handles['应用'].visible and handles['解除父物体（保留当前位置）'].visible
handles['父物体'].value = W.NONE
assert SceneDocument(editor.scene).snapshot()['layout_parents']['world/object']['entity'] == 'world/table'
handles['应用'].value = True
assert 'world/object' not in SceneDocument(editor.scene).snapshot().get('layout_parents', {{}})
assert editor.open_section == '父物体'
# Deleting a parent asks first and keeps its children where they are.
assert editor.deletion_plan('world/robot')['dropped'] == ['world/ee_frame']  # A frame sensor needs its body.
editor.open_section = '父物体'
editor.select(cube)
handles['父物体'].value = next(label for label in handles['父物体'].options if label.startswith('table'))
handles['应用'].value = True
editor._delete('world/table')
assert 'world/table' in editor.items, 'deleted before confirmation'
handles['删除'].value = True
assert 'world/table' not in editor.items and 'world/object' in editor.items
assert not SceneDocument(editor.scene).snapshot().get('layout_parents')
assert np.allclose(editor.info['world/object']['node'].world(), world, atol=1e-6)
# The floor is the ground plane entity's; the faint reference grid shows only while no ground is shown.
floor = ('entity', 'world/floor')
assert editor.info['world/floor']['node'].shape['type'] == 'checker' and not editor.floor_grid.visible
editor.toggle_hidden(floor)
assert editor.floor_grid.visible
editor.toggle_hidden(floor)
assert not editor.floor_grid.visible
# The app asks what a deletion changes, shows it in its own dialog and deletes only on confirmation.
editor.select(floor)
plan = editor.ui_get('delete', {{}})
assert plan['paths'] == ['world/floor'] and plan['lines'][-1] == '可用 Ctrl-Z 撤回。', plan
assert 'world/floor' in editor.items
editor.ui_post('delete', {{'paths': plan['paths']}})
assert 'world/floor' not in editor.items and editor.floor_grid.visible
# Camera looking along world +Z with +X to the right: the X axis points right on screen.
svg = W.axes_svg((1.0, 0.0, 0.0, 0.0))
assert 'x2="26.0" y2="0.0" stroke="#e03131"' in svg, svg
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_scene_clicks_with_ctrl_or_shift_extend_the_selection(tmp_path):
    """Ctrl/Cmd-click in the 3D view toggles and Shift-click adds, building the same selection the outliner
    rows do, so the gizmo, hiding and deleting act on all of them."""
    project = tmp_path / 'lift'
    shutil.copytree(ROOT / 'projects/assembly_lift', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
from types import SimpleNamespace
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
import tools.web_editor as W
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
robot, table = ('entity', 'world/robot'), ('entity', 'world/table')
click_cbs = {{entry.modifier: entry.callback for entry in editor.server.scene._scene_pointer_cb
             if entry.event_type == 'click'}}
assert set(click_cbs) == {{None, 'cmd/ctrl', 'shift'}}, sorted(click_cbs, key=str)


def click(modifier, origin, direction=(0, 0, -1)):
    """A click as viser delivers it: the modifier decides which registered callback fires."""
    event = SimpleNamespace(ray_origin=origin, ray_direction=direction, modifier=modifier, client=None, client_id=0,
                            screen_pos=((0.5, 0.5),))
    click_cbs[modifier](event)


above_robot = (0., 0., 2.)
above_table = np.asarray(editor.info['world/table']['node'].world())[:3, 3] + (0.3, 0, 2)
sky = (0., 0., 20.)
assert editor.pick(above_robot, (0, 0, -1)) == robot and editor.pick(above_table, (0, 0, -1)) == table
click(None, above_table)
assert editor.selection() == [table] and editor.selected == table
click('cmd/ctrl', above_robot)  # the robot joins; the table keeps its highlight
assert set(editor.selection()) == {{robot, table}} and editor.selected == robot
rows = {{row['id']: row for row in editor.outliner_get('state', {{}})['rows']}}
assert rows['entity:world/robot']['selected'] and rows['entity:world/table']['selected']
click('shift', above_table)  # already selected: Shift keeps it and only makes it active
assert set(editor.selection()) == {{robot, table}} and editor.selected == table
click('cmd/ctrl', above_robot)  # Ctrl-clicking a selected object drops it
assert editor.selection() == [table]
click('cmd/ctrl', sky, (0, 0, 1))  # a modifier click on empty space keeps the selection
assert editor.selection() == [table]
click('shift', above_robot)  # Shift-click adds
assert set(editor.selection()) == {{robot, table}} and editor.selected == robot
assert editor._near_gizmo(above_robot, (0, 0, -1))  # the gizmo sits here, so a click on it changes nothing
click('cmd/ctrl', above_robot)
assert set(editor.selection()) == {{robot, table}}
click(None, sky, (0, 0, 1))  # a plain click on empty space clears it
assert editor.selection() == [] and editor.selected is None
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_placed_entities_are_set_down_on_the_surface_under_them(tmp_path):
    project = tmp_path / 'lift'
    shutil.copytree(ROOT / 'projects/assembly_lift', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
import tools.web_editor as W
from tools.web_editor import Editor
editor = Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
entry = next(item for item in editor.snapshot['catalog']['assets'] if item['id'] == 'dex_cube')
def place(name, position):
    editor._add_entity({{'name': name, 'factory': 'dex_cube', 'kind': 'entity', 'parameters': {{}},
                        'pose': {{'position': position, 'orientation': [1, 0, 0, 0]}}}}, entry, rest=True)
    return editor._world_points('world/' + name)
# Sunk under the floor (here 1.05 m below the table top) or in the air, away from the table: its lowest point
# ends REST_CLEARANCE above the floor.
floor = editor.surface_point([-1.5, 1.5, 3.0], [0, 0, -1])[2]
assert floor < -1.0
for name, z in (('sunk', -1.5), ('floating', 1.0)):
    lowest = place(name, [-1.5, 1.5, z])[:, 2].min()
    assert abs(lowest - (floor + W.REST_CLEARANCE)) < 1e-6, (name, lowest, floor)
# Over the table, sunk into its top: set on it, as the view's own ray finds it.
top = editor.surface_point([0.5, 0.3, 3.0], [0, 0, -1])[2]  # clear of the scene's own cube at (0.5, 0)
assert top > floor + 0.5, (top, floor)  # the table top, about 1 m over the floor
lowest = place('on_table', [0.5, 0.3, -0.01])[:, 2].min()  # cutting into the table top: lifted onto it
assert abs(lowest - (top + W.REST_CLEARANCE)) < 1e-3, (lowest, top)
# Pressing on an object turns the view; only the gizmo moves it. Moved level with snapping, from the floor
# onto the table, it slides up onto the top; End sets a lifted one down.
from types import SimpleNamespace
cube = ('entity', 'world/sunk')
assert not editor._body_draggable('world/sunk')
editor.select(cube)
level = editor.gizmo.position[2]
shown, draw = [], editor._update_frame
def spy(node, *args, **kwargs):  # every pose of the cube the view is sent
    if node is editor._node_of(cube):
        shown.append(float(node.world()[2, 3]))
    return draw(node, *args, **kwargs)
editor._update_frame = spy
for phase in ('update', 'update', 'end'):
    editor.gizmo.position = (0.5, 0.35, level)
    editor._gizmo_moved(SimpleNamespace(phase=phase))
editor._update_frame = draw
assert abs(editor._world_points('world/sunk')[:, 2].min() - (top + W.REST_CLEARANCE)) < 1e-3
# Dragged with snapping, it is only ever shown on the surface, never back at the height the gizmo stays at.
assert shown and all(abs(z - level) > 1e-3 for z in shown), (level, shown)
editor.ui_post('pose', {{'position': [0.5, 0.35, 0.8], 'rotation': [0, 0, 0]}})
editor.ui_post('drop', {{}})
assert abs(editor._world_points('world/sunk')[:, 2].min() - (top + W.REST_CLEARANCE)) < 1e-3
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_deleting_a_placement_region_keeps_dependants_static(tmp_path):
    project = tmp_path / 'navigation'
    shutil.copytree(ROOT / 'projects/planner_executor', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
from shared.assembly.editing import SceneDocument
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
gui, handles = editor.server.gui, {{}}
def wrap(label, *args, _original=gui.add_button, **kwargs):
    handles[label] = _original(label, *args, **kwargs)
    return handles[label]
gui.add_button = wrap
assert editor.items['world/destination']['reset']['region'] == 'world/arena'
assert editor.deletion_plan('world/arena')['unplaced'] == ['world/destination']
editor._delete('world/arena')
handles['删除'].value = True
entities = {{item['path']: item for item in SceneDocument(editor.scene).snapshot()['entities']}}
assert 'world/arena' not in entities and not entities['world/destination'].get('reset'), entities['world/destination']
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_deleting_a_ray_target_leaves_the_scanner_to_be_retargeted(tmp_path):
    project = tmp_path / 'navigation'
    shutil.copytree(ROOT / 'projects/planner_executor', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
from shared.assembly.editing import SceneDocument
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
gui, handles = editor.server.gui, {{}}
def wrap(label, *args, _original=gui.add_button, **kwargs):
    handles[label] = _original(label, *args, **kwargs)
    return handles[label]
gui.add_button = wrap
texts = []
def note(text, *args, _original=gui.add_markdown, **kwargs):
    texts.append(text)
    return _original(text, *args, **kwargs)
gui.add_markdown = note
assert editor.backend_problem is None, editor.backend_problem
editor._delete('world/robot')  # The dialog names the targets and observations that go with it.
modal = next(text for text in texts if text.startswith('删除 **robot**'))
assert '不再受策略控制：`robot`' in modal and '`robot.joint_position`' in modal, modal
assert editor.deletion_plan('world/ground')['retargeted'] == ['world/height_scanner']
editor._delete('world/ground')
handles['删除'].value = True
entities = {{item['path']: item for item in SceneDocument(editor.scene).snapshot()['entities']}}
assert 'world/ground' not in entities and entities['world/height_scanner']['meshes'] == [], entities
# Saved, but the scanner has nothing to cast rays at: the page says so.
assert 'needs meshes' in editor.backend_problem and 'needs meshes' in editor.status.content, editor.backend_problem
editor.select('world/height_scanner')
editor.pending['meshes']['world/height_scanner'] = ['world/robot']
editor.save()
entities = {{item['path']: item for item in SceneDocument(editor.scene).snapshot()['entities']}}
assert entities['world/height_scanner']['meshes'] == ['world/robot'], entities['world/height_scanner']
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_policy_lens_sets_robot_modes_and_lists_joints(tmp_path):
    """Robots are driven as a whole: the policy lens tints them, a robot's mode is saved as an exception in
    control.modes, and its movable joints list in the target order with fixed links folded away."""
    project = tmp_path / 'navigation'
    shutil.copytree(ROOT / 'projects/planner_executor', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
from shared.assembly.editing import SceneDocument
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
assert editor.robot_modes() == {{'robot': 'joint_position'}}
editor.outliner_post('lens', {{'lens': 'observe', 'role': 'executor'}})  # what the executor reads and drives
assert editor.tints == {{'world/robot': W.LENS_COLORS['executor']}}
state = editor.outliner_post('mode', {{'id': 'entity:world/robot', 'mode': 'joint_velocity'}})
assert [row['mode'] for row in state['rows'] if row['id'] == 'entity:world/robot'] == ['joint_velocity']
assert editor.collect()['control_modes'] == {{'robot': 'joint_velocity'}}
editor.save()
assert SceneDocument(editor.scene).snapshot()['control']['modes'] == {{'robot': 'joint_velocity'}}
editor.outliner_post('mode', {{'id': 'entity:world/robot', 'mode': 'none'}})
assert editor.tints.get('world/robot') == (W.LENS_COLORS['executor'] if editor.observation_uses().get('robot', {{}}).get('executor') else None)
editor.outliner_post('mode', {{'id': 'entity:world/robot', 'mode': 'joint_position'}})  # the default again
editor.save()
assert 'modes' not in SceneDocument(editor.scene).snapshot()['control']
# Joint rows: a fixed link folds into its parent, a serial chain stays at one depth, a branch indents.
joints = [dict(name='j1', parent='base', child='l1', type='revolute'), dict(name='mount', parent='l1', child='hand', type='fixed'),
          dict(name='f1', parent='hand', child='finger1', type='prismatic'), dict(name='f2', parent='hand', child='finger2', type='prismatic'),
          dict(name='j2', parent='l1', child='l2', type='revolute')]
editor.info['world/robot']['kinematics'] = {{'frames': {{}}, 'joints': joints}}
editor.initial_display = lambda path: {{'joint_positions': {{'j1': 0, 'j2': 0, 'f1': 0, 'f2': 0}}}}
assert [(row['name'], row['depth'], row['index']) for row in editor.joint_rows('world/robot')] == \
    [('j1', 0, 0), ('f1', 1, 2), ('f2', 1, 3), ('j2', 1, 1)]
editor.select_joint('world/robot', 'j2')
assert editor.panel_context()['joint']['name'] == 'j2' and editor.selected == ('entity', 'world/robot')
# Any read input keeps its latest frames (history), its own previous action too; scene.yaml names them as inputs.
import yaml
editor.outliner_post('history', {{'role': 'executor', 'key': 'robot.joint_position', 'frames': 3}})
editor.outliner_post('history', {{'role': 'executor', 'key': 'executor.output', 'frames': 2}})
rows = {{row['key']: row['frames'] for c in editor.ui_scene()['components'] if c['role'] == 'executor'
        for g in c['inputs'] for row in g['rows']}}
assert rows['robot.joint_position'] == 3 and rows['executor.output'] == 2 and rows['robot.joint_velocity'] == 1, rows
editor.ui_post('undo', {{}})
assert 'executor.output' not in editor.input_history('executor')
editor.ui_post('redo', {{}})
editor.save()
layer = lambda: yaml.safe_load(open({str(project / 'scene.yaml')!r}))['policy']['layers']['executor']
assert layer()['history'] == {{'robot.joint_position': 3, 'executor': 2}}, layer()
editor.outliner_post('history', {{'role': 'executor', 'key': 'executor.output', 'frames': 1}})  # the current frame only
editor.outliner_post('observe', {{'role': 'executor', 'key': 'robot.joint_position', 'on': False}})  # its window goes with it
editor.save()
assert 'history' not in layer() and 'robot.joint_position' not in layer()['inputs'], layer()
try:
    editor.set_history.__wrapped__(editor, 'executor', 'robot.joint_velocity', 0)
    raise AssertionError('0 frames must be refused')
except ValueError:
    pass
# Training the other layer says what that leaves inconsistent: the executor still reads its own actions.
editor.outliner_post('observe', {{'role': 'executor', 'key': 'executor.output', 'on': True}})
editor.outliner_post('train', {{'role': 'planner'}})
assert editor.messages[-1]['error'] and 'executor（自己）' in editor.messages[-1]['text'], editor.messages[-1]
# An import keeps its converter process (to cancel it); the shelf state the page polls stays JSON.
import json, subprocess
editor.jobs = [{{'key': 'import:x', 'name': 'x', 'running': True, 'error': False, 'done': 0, 'total': 0, 'message': '导入 x…',
                'started': 0, 'process': subprocess.Popen(['true'])}}]
json.dumps(editor._shelf_state())
assert editor._job_cards()[0]['cancel']
editor.jobs[0]['process'].wait()
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_observe_lens_and_component_settings(tmp_path):
    project = tmp_path / 'lift'
    shutil.copytree(ROOT / 'projects/assembly_lift', project, ignore=shutil.ignore_patterns('__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
from shared.assembly.editing import SceneDocument
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
assert list(editor.observation_order) == ['planner', 'executor'] and editor.train_role == 'executor'
# control.output (the older form) lists its targets per asset; their modes are not switched per robot.
assert editor.robot_modes() == {{'robot': 'joint_position'}}
try:
    editor.set_robot_mode.__wrapped__(editor, 'robot', 'joint_velocity')
    raise AssertionError('a listed control.output must not take modes')
except ValueError:
    pass
# Planner (fixed) sees no component interfaces; executor (trained) reads the planner's and its own previous actions.
groups = {{role: [g['key'] for g in editor.observation_groups(role)] for role in editor.observation_order}}
assert not {{'planner', 'executor'}} & set(groups['planner']), groups
assert 'planner' in groups['executor'] and 'executor' in groups['executor'], groups
own = next(g for g in editor.observation_groups('executor') if g['key'] == 'executor')
assert [row['name'] for row in own['rows']] == ['output'], own
state = editor.outliner_post('train', {{'role': 'planner'}})
assert state['train'] == 'planner' and editor.collect()['control_train'] == 'planner'
editor.undo_edit()
assert editor.train_role == 'executor' and 'control_train' not in editor.collect()
editor.redo_edit()
saved = SceneDocument(editor.scene).snapshot()['control']['components']
key = next(row['key'] for group in editor.observation_groups('planner') for row in group['rows']
           if not row['enabled'] and row['available'])
editor.outliner_post('lens', {{'lens': 'observe', 'role': 'planner'}})
editor.outliner_post('observe', {{'role': 'planner', 'key': key, 'on': True}})
native = key.partition('.')[0]
path = editor.native_path(native)
assert path is None or editor.tints.get(path) == W.LENS_COLORS['planner']
ticked = [item for item in editor.observation_order['planner'] if item in {{key, *saved['planner']['observations']}}]
assert editor.collect()['observations'] == {{'planner': ticked}}
editor.outliner_post('component', {{'role': 'planner', 'field': 'period', 'value': '0.015'}})  # not a multiple of dt
editor.save()
assert 'error' in editor.status.content
editor.outliner_post('component', {{'role': 'planner', 'field': 'period', 'value': '0.1'}})
editor.outliner_post('component', {{'role': 'planner', 'field': 'dimension', 'value': '6'}})
assert editor.collect()['components'] == {{'planner': {{'period': 0.1, 'dimension': 6}}}}
assert [c['period'] for c in editor.panel_context()['components'] if c['role'] == 'planner'] == ['0.1']
editor.save()
saved = SceneDocument(editor.scene).snapshot()['control']
assert saved['train'] == 'planner' and key in saved['components']['planner']['observations']
assert saved['components']['planner']['period'] == 0.1 and saved['components']['planner']['dimension'] == 6
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_shelf_sensors_arrive_mounted_and_ray_sensors_keep_the_ground(tmp_path):
    project = tmp_path / 'navigation'
    shutil.copytree(ROOT / 'projects/planner_executor', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
import shared.assembly.visuals as V
V.SHARED_CACHE = V.Path({str(tmp_path / 'cold_cache')!r})  # Ignore meshes cached on this machine.
from shared.assembly.editing import SceneDocument
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
texts = []
def note(text, *args, _original=editor.server.gui.add_markdown, **kwargs):
    texts.append(text)
    return _original(text, *args, **kwargs)
editor.server.gui.add_markdown = note
def entities():
    return {{item['path']: item for item in SceneDocument(editor.scene).snapshot()['entities']}}
editor.initial_display = lambda path: {{}}  # Link names come from the native export, not done yet.
editor._choose_asset('contact_sensor')
editor._add_asset()
assert '刷新原生网格' in editor.status.content and 'world/contact_sensor' not in entities(), editor.status.content
editor.initial_display = lambda path: {{'root_body': 'base', 'body_names': ['base', 'FL_foot', 'FR_foot']}} \
    if path == 'world/robot' else {{}}
for factory in ('contact_sensor', 'frame_transformer', 'height_scanner', 'camera'):
    editor._choose_asset(factory)
    assert editor.asset_mount.visible and editor.asset_mount.value.startswith('robot'), editor.asset_mount.options
    # isaaclab3: a camera may also stand fixed in the world, every other sensor follows a body
    assert (W.FREE in editor.asset_mount.options) == (factory == 'camera'), editor.asset_mount.options
    editor._add_asset()
    assert editor.backend_problem is None, (factory, editor.backend_problem)
added = entities()
for path in ('world/contact_sensor', 'world/frame_transformer', 'world/height_scanner_2', 'world/camera'):
    assert added[path]['mount'] == {{'entity': 'world/robot', 'body': 'base'}}, added[path]
assert added['world/frame_transformer']['parameters']['target_body'] == 'base'
assert added['world/height_scanner_2']['meshes'] == ['world/ground']
editor.select(('entity', 'world/frame_transformer'))  # The reported frame is picked from the mount's links.
assert editor.parameter_fields['target_body'].options == ('base', 'FL_foot', 'FR_foot')
editor._delete('world/ground')
assert '将没有射线目标' in next(text for text in texts if text.startswith('删除 **ground**'))
editor._remove('world/ground', editor.deletion_plan('world/ground'))
assert editor.backend_problem and entities()['world/height_scanner']['meshes'] == []
editor._choose_asset('ground_plane')  # A new ground becomes the target of scanners aiming at all ground.
editor._add_asset()
after = entities()
assert after['world/height_scanner']['meshes'] == after['world/height_scanner_2']['meshes'] == ['world/ground_plane']
assert editor.backend_problem is None, editor.backend_problem
editor._choose_asset('ground_plane')
editor._add_asset()
assert entities()['world/height_scanner']['meshes'] == ['world/ground_plane', 'world/ground_plane_2']
assert editor.backend_problem is None, editor.backend_problem
editor._remove('world/robot', editor.deletion_plan('world/robot'))  # isaaclab3: only a camera stays, fixed in the world
left = entities()
assert {{path for path, item in left.items() if item['category'] == 'sensor'}} == {{'world/camera'}}, sorted(left)
assert not left['world/camera'].get('mount'), left['world/camera']
assert editor.backend_problem is None, editor.backend_problem
editor._choose_asset('box')
editor._add_asset()
editor.items['world/box']['exported'] = True  # Exported without a body: a static box (no mass) holds no sensor.
editor.select(('entity', 'world/box'))
editor._choose_asset('camera')
assert 'world/box' not in editor.mount_targets.values(), editor.mount_targets
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_typed_camera_parameters(tmp_path):
    project = tmp_path / 'piper_pick'
    shutil.copytree(ROOT / 'projects/piper_pick', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
from shared.assembly.editing import SceneDocument
from shared.assembly.catalog import describe_scene
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
editor.select(('entity', 'world/wrist_camera'))
fields = editor.parameter_fields
assert set(fields) == {{'width', 'height', 'data_types', 'focal_length', 'clipping_range', 'depth_clipping'}}, fields
fields['width'].value = 64
fields['data_types']['distance_to_image_plane'].value = True
assert editor.camera_optics(editor.items['world/wrist_camera'])[:2] == (64.0, 120.0)
editor.undo_edit()  # One step per field: only the depth output reverts.
assert editor.collect()['entities'][0]['changes']['parameters'] == {{'width': 64}}, editor.collect()
editor.select(('entity', 'world/wrist_camera'))
editor.parameter_fields['data_types']['distance_to_image_plane'].value = True
editor.save()
parameters = SceneDocument(editor.scene).entities['world/wrist_camera']['parameters']
assert parameters == {{'width': 64, 'data_types': ['rgb', 'distance_to_image_plane']}}, parameters
depth = next(e for e in describe_scene(editor.scene)['observations'] if e['id'] == 'wrist_camera.distance_to_image_plane')
assert list(depth['information']['shape']) == [120, 64, 1]
editor.select(('entity', 'world/wrist_camera'))
assert editor.parameter_fields['data_types']['distance_to_image_plane'].value
editor.parameter_fields['data_types']['rgb'].value = False
editor.parameter_fields['data_types']['distance_to_image_plane'].value = False
editor.save()  # No output left: rejected with an explicit message, file unchanged.
assert 'error' in editor.status.content and 'data_types' in editor.status.content, editor.status.content
assert SceneDocument(editor.scene).entities['world/wrist_camera']['parameters'] == parameters
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_new_environment_names_its_backend_and_keeps_observation_order(tmp_path):
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import yaml
import tools.web_editor as W
from shared.assembly import starter
starter.PROJECTS = __import__('pathlib').Path({str(tmp_path)!r})
editor = W.Editor({str(ROOT / 'projects/planner_executor/scene.yaml')!r}, port=0, native_preview=False)
editor.new_name.value, editor.new_template.value = 'fresh_nav', 'planner_executor'
editor._new_environment()
assert editor.draft == 'fresh_nav' and editor.snapshot.get('control'), editor.status.content
# Untick an observation, save, tick it again: it returns to its old slot.
role = editor.train_role
before = [key for key in editor.observation_order[role] if editor.observation_enabled.get((role, key))]
middle = before[1]
editor.observation_enabled[(role, middle)] = False
editor.save()
assert editor.draft is None and editor.target == starter.PROJECTS / 'fresh_nav/scene.yaml'
assert editor.scene.parent == editor.target.parent and editor.scene.read_text() == editor.target.read_text()
assert [p.name for p in editor.target.parent.glob('.scene.yaml.*.editing')] == [editor.scene.name]  # only the live copy
assert yaml.safe_load((editor.scene.parent / 'train.yaml').read_text())['env']['train']['init_params']['backend'] == 'isaaclab3'
assert editor.backend_problem is None, editor.backend_problem
editor.observation_enabled[(role, middle)] = True
editor.save()
text = editor.target.read_text()
assert not text.lstrip().startswith('{{')
# scene.yaml lists a layer's inputs; another layer's result is selected by its name (planner.goal -> planner).
from shared.assembly.layers import layer_tokens
layers = yaml.safe_load(text)['policy']['layers']
assert layers[role]['inputs'] == layer_tokens(before, layers)
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.skipif(find_spec('viser') is None or find_spec('trimesh') is None, reason='viser or trimesh not installed')
def test_textured_part_is_one_glb_with_a_primitive_per_surface(tmp_path):
    import struct
    from PIL import Image
    import tools.web_editor as W
    Image.new('RGB', (512, 512), (200, 120, 40)).save(tmp_path / 'wood.png')
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3]], dtype=np.uint32)
    surface = {'uv': np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0, 0], [0, 1]], dtype=np.float32),
               'pieces': [{'faces': 2, 'texture': str(tmp_path / 'wood.png'), 'tint': [1, 1, 1], 'color': [.8, .5, .2]},
                          {'faces': 2, 'texture': None, 'tint': None, 'color': [.1, .1, .1]}]}
    data = W.surface_glb(vertices, faces, surface, (178, 189, 201))
    length = struct.unpack('<I', data[12:16])[0]
    gltf = json.loads(data[20:20 + length])
    assert len(gltf['meshes']) == 2 and len(gltf.get('images', [])) == 1
    assert W.surface_glb(vertices, faces, surface, (178, 189, 201)) is data  # cached per arrays
    assert max(W._texture_image(str(tmp_path / 'wood.png')).size) == W.TEXTURE_PIXELS


def test_editor_app_reads_and_edits_the_selection(tmp_path):
    """The app's panels (tools/editor_ui) go through Editor.ui_get / ui_post: the same edits and undo as the view."""
    project = tmp_path / 'navigation'
    shutil.copytree(ROOT / 'projects/planner_executor', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    scene.write_text(scene.read_text().replace('\npolicy:', '\n- name: cube\n  factory: dex_cube\npolicy:', 1))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
from shared.assembly.editing import SceneDocument
editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
# Nothing selected: the scene's policy (components, robots) fills the panel.
overview = editor.ui_get('inspector', {{}})
assert overview['owner'] is None and not editor.ui_get('state', {{}})['dirty']
assert [c['role'] for c in overview['scene']['components']] == ['planner', 'executor'], overview['scene']
assert [r['key'] for r in overview['scene']['robots']] == ['robot'] and overview['scene']['automatic']
assert set(editor.ui_get('state', {{}})['simulation']) >= {{'physics', 'renderer'}}
editor.ui_post('gizmo', {{'mode': 'scale'}})
assert editor.ui_get('state', {{}})['gizmo'] == 'scale' and editor.gizmo.disable_rotations and editor.gizmo.disable_sliders
editor.ui_post('gizmo', {{'mode': 'move'}})
# Scale is part of the transform, not of the raw parameters.
editor.outliner_post('select', {{'id': 'entity:world/cube'}})
data = editor.ui_get('inspector', {{}})
assert data['scale'] == [0.8, 0.8, 0.8] and 'scale' not in [f['name'] for f in data.get('parameters', [])]  # the asset's default
editor.ui_post('scale', {{'value': [2.0, 2.0, 1.0]}})
assert editor.ui_get('inspector', {{}})['scale'] == [2.0, 2.0, 1.0]
editor.ui_post('undo', {{}})
assert editor.ui_get('inspector', {{}})['scale'] == [0.8, 0.8, 0.8]
editor.outliner_post('select', {{'id': 'entity:world/destination'}})
data = editor.ui_get('inspector', {{}})
assert data['shape']['shape'] == 'point' and data['reset']['region'] == 'world/arena' and 'world/arena' in data['reset']['areas']
editor.ui_post('pose', {{'position': [1.0, 2.0, 0.0]}})
assert editor.ui_get('inspector', {{}})['position'][:2] == [1.0, 2.0] and editor.ui_get('state', {{}})['dirty']
editor.ui_post('reset', {{'region': None}})
assert editor.ui_get('inspector', {{}})['reset']['region'] is None
editor.ui_post('undo', {{}})
editor.ui_post('undo', {{}})
assert editor.ui_get('inspector', {{}})['reset']['region'] == 'world/arena' and not editor.ui_get('state', {{}})['dirty']
editor.ui_post('attach', {{'target': 'world/robot'}})  # an abstract entity follows the robot's root
parent = editor.ui_get('inspector', {{}})['parent']
assert (parent['kind'], parent['entity'], parent['mode']) == ('follow', 'world/robot', 'physical') and parent['modes'][0] == ['physical', '跟随']
editor.ui_post('parent', {{'target': None}})
assert 'parent' not in editor.ui_get('inspector', {{}})
editor.outliner_post('select', {{'id': 'entity:world/robot'}})
data = editor.ui_get('inspector', {{}})
assert data['mode'] == 'joint_position' and [field['name'] for field in data['parameters']] == ['actuators']
editor.ui_post('parameter', {{'name': 'actuators', 'value': 'supermimic'}})
editor.ui_post('label', {{'value': '机器狗'}})  # not an identifier: only the name shown
editor.ui_post('save', {{}})
saved = {{item['path']: item for item in SceneDocument(editor.scene).snapshot()['entities']}}
assert saved['world/robot']['parameters'].get('actuators') == 'supermimic' and saved['world/robot']['label'] == '机器狗'
# An identifier renames the entity and what refers to it (observations, mounts), not its factory.
before = {{key for keys in editor.observation_order.values() for key in keys if key.startswith('robot.')}}
editor.ui_post('label', {{'value': 'dog'}})
document = SceneDocument(editor.scene)
saved = {{item['path']: item for item in document.snapshot()['entities']}}
assert 'world/robot' not in saved and saved['world/dog']['factory'] == 'go2' and editor.selected == ('entity', 'world/dog')
assert saved['world/dog']['label'] == 'dog'
observed = [key for layer in document.data['policy']['layers'].values() for key in layer['inputs']]
assert observed and not any(key.startswith('robot.') for key in observed) and any(key.startswith('dog.') for key in observed), observed
assert all(item['mount']['entity'] == 'world/dog' for item in saved.values() if (item.get('mount') or {{}}).get('entity', '').endswith('dog'))
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_editor_app_groups_parents_cameras_and_imports(tmp_path):
    """Layout groups (Ctrl+G), the parent relation and link, the camera view and file imports through the app."""
    project = tmp_path / 'navigation'
    shutil.copytree(ROOT / 'projects/planner_executor', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    scene.write_text(scene.read_text().replace('\npolicy:', '\n- name: cube\n  factory: dex_cube\n- name: cam\n  factory: camera\n'
                                               '  pose: {position: [1, 0, 1], orientation: [1, 0, 0, 0]}\npolicy:', 1))
    import trimesh
    trimesh.creation.box((0.2, 0.4, 0.1)).export(tmp_path / 'crate.glb')
    script = f'''
import sys, time
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W
import shared.asset_import as A
from pathlib import Path
W.LIBRARY, A.IMPORTED = Path({str(tmp_path / 'library.json')!r}), Path({str(tmp_path / 'imported')!r})
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
# The app hides viser's panels: they are not built, and errors go to the app's toast only.
editor.ui_post('classic', {{'on': False}})
editor.outliner_post('select', {{'id': 'entity:world/cube'}})
assert not editor.inspector_items
# Parent: physical (fixed) or only laid out, chosen in place.
editor.ui_post('attach', {{'target': 'world/robot', 'mode': 'layout'}})
parent = editor.ui_get('inspector', {{}})['parent']
assert parent['mode'] == 'layout' and [m for m, _ in parent['modes']] == ['physical', 'layout'] and parent['body'] == ''
editor.ui_post('undo', {{}})
assert 'parent' not in editor.ui_get('inspector', {{}})
# The parent dialog: what the target offers, then the cube moved onto the robot's frame.
options = editor.ui_get('attach', {{'target': 'world/robot'}})
assert options['mode'] == 'physical' and [m for m, _ in options['modes']] == ['physical', 'layout'] and options['linkable']
editor.ui_post('attach', {{'target': 'world/robot', 'mode': 'layout', 'body': '', 'place': 'align'}})
assert editor.ui_get('inspector', {{}})['position'] == [0.0, 0.0, 0.0]
editor.ui_post('undo', {{}})
# Ctrl+G: the selection becomes one layout group; ungrouping keeps the places.
editor.outliner_post('select', {{'id': 'entity:world/cam', 'mode': 'toggle'}})
editor.ui_post('group', {{}})
assert editor.selected == ('group', 'group_1') and set(editor.snapshot['layout_groups']['group_1']['entities']) == {{'world/cube', 'world/cam'}}
editor.ui_post('ungroup', {{}})
assert not editor.snapshot.get('layout_groups')
# A camera shows its view (rendered by a browser; none is connected here).
editor.outliner_post('select', {{'id': 'entity:world/cam'}})
data = editor.ui_get('inspector', {{}})
assert data['camera']['width'] == 160 and [p['name'] for p in data['parameters']][:2] == ['width', 'height']
assert editor.ui_camera() is None
# The policy page names what each component reads, and the camera's images are typed choices.
scene_page = editor.ui_scene()
inputs = {{component['role']: component['inputs'] for component in scene_page['components']}}
assert all(group['rows'] and (group['path'] is None or group['icon']) for groups in inputs.values() for group in groups), inputs
assert not any(row['key'] == 'simulation.gravity' and not row['enabled']
               for groups in inputs.values() for group in groups for row in group['rows'])  # a constant: not offered
# A whole input group dropped at once is one undo step.
role, group = next((role, group) for role, groups in inputs.items() for group in groups if group['read'] > 1)
keys = [row['key'] for row in group['rows'] if row['enabled']]
editor.ui_post('unread', {{'role': role, 'keys': keys}})
assert not any(editor.observation_enabled.get((role, key)) for key in keys)
editor.ui_post('undo', {{}})
assert all(editor.observation_enabled.get((role, key)) for key in keys)
editor.ui_post('parameter', {{'name': 'data_types', 'value': ['rgb', 'distance_to_image_plane']}})
keys = [q['key'] for q in editor.ui_get('inspector', {{}})['signals']]
assert any('distance_to_image_plane' in key or 'depth' in key for key in keys), keys  # the catalog follows at once
# A sensor from the context menu: mounted on the robot's root link (its links come from the native export,
# reused from the shared mesh cache when there is one) and selected; without links it says so.
try:
    editor.ui_post('add_sensor', {{'factory': 'camera', 'target': 'world/robot'}})
    added = editor.items[editor.selected[1]]
    assert added['factory'] == 'camera' and added['mount']['entity'] == 'world/robot' and added['mount']['body'], added
except ValueError as error:
    assert '连杆名尚未解析' in str(error), error
# Selecting a contact sensor or a height scanner draws what it measures.
editor.outliner_post('select', {{'id': 'entity:world/contact_forces'}})
assert editor.sensor_marker and editor.ui_get('inspector', {{}})['parameters'][0]['name'] == 'update_period'
editor.outliner_post('select', {{'id': 'entity:world/height_scanner'}})
assert editor.sensor_marker
editor.outliner_post('select', {{'id': 'entity:world/cube'}})
assert not editor.sensor_marker
# Import: a mesh file uploaded, converted to USD in the background, listed on the shelf and added standing on the ground.
with open({str(tmp_path / 'crate.glb')!r}, 'rb') as stream:
    editor.import_file('abcdefgh12', 'crate.glb', stream, Path({str(tmp_path / 'crate.glb')!r}).stat().st_size)
assert editor.import_finish({{'batch': 'abcdefgh12', 'kind': 'object', 'name': 'crate'}})['name'] == 'crate'
for _ in range(300):
    if not any(job['running'] for job in editor.jobs):
        break
    time.sleep(.1)
assert not any(job['error'] for job in editor.jobs), editor.jobs
item = next(item for item in editor.snapshot['entities'] if item['name'] == 'crate')
# A user's import is the project's: in its assets/, on its own shelf, not the workspace's.
own = Path(editor.target).parent / 'assets'
assert item['factory'] == 'usd_object' and item['parameters']['usd_path'] == str(own / 'crate/usd/crate.usda')
assert abs(item['pose']['position'][2] - 0.2) < 1e-6  # glTF is Y-up: its 0.4 m Y side stands up, the bottom on the ground
assert [entry['id'] for entry in W.load_library(own / 'library.json')] == ['crate'] and not W.load_library()
assert 'project:crate' in editor.gallery_entries and not any(A.IMPORTED.glob('*'))
editor.server.stop()
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]

pytestmark = pytest.mark.group_editor  # runs in the [editor] dependency group


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_the_policy_card_writes_the_network_preset_and_train_settings(tmp_path):
    """The policy card's network row: policy.py from a preset (kept when hand edited), and train.yaml's layers."""
    project = tmp_path / 'goal'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
import numpy as np
import shared.presets as presets
from shared.assembly import frames as F
from shared.assembly.editing import training_settings
import tools.web_editor as W

project = Path({str(project)!r})
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
try:
    context = editor.panel_context()
    network = context['network']
    assert network['state'] == 'handwritten', network
    assert context['components'][0]['model'] == '.policy:Policy'  # the layer's own class, chosen in its card
    assert [item['label'] for item in context['models']] == ['Policy']  # what policy.py offers (decode_action is not one)
    assert [item['name'] for item in network['presets']] == ['mlp'] and not network['layered']
    assert network['training']['hidden_dims'] == [128, 128], network['training']
    # The project's own policy.py is not replaced without confirming.
    editor.outliner_post('policy_preset', {{'name': 'mlp'}})
    assert presets.state(editor.policy_file()) == 'handwritten'
    editor.outliner_post('policy_preset', {{'name': 'mlp', 'force': True}})
    assert presets.state(editor.policy_file()) == 'generated'
    described = presets.describe(editor.policy_file())
    assert described['parameters'] == {{'scale': 0.25}} and described['slots'] == {{}}, described
    # The decode holds Go2's standing pose (the controllers take absolute targets), taken from the asset's defaults.
    assert "'robot': (0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1, 1, -1.5, -1.5, -1.5, -1.5)" in editor.policy_file().read_text()
    network = editor.panel_context()['network']
    assert network['preset']['name'] == 'mlp' and network['preset']['label'] == '标准网络'
    # Its declared parameter writes policy.py again (still as generated).
    editor.outliner_post('policy_preset', {{'name': 'mlp', 'parameters': {{'scale': 0.5}}}})
    assert 'SCALE = 0.5' in editor.policy_file().read_text()
    # Regenerating policy.py re-reads the scene; a pending train.yaml value survives that reload.
    editor.outliner_post('train_setting', {{'name': 'hidden_dims', 'value': '256, 64'}})
    editor.outliner_post('policy_preset', {{'name': 'mlp', 'parameters': {{'scale': 0.4}}}})
    assert 'SCALE = 0.4' in editor.policy_file().read_text()
    assert editor.pending['training'] == {{'hidden_dims': [256, 64]}}, editor.pending['training']
    # A hand edit afterwards is kept: the preset does not write over it.
    policy = editor.policy_file()
    policy.write_text(policy.read_text().replace('SCALE = 0.4', 'SCALE = 0.6'))
    editor.outliner_post('policy_preset', {{'name': 'mlp', 'parameters': {{'scale': 0.5}}}})
    assert presets.state(policy) == 'edited' and 'SCALE = 0.6' in policy.read_text()
    # train.yaml actor.model: pending until 保存, then written where the model reads it.
    editor.outliner_post('train_setting', {{'name': 'action_std', 'value': 0.5}})
    assert editor.ui_state()['dirty'] is True and (project / 'train.yaml').read_text().count('hidden_dims: [128, 128]') == 1
    editor.save()
    recipe = (project / 'train.yaml').read_text()
    assert 'hidden_dims: [256, 64]' in recipe and 'action_std: 0.5' in recipe
    assert 'obs_dim: null' in recipe and 'training algorithm: state_ppo' in recipe  # other lines untouched
    assert training_settings({str(scene)!r}) == {{'hidden_dims': [256, 64], 'action_std': 0.5}}
    # Unsaved edits do not hold the preset back, and survive it: the robot moved, a train.yaml value pending.
    node = editor.info['world/robot']['node']
    node.local = F.transform((1.5, 0.5, 0.05), np.eye(3))
    editor.outliner_post('train_setting', {{'name': 'hidden_dims', 'value': '64, 64'}})
    on_disk = Path({str(scene)!r}).read_text()
    assert editor.apply_policy_preset('mlp', True)['written'] is True
    assert Path({str(scene)!r}).read_text() == on_disk  # nothing saved behind the user's back
    assert editor.ui_state()['dirty'] is True and editor.pending['training'] == {{'hidden_dims': [64, 64]}}
    assert np.allclose(editor.info['world/robot']['node'].local[:3, 3], (1.5, 0.5, 0.05))
    editor.save()
    assert '1.5' in Path({str(scene)!r}).read_text() and 'hidden_dims: [64, 64]' in (project / 'train.yaml').read_text()
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_every_layer_picks_its_model_from_policy_py(tmp_path):
    """A fixed layer is a model too: each layer card lists policy.py's classes and writes the chosen one."""
    project = tmp_path / 'layered'
    shutil.copytree(ROOT / 'projects/planner_executor', project,
                    ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
import yaml
import tools.web_editor as W

project = Path({str(project)!r})
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
try:
    # What policy.py defines, as the layer cards offer it (the policy's own entry points are not models).
    models = editor.policy_models()
    assert [item['label'] for item in models] == ['Planner', 'Executor'], models
    context = editor.panel_context()
    assert context['models'] == models
    roles = {{item['role']: item['model'] for item in context['components']}}
    assert roles == {{'planner': '.policy:Planner', 'executor': '.policy:Executor'}}, roles
    # Each card lists only what its layer can run: the trained executor not the planner (it returns a dict), the
    # fixed planner not the executor (built without config/actions); choosing one anyway is refused, with why.
    cards = {{item['role']: [model['label'] for model in item['models']] for item in context['components']}}
    assert cards == {{'planner': ['Planner'], 'executor': ['Executor']}}, cards
    for role, value, why in (('executor', '.policy:Planner', '返回字典'), ('planner', '.policy:Executor', 'config')):
        try:
            editor.set_component.__wrapped__(editor, role, 'model', value)
        except ValueError as error:
            assert why in str(error), error
        else:
            raise AssertionError(f'{{role}} accepted {{value}}')
    # A fixed layer switches its own model to another it can run; the change is pending until 保存.
    editor.add_policy_model.__wrapped__(editor, 'planner', 'PlanB')
    editor.outliner_post('component', {{'role': 'planner', 'field': 'model', 'value': '.policy:Planner'}})
    editor.outliner_post('component', {{'role': 'planner', 'field': 'model', 'value': '.policy:PlanB'}})
    roles = {{item['role']: item['model'] for item in editor.panel_context()['components']}}
    assert roles['planner'] == '.policy:PlanB', roles
    assert editor.ui_state()['dirty'] is True
    editor.save()
    data = yaml.safe_load(Path({str(scene)!r}).read_text())
    assert data['policy']['layers']['planner']['model'] == '.policy:PlanB'
    assert data['policy']['layers']['executor']['model'] == '.policy:Executor'  # the other layer kept its own
    # A class policy.py does not have is refused, not written.
    try:
        editor.set_component.__wrapped__(editor, 'planner', 'model', '.policy:Missing')
    except ValueError as error:
        assert '没有' in str(error)
    else:
        raise AssertionError('a missing class was accepted')
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_a_layer_gets_a_new_model_class_and_a_preset_marker_can_be_dropped(tmp_path):
    """The + in the network row writes a starting class into policy.py; a generated file's marker can be removed."""
    project = tmp_path / 'goal'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
import yaml
import shared.presets as presets
import tools.web_editor as W

project = Path({str(project)!r})
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
try:
    added = editor.outliner_post('policy_model_new', {{'role': 'policy', 'name': 'PolicyNet', 'template': 'mlp'}})
    text = editor.policy_file().read_text()
    assert 'class PolicyNet(' in text, text[-600:]
    assert text.count('from torch import nn') == 1, text[:600]
    assert text.count('from shared.policy import ObsNet') == 1, text[-900:]
    assert 'self.net = ObsNet(PolicyObs, config.hidden_dims, actions)' in text and 'def value(self, obs)' in text
    assert text.count('PolicyObs, Targets') == 1 and 'from .observation import PolicyObs' not in text  # imported once
    models = [item['label'] for item in editor.policy_models()]
    assert models == ['Policy', 'PolicyNet'], models
    assert editor.panel_context()['components'][0]['model'] == '.policy:PolicyNet'  # the layer now uses it
    editor.save()
    data = yaml.safe_load(Path({str(scene)!r}).read_text())
    assert data['policy']['layers']['policy']['model'] == '.policy:PolicyNet'
    # The same name again does not write a second class: the layer just uses the one already there.
    again = editor.add_policy_model.__wrapped__(editor, 'policy', 'PolicyNet', 'mlp')
    assert again['created'] is False
    text = editor.policy_file().read_text()
    assert text.count('class PolicyNet(') == 1, text[-600:]
    # A different name is a second class; what policy.py already imports is not imported twice.
    editor.outliner_post('policy_model_new', {{'role': 'policy', 'name': 'PolicyNet2', 'template': 'mlp'}})
    text = editor.policy_file().read_text()
    assert 'class PolicyNet2(' in text and text.count('from shared.policy import ObsNet') == 1, text[-600:]
    # A name that is not a class name is refused before anything is written.
    try:
        editor.add_policy_model.__wrapped__(editor, 'policy', '2bad name', 'mlp')
    except ValueError as error:
        assert '类名' in str(error)
    else:
        raise AssertionError('a bad class name was accepted')
    # A preset replaces the whole file: a layer that ran a class it no longer writes is pointed back at its own.
    editor.save()  # (the preset waits until nothing is unsaved)
    editor.outliner_post('policy_preset', {{'name': 'mlp', 'force': True}})
    assert editor.pending['components']['policy']['model'] == '.policy:Policy', editor.pending['components']  # reset
    editor.save()
    data = yaml.safe_load(Path({str(scene)!r}).read_text())
    assert data['policy']['layers']['policy']['model'] == '.policy:Policy'
    assert presets.state(editor.policy_file()) == 'generated'
    editor.load()
    body = editor.policy_file().read_text()
    editor.outliner_post('policy_preset_drop', {{}})
    after = editor.policy_file().read_text()
    assert presets.state(editor.policy_file()) == 'handwritten' and 'SCALE' in after
    assert after == body.split('\\n', 3)[3]  # only the three marker lines went
    assert 'def decode_action' in after
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_the_new_network_dialog_templates(tmp_path):
    """The + asks for a name and a template; 'through' writes a dict of what the layer reads, and bad input writes nothing."""
    project = tmp_path / 'layered'
    shutil.copytree(ROOT / 'projects/planner_executor', project,
                    ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
import tools.web_editor as W

project = Path({str(project)!r})
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
try:
    assert list(W.MODEL_TEMPLATES) == ['mlp', 'through']
    assert all(len(item) == 2 for item in W.MODEL_TEMPLATES.values())  # (label, what it writes)
    # A fixed layer passed through as a dict of what it reads.
    made = editor.add_policy_model.__wrapped__(editor, 'planner', 'PlanPass')  # the layer decides: a fixed one hands on
    assert made['created'] is True
    editor.save()  # the class is written to the code draft; saving writes the project
    body = (project / 'policy.py').read_text().split('class PlanPass', 1)[1]
    assert 'return {{' in body and "'position': obs.destination.position" in body, body[:400]
    assert editor.panel_context()['components'][0]['model'] == '.policy:PlanPass'
    # The executor reads obs.planner.goal / heading, which PlanPass does not return: said now, not at the first step.
    said = ' '.join(message['text'] for message in list(editor.messages))
    assert 'obs.planner.goal' in said and 'obs.planner.heading' in said, said[-600:]
    from shared.assembly.layers import layer_name_errors
    assert layer_name_errors({{'layers': {{'planner': {{'model': '.policy:Planner'}},
                                           'executor': {{'model': '.policy:Executor'}}}}}}, project) == []
    written = (project / 'policy.py').read_text()
    # A bad name, or a template that is not one of the two, changes nothing.
    for bad, template in (('2bad', None), ('ok name', None), ('Ok', 'nope'), ('Ok', 'mlp')):  # mlp: not on a fixed layer
        try:
            editor.add_policy_model.__wrapped__(editor, 'planner', bad, template)
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted {{bad!r}} / {{template!r}}')
    assert (project / 'policy.py').read_text() == written
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_task_card_combines_conditions_and_writes_task_py(tmp_path):
    """The task card: one or more conditions, each a subject (an entity or a joint, picked or dragged in) and the state
    it should reach; task.py is written once every condition is complete, and not over a hand edit."""
    project, arms = tmp_path / 'task', tmp_path / 'arms'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    shutil.copytree(ROOT / 'projects/piper_pick', arms, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    # A scene without task.py and without the target point: the card has to make one.
    (project / 'task.py').unlink()
    text = scene.read_text()
    scene.write_text(text[:text.index('- name: destination\n')] + text[text.index('policy:\n'):])
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
import shared.presets as presets
import tools.web_editor as W

project = Path({str(project)!r})
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
task_py = editor.task_file()
try:
    task = editor.ui_inspector()['scene']['task']
    assert task['state'] == 'missing' and len(task['conditions']) == 1 and not task['ready']
    assert task['conditions'][0]['subject']['value'] == '' and task['conditions'][0]['name'] == ''
    # What a condition can be about, grouped as the scene tree shows it: each thing, a robot's joints under it.
    groups = task['groups']
    assert {{group['key']: group['readings'] for group in groups}}['entity:robot'] == ['position', 'orientation']
    joints = {{joint['key'] for group in groups for joint in group['joints']}}
    assert len(joints) == 12 and all(key.startswith('joint:robot:') for key in joints)
    # A joint can only reach an angle; the robot itself can reach a point or a region, or be oriented.
    joint = next(item for item in groups if item['key'] == 'entity:robot')['joints'][3]
    assert joint['key'] == 'joint:robot:' + joint['label']  # by name, as task.py names it
    editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'subject': joint['key']}})
    assert [item[0] for item in editor.ui_scene()['task']['conditions'][0]['states']] == ['joint_angle']
    written = editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'name': 'joint_angle'}})
    assert written['written'] is True and f"JointAt(Joint('robot', '{{joint['label']}}'), angle=0.8" in task_py.read_text()
    editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'subject': 'entity:robot'}})  # the state no longer fits
    row = editor.ui_scene()['task']['conditions'][0]
    assert row['name'] == '' and [item[0] for item in row['states']] == ['facing', 'inside_region', 'orientation', 'reach_point']
    # A second condition: reach a point that does not exist yet -- nothing written until + makes it.
    editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'name': 'orientation'}})
    editor.outliner_post('task', {{'op': 'add'}})
    said = editor.outliner_post('task', {{'op': 'edit', 'index': 1, 'subject': 'world/robot', 'name': 'reach_point'}})
    assert said == {{'written': False}}, said
    assert [item['name'] for item in presets.describe(task_py)['conditions']] == ['orientation']  # as before
    editor.add_task_entity.__wrapped__(editor, 1, 'target')
    described = presets.describe(task_py)
    assert [item['name'] for item in described['conditions']] == ['orientation', 'reach_point']
    assert described['conditions'][1]['slots'] == {{'subject': 'entity:robot', 'target': 'destination'}}
    assert "Aligned('robot', 'up', within=0.3) & Near('robot', 'destination', within=0.25)," in task_py.read_text()
    # The bridge between them: 或, then 然后 (a sequence), back to 且; 全程 has no order, so 然后 is not offered there.
    editor.outliner_post('task', {{'op': 'link', 'index': 0, 'value': 'or'}})
    assert "Aligned('robot', 'up', within=0.3) | Near('robot', 'destination', within=0.25)," in task_py.read_text()
    editor.outliner_post('task', {{'op': 'link', 'index': 0, 'value': 'then'}})
    assert 'Then(' in task_py.read_text() and editor.ui_scene()['task']['links'] == ['then']
    editor.outliner_post('task', {{'op': 'task', 'parameters': {{'mode': 'keep'}}}})
    task = editor.ui_scene()['task']
    assert task['links'] == ['and'] and [key for key, _ in task['link_options']] == ['and', 'or']
    editor.outliner_post('task', {{'op': 'task', 'parameters': {{'mode': 'reach'}}}})
    # A threshold and the hold time write task.py again; removing a condition leaves the other.
    editor.outliner_post('task', {{'op': 'edit', 'index': 1, 'parameters': {{'within': 0.4}}}})
    editor.outliner_post('task', {{'op': 'task', 'parameters': {{'hold': 1.5, 'mode': 'keep'}}}})
    assert "'destination', within=0.4)" in task_py.read_text() and 'hold=1.5,' in task_py.read_text()
    assert "mode='keep'," in task_py.read_text() and editor.ui_scene()['task']['mode'] == 'keep'
    editor.outliner_post('task', {{'op': 'remove', 'index': 0}})
    assert [item['name'] for item in presets.describe(task_py)['conditions']] == ['reach_point']
    assert "Near('robot', 'destination', within=0.4)," in task_py.read_text()
    # The reward card: the condition's term (an ordinary catalog entry), an added one, a weight, an argument.
    card = editor.ui_scene()['task']['reward']
    assert [term['kind'] for term in card['terms']] == ['distance'] and 'terms=' not in task_py.read_text()
    assert {{item['kind']: item['category'] for item in card['offered']}}['action'] == '机器人'
    assert 'destination' in [key for key, _ in card['choices']['target']]
    editor.outliner_post('task', {{'op': 'reward', 'add': 'action'}})
    editor.outliner_post('task', {{'op': 'reward', 'index': 0, 'weight': 6}})
    text = task_py.read_text()
    assert "terms=[6 * Closeness(Distance('robot', 'destination'), half=0.5), -0.01 * ActionChange()]," in text, text
    editor.outliner_post('task', {{'op': 'reward', 'remove': 0}})
    assert 'terms=[-0.01 * ActionChange()],' in task_py.read_text()
    assert [term['kind'] for term in editor.ui_scene()['task']['reward']['terms']] == ['action']
    editor.outliner_post('task', {{'op': 'reward', 'failure': -3}})
    assert 'on_failure=-3,' in task_py.read_text()
    # 达成 pays a success bonus once (success ends the episode); the card shows it and writes it when changed.
    assert editor.ui_scene()['task']['reward']['success'] is None  # 全程: no bonus, holding is the point
    editor.outliner_post('task', {{'op': 'task', 'parameters': {{'mode': 'reach'}}}})
    assert editor.ui_scene()['task']['reward']['success'] == {{'value': 100.0}}
    editor.outliner_post('task', {{'op': 'reward', 'success': 50}})
    assert 'on_success=50,' in task_py.read_text() and editor.ui_scene()['task']['reward']['success'] == {{'value': 50.0}}
    # A number changed in task.py is what the card shows; a form it cannot read is shown read-only, not written over.
    task_py.write_text(task_py.read_text().replace('within=0.4', 'within=0.6'))
    assert editor.ui_scene()['task']['conditions'][0]['parameters'][0]['value'] == 0.6
    task_py.write_text(task_py.read_text().replace('-0.01 * ActionChange()', 'my_term()'))
    task = editor.ui_scene()['task']
    assert task['state'] == 'readonly' and 'my_term()' in task['reason'] and not task['ready'], task
    # Without 用任务卡重写 an edit does not write over it; after it (confirmed on the page) the card's task replaces
    # the file once complete, the old one kept as task.py.bak.
    refused = editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'subject': 'entity:robot', 'name': 'reach_point'}})
    assert refused['written'] is False and refused['state'] == 'readonly', refused
    taken = editor.outliner_post('task', {{'op': 'start'}})  # the refused choices are complete: written now
    assert taken['written'] and 'my_term()' in (editor.source_directory() / 'task.py.bak').read_text(), taken
    # A new project's stub (evaluate returning {{}}) is the card's to write: no confirmation, no .bak.
    task_py.write_text('def evaluate(obs):' + chr(10) + '    return {{}}' + chr(10))
    (editor.source_directory() / 'task.py.bak').unlink()
    assert editor.ui_scene()['task']['state'] == 'empty'
    fresh = editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'subject': 'entity:robot', 'name': 'reach_point'}})
    assert fresh['written'] and not (editor.source_directory() / 'task.py.bak').exists(), fresh
finally:
    editor.server.stop()


# A coordinate-measuring frame is a subject of its own (a point); a joint row dragged from the tree is one too.
editor = W.Editor({str(arms / 'scene.yaml')!r}, port=0, native_preview=False)
try:
    assert editor.ui_scene()['task']['state'] == 'readonly'  # piper_pick's own task.py
    editor.outliner_post('task', {{'op': 'start'}})
    groups = editor.ui_scene()['task']['groups']
    assert {{group['key']: group['readings'] for group in groups}}['frame:tcp_frame'] == ['position']
    # The arm is bolted down: its tcp is offered as a subject, and a new target goes within its reach.
    arm = next(group for group in groups if group['key'] == 'entity:piper')
    assert arm['fixed'] and [point['key'] for point in arm['points']] == ['point:piper:tcp'], arm
    tcp = editor._task_point('point:piper:tcp')
    target = editor._task_default_position(subject='point:piper:tcp')
    assert tcp is not None and sum((a - b) ** 2 for a, b in zip(target, tcp)) ** .5 < 0.35, (tcp, target)
    joint = editor.driven_joint_rows('world/piper')[1]
    editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'subject': 'world/piper#' + joint['name']}})
    assert editor.ui_scene()['task']['conditions'][0]['subject']['value'] == f"joint:piper:{{joint['name']}}"
    editor.outliner_post('task', {{'op': 'edit', 'index': 0, 'subject': 'world/tcp_frame'}})
    row = editor.ui_scene()['task']['conditions'][0]
    assert row['subject']['value'] == 'frame:tcp_frame' and [item[0] for item in row['states']] == ['inside_region',
                                                                                                     'reach_point']
    # The panel carries the task and policy with an object selected too (its own tab).
    editor.select.__wrapped__(editor, ('entity', 'world/cube'))
    panel = editor.ui_inspector()
    assert panel['owner'] == 'entity:world/cube' and 'task' in panel['scene']
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_the_training_page_sets_the_recipe_and_domain_randomization(tmp_path):
    """The 训练 tab: a starting point fills the run's numbers, the numbers themselves are train.yaml's, and the
    randomization table becomes init_params.randomization -- all written on 保存."""
    project = tmp_path / 'goal'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    scene = project / 'scene.yaml'
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
import tools.web_editor as W

project = Path({str(project)!r})
editor = W.Editor({str(scene)!r}, port=0, native_preview=False)
try:
    page = editor.ui_get('training', {{}})
    values = {{field['name']: field['value'] for field in page['fields']}}
    assert values['max_epochs'] == 1500 and values['total_num_envs'] == 64, values
    assert page['tier'] == 'custom' and [tier['name'] for tier in page['tiers']] == ['quick', 'standard', 'long', 'custom']
    assert {{entity['key']: entity['robot'] for entity in page['entities']}} == {{'robot': True}}
    # A starting point fills the numbers (pending until 保存); one number away from it reads 自定义.
    page = editor.outliner_post('training', {{'op': 'tier', 'name': 'quick'}})
    numbers = {{field['name']: field['value'] for field in page['fields']}}
    assert (numbers['total_num_envs'], numbers['max_epochs'], numbers['save_interval']) == (64, 40, 20)
    assert page['tier'] == 'quick' and page['dirty'] and editor.ui_state()['dirty']
    page = editor.outliner_post('training', {{'op': 'set', 'name': 'max_epochs', 'value': 30}})  # quick has 40
    assert page['tier'] == 'custom' and {{field['name']: field['value'] for field in page['fields']}}['max_epochs'] == 30
    # The randomization table: a row per property of an entity, its arguments editable, added and removed.
    page = editor.outliner_post('training', {{'op': 'add', 'kind': 'mass', 'entity': 'robot'}})
    assert page['randomization'] == [
        {{'kind': 'mass', 'entity': 'robot', 'args': {{'operation': 'scale', 'range': [0.8, 1.2]}}}}]
    page = editor.outliner_post('training', {{'op': 'arg', 'index': 0, 'arg': 'range', 'value': [0.9, 1.1]}})
    page = editor.outliner_post('training', {{'op': 'choice', 'index': 0, 'arg': 'operation', 'value': 'abs'}})
    assert page['randomization'][0]['args'] == {{'operation': 'abs', 'range': [0.9, 1.1]}}
    page = editor.outliner_post('training', {{'op': 'entity', 'index': 0, 'entity': 'ground'}})
    assert page['randomization'][0]['entity'] == 'ground'
    page = editor.outliner_post('training', {{'op': 'add', 'kind': 'actuator', 'entity': 'robot'}})
    page = editor.outliner_post('training', {{'op': 'add', 'kind': 'noise', 'entity': 'robot'}})
    page = editor.outliner_post('training', {{'op': 'number', 'index': 2, 'arg': 'white', 'value': [0.002]}})
    assert [row['kind'] for row in page['randomization']] == ['mass', 'actuator', 'noise']
    assert page['randomization'][2]['args']['white'] == 0.002
    try:  # a robot's gains are not a box's
        editor.outliner_post('training', {{'op': 'add', 'kind': 'latency', 'entity': 'ground'}})
        raise AssertionError('latency on a non-robot was written')
    except ValueError as error:
        assert 'driven by the policy' in str(error), error
    # 保存 writes both into train.yaml; the page then reads them back as they are.
    recipe = project / 'train.yaml'
    editor.save()
    text = recipe.read_text()
    assert 'max_epochs: 30' in text and 'total_num_envs: 64' in text
    block = text[text.index('      randomization:'):text.index('  # evaluate')]
    assert [line.strip() for line in block.splitlines()] == [
        'randomization:', 'ground:', 'mass:', 'abs: [0.9, 1.1]',
        'robot:', 'actuator:', 'stiffness: [0.5, 1]', 'damping: [0.5, 1.5]',
        'observation_noise:', 'position:', 'bias: 0.003', 'drift: 0.004', 'drift_time: 2.0', 'white: 0.002'], block
    page = editor.ui_get('training', {{}})
    assert [(row['kind'], row['entity']) for row in page['randomization']] == [
        ('mass', 'ground'), ('actuator', 'robot'), ('noise', 'robot')]
    assert page['tier'] == 'custom' and not page['dirty'] and not editor.ui_state()['dirty']
    # Removing the rows takes the block out of train.yaml again.
    for index in (2, 1, 0):
        editor.outliner_post('training', {{'op': 'remove', 'index': index}})
    editor.save()
    assert 'randomization' not in recipe.read_text()
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_scale_handles_resize_an_abstract_area(tmp_path):
    """An abstract rectangle or box has no scale parameter: the scale handles change its size instead."""
    project = tmp_path / 'area'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.web_editor as W

editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
try:
    editor.select.__wrapped__(editor, ('entity', 'world/arena'))
    assert editor.scale_value('world/arena') == [6.0, 6.0, 1.0]
    editor._ui_gizmo_scale({{'phase': 'start', 'factors': [1, 1, 1]}})
    editor._ui_gizmo_scale({{'factors': [0.5, 2, 3]}})  # each axis on its own; a rectangle has no height
    editor._ui_gizmo_scale({{'phase': 'end'}})
    assert editor.abstract_geometry('world/arena') == ('rectangle', [3.0, 12.0])
    editor.save()
    assert '- 3.0' in (editor.target.read_text().split('name: arena')[1].split('- name:')[0])
    editor.select.__wrapped__(editor, ('entity', 'world/destination'))  # a point has no size
    assert editor.scale_value('world/destination') is None
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(find_spec('viser') is None, reason='viser (web editor) not installed')
def test_a_click_without_moving_moves_nothing(tmp_path):
    """Pressing and releasing in place -- on the selected object or on a gizmo handle -- leaves it where it is, even
    with snapping on (which sets a moved object down on the surface under it)."""
    project = tmp_path / 'pick'
    shutil.copytree(ROOT / 'projects/piper_pick', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from types import SimpleNamespace
import numpy as np
import tools.web_editor as W

editor = W.Editor({str(project / 'scene.yaml')!r}, port=0, native_preview=False)
try:
    editor.snap = True
    owner = ('entity', 'world/cube')
    editor.select.__wrapped__(editor, owner)
    node = editor._node_of(owner)
    node.local = node.local.copy()
    node.local[2, 3] += 0.3  # in the air: a settle would bring it down
    before = node.world().copy()
    editor._place_gizmo()
    # A gizmo handle pressed and released where it is.
    editor._gizmo_moved(SimpleNamespace(phase='start'))
    editor._gizmo_moved(SimpleNamespace(phase='end'))
    assert np.allclose(node.world(), before), (node.world()[:3, 3], before[:3, 3])
    # A real level move with the gizmo still moves it, and on release it is set down under snapping.
    editor._gizmo_moved(SimpleNamespace(phase='start'))
    editor.gizmo.position = tuple(np.asarray(editor.gizmo.position) + np.array([0.0, 0.2, 0.0]))
    editor._gizmo_moved(SimpleNamespace(phase='update'))
    editor._gizmo_moved(SimpleNamespace(phase='end'))
    assert abs(node.world()[1, 3] - before[1, 3] - 0.2) < 1e-6 and node.world()[2, 3] < before[2, 3] - 0.1
finally:
    editor.server.stop()
print('OK')
'''
    result = subprocess.run([str(EDITOR_PYTHON), '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
