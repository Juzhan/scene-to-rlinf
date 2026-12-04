"""Isaac Lab 3 (Newton / OvPhysX) backend: static rules that hold without the SDK."""
from pathlib import Path
import subprocess
import sys
import pytest
from shared.assembly.backend_scene import prepare
from shared.backends.isaaclab3.frames import wxyz, xyzw
from shared.backends.isaaclab3.scene import validate

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / 'projects/dual_backend_scene/scene.yaml'


def test_shared_layout_without_sdk_imports():
    reports = [prepare(SCENE, backend)[3] for backend in ('isaaclab3', 'mjlab')]
    assert reports[0]['entities'] == reports[1]['entities']
    subprocess.run([sys.executable, '-c',
        "from shared.assembly.backend_scene import prepare; import sys; "
        f"prepare({str(SCENE)!r}, 'isaaclab3'); "
        "assert not {'isaaclab','isaaclab_newton','warp','torch'} & sys.modules.keys()"],
        cwd=ROOT, check=True)


def test_quaternion_boundary():
    assert xyzw((1., 2., 3., 4.)) == (2., 3., 4., 1.)
    assert wxyz(xyzw((1., 2., 3., 4.))) == (1., 2., 3., 4.)


def test_unimplemented_features_fail_before_simulator():
    settings, world, _, _ = prepare(SCENE, 'isaaclab3')
    validate(world, settings)
    with pytest.raises(NotImplementedError, match='unknown_option'):
        validate(world, {**settings, 'unknown_option': {}})
    with pytest.raises(ValueError, match='contact material entity: pad'):
        validate(world, {**settings, 'world': {'contact_materials': {'pad': {}}}})
    validate(world, {**settings, 'world': {'contact_materials': {'robot': {
        'static_friction': .8, 'dynamic_friction': .6, 'restitution': 0.}}}})
    for newton in ({'dt': .01}, {'solver': []}, []):
        with pytest.raises(ValueError, match='simulation.newton'):
            validate(world, {**settings, 'simulation': {'newton': newton}})
    validate(world, {**settings, 'simulation': {'newton': {'num_substeps': 1, 'solver': {'njmax': 600}}}})


def test_an_attachment_without_a_child_body_uses_the_only_body():
    """A scene written before the editor asked for the child body (body '') must still resolve: a single rigid
    body is that object's root. A multi-body child that names none is refused with the candidates."""
    from shared.backends.isaaclab3.scene import _attached_child

    paths = {'world/bat': '{ENV_REGEX_NS}/bat'}
    one = lambda entity: {'body_01_obj_00': 'Geometry/body_01_obj_00'}
    assert _attached_child(paths, {'entity': 'world/bat', 'body': ''}, one) == '/bat/Geometry/body_01_obj_00'
    two = lambda entity: {'base': '', 'lid': 'Geometry/lid'}
    with pytest.raises(ValueError, match='name the body to attach'):
        _attached_child(paths, {'entity': 'world/bat', 'body': ''}, two)


def test_an_attached_child_is_placed_on_the_parent_link_not_its_base():
    """Isaac Lab 3's live articulation is not an instance of the ``isaaclab.assets.Articulation`` factory: the reset
    must still read the parent's link (the scene's articulation registry), or the paddle lands above the arm's base
    and the weld drags the arm there on the first step."""
    import torch
    from types import SimpleNamespace

    from shared.backends.isaaclab3.scene import reset_connections

    class Proxy:
        def __init__(self, value):
            self.torch = value

    class Arm:  # stands in for isaaclab_newton's Articulation (not an isaaclab.assets.Articulation instance)
        body_names = ['base_link', 'link6']
        data = SimpleNamespace(root_link_pose_w=Proxy(torch.tensor([[0., 0., 0., 0., 0., 0., 1.]])),
                               body_link_pose_w=Proxy(torch.tensor([[[0., 0., 0., 0., 0., 0., 1.],
                                                                     [.3, 0., .5, 0., 0., 0., 1.]]])))

    written = {}

    class Paddle:
        def write_root_pose_to_sim_index(self, root_pose, env_ids):
            written['pose'] = root_pose

        def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
            written['velocity'] = root_velocity

    assets = {'arm': Arm(), 'paddle': Paddle()}
    scene = type('Scene', (), {'articulations': {'arm': assets['arm']}, 'env_origins': torch.zeros((1, 3)),
                               'update': lambda self, dt: None, '__getitem__': lambda self, key: assets[key]})()
    env = SimpleNamespace(scene=scene, sim=SimpleNamespace(forward=lambda: None), device='cpu', num_envs=1)
    joint = {'name': 'paddle_attachment', 'parent': {'entity': 'world/arm', 'body': 'link6'},
             'child': {'entity': 'world/paddle', 'body': 'body'},
             'parent_pose': {'position': [0., 0., .2], 'orientation': [1., 0., 0., 0.]},
             'child_pose': {'position': [0., 0., 0.], 'orientation': [1., 0., 0., 0.]}}
    reset_connections(env, torch.tensor([0]), joints=[joint], keys={'world/arm': 'arm', 'world/paddle': 'paddle'})
    assert torch.allclose(written['pose'][0, :3], torch.tensor([.3, 0., .7]))  # link6 + offset, not base + offset


def test_newton_overrides_use_the_native_preset():
    pytest.importorskip('isaaclab_newton')
    from shared.backends.isaaclab3.environment import physics_config
    physics = physics_config({'newton': {'num_substeps': 1, 'solver': {'njmax': 600}}})
    assert physics.num_substeps == 1 and physics.solver_cfg.njmax == 600
    with pytest.raises(ValueError, match='unknown'):
        physics_config({'newton': {'solver': {'not_a_field': 1}}})


def test_ovphysx_uses_the_native_preset_and_physx_block():
    pytest.importorskip('isaaclab_ov')
    from shared.backends.isaaclab3.environment import physics_config
    physics = physics_config({'physx': {'gpu_max_rigid_patch_count': 327680}, 'newton': {'num_substeps': 1}}, 'ovphysx')
    assert type(physics).__name__ == 'OvPhysxCfg' and physics.gpu_max_rigid_patch_count == 327680
    with pytest.raises(NotImplementedError, match='bounce_threshold_velocity'):
        physics_config({'physx': {'bounce_threshold_velocity': .01}}, 'ovphysx')
    with pytest.raises(ValueError, match='physics'):
        physics_config({}, 'physx')



def test_renderer_is_newton_or_ovrtx_without_sdk():
    from shared.backends.isaaclab3.environment import renderer_name
    assert renderer_name({}) == 'newton' and renderer_name({'renderer': 'ovrtx'}) == 'ovrtx'
    with pytest.raises(ValueError, match='renderer'):
        renderer_name({'renderer': 'kit'})

def test_marker_axes_become_rotations_of_z_prototypes():
    # Lab 3's Newton markers ignore CylinderCfg/ConeCfg.axis, so each axis is a rotation of local Z.
    import numpy as np
    from shared.backends.isaaclab3.abstract_terms import _AXIS_ROTATIONS

    def rotate(quaternion, vector):
        x, y, z, w = quaternion
        q = np.array([x, y, z])
        return vector + 2 * np.cross(q, np.cross(q, vector) + w * vector)
    for axis, expected in (('X', (1, 0, 0)), ('Y', (0, 1, 0)), ('Z', (0, 0, 1))):
        assert np.allclose(rotate(_AXIS_ROTATIONS[axis], np.array([0., 0., 1.])), expected)


def _with_scanner(tmp_path, **scanner):
    import yaml
    settings = yaml.safe_load(SCENE.read_text())
    settings['entities'].append({'name': 'height_scanner', 'kind': 'sensor', 'factory': 'height_scanner',
                                 'parameters': {'pattern': {'resolution': .1, 'size': [1.6, 1.0]}}, **scanner})
    path = tmp_path / 'scene.yaml'
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    return path


def test_height_scanner_targets_global_or_per_environment_meshes(tmp_path):
    """Exactly the global shapes: Newton's own global-world query. A per-environment target (a scanned map is one per
    environment): the targeted caster, which passes through the shapes that are not targets."""
    from shared.backends.isaaclab3.ray_caster import target_patterns
    from shared.backends.isaaclab3.scene import ray_targets
    mount = {'entity': 'world/robot', 'body': 'base'}
    settings, world, _, _ = prepare(_with_scanner(tmp_path, mount=mount, meshes=['world/ground']), 'isaaclab3')
    validate(world, settings)
    assert ray_targets(world, 'world/height_scanner', world.index()['world/height_scanner'][0]) == (['/World/ground'], True)
    settings, world, _, _ = prepare(_with_scanner(tmp_path, mount=mount, meshes=['world/ground', 'world/steps/first']),
                                    'isaaclab3')
    validate(world, settings)
    paths, global_only = ray_targets(world, 'world/height_scanner', world.index()['world/height_scanner'][0])
    assert not global_only and '/World/ground' in paths and any('{ENV_REGEX_NS}' in path for path in paths), paths
    patterns = target_patterns(['{ENV_REGEX_NS}/map'])
    assert patterns[0].match('/World/envs/env_12/map/collision_3') and not patterns[0].match('/World/envs/env_1/mapper')
    for scanner, error, match in (({'mount': mount, 'meshes': []}, ValueError, 'meshes'),
                                  ({'mount': mount, 'meshes': ['world/height_scanner']}, ValueError, 'no collision'),
                                  ({'meshes': ['world/ground']}, ValueError, 'mount')):
        with pytest.raises(error, match=match):
            settings, world, _, _ = prepare(_with_scanner(tmp_path, **scanner), 'isaaclab3')
            validate(world, settings)


def test_actuators_skip_joints_that_follow_another():
    """A coupled follower is moved by its linkage: an implicit PD group must not command it, and a pattern
    that only matches followers drops its group."""
    from shared.backends.isaaclab3.assets import _pd_actuators
    joints = ['drive_joint', 'left_finger_joint', 'right_finger_joint']
    groups = _pd_actuators('gripper.usd', {'.*': {'stiffness': 100., 'damping': 10.}}, joints,
                           {'left_finger_joint', 'right_finger_joint'})
    assert list(groups) == ['drive_0'] and groups['drive_0'].joint_names_expr == ['drive_joint']
    assert _pd_actuators('gripper.usd', {'.*': {'stiffness': 1.}}, ['left_finger_joint'],
                         {'left_finger_joint'}) == {}
    with pytest.raises(ValueError, match='matches no movable joint'):
        _pd_actuators('gripper.usd', {'wrist_.*': {'stiffness': 1.}}, joints, set())


def test_an_unreadable_usd_names_the_entity_and_file(tmp_path):
    """A missing or empty asset must not surface later as a mount body that the USD does not have."""
    import yaml
    from shared.backends.isaaclab3.scene import asset_bodies
    settings = yaml.safe_load(SCENE.read_text())
    robot = next(entity for entity in settings['entities'] if entity['name'] == 'robot')
    robot.update(factory='usd_object', initial_state=None,
                 parameters={'usd_path': 'projects/dual_backend_scene/assets/missing.usd'})
    robot.pop('initial_state')
    settings['entities'].append({'name': 'contacts', 'kind': 'sensor', 'factory': 'contact_sensor',
                                 'parameters': {'force_threshold': 1.},
                                 'mount': {'entity': 'world/robot', 'body': 'base'}})
    path = tmp_path / 'scene.yaml'
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    with pytest.raises(ValueError) as missing:
        asset_bodies(prepare(path, 'isaaclab3')[1])('world/robot')
    assert 'world/robot' in str(missing.value) and 'missing.usd' in str(missing.value)

    empty = tmp_path / 'empty.usda'
    empty.write_text('#usda 1.0\n')  # a valid layer with no default prim
    robot['parameters']['usd_path'] = str(empty)
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    with pytest.raises(ValueError, match='no default prim'):
        asset_bodies(prepare(path, 'isaaclab3')[1])('world/robot')


def test_only_a_camera_may_stand_fixed_in_the_world(tmp_path):
    import yaml
    settings = yaml.safe_load(SCENE.read_text())
    settings['entities'].append({'name': 'overview', 'kind': 'sensor', 'factory': 'camera',
                                 'pose': {'position': [-1., 0., 1.5], 'orientation': [1., 0., 0., 0.]}})
    path = tmp_path / 'scene.yaml'
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    validate(*reversed(prepare(path, 'isaaclab3')[:2]))
    settings['entities'][-1].update(name='contacts', factory='contact_sensor', pose=None)
    del settings['entities'][-1]['pose']
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    with pytest.raises(ValueError, match='needs a mount'):
        validate(*reversed(prepare(path, 'isaaclab3')[:2]))


def test_connections_join_per_environment_entities(tmp_path):
    import yaml
    from shared.assembly.spec import Pose
    from shared.backends.isaaclab3.scene import _relative
    settings = yaml.safe_load(SCENE.read_text())
    joint = {'name': 'mount', 'parent': {'entity': 'world/robot', 'body': 'base'},
             'child': {'entity': 'world/steps/first', 'body': ''}}
    path = tmp_path / 'scene.yaml'
    path.write_text(yaml.safe_dump({**settings, 'connections': [joint]}))
    validate(*reversed(prepare(path, 'isaaclab3')[:2]))
    path.write_text(yaml.safe_dump({**settings, 'connections': [{**joint, 'parent': {'entity': 'world/ground'}}]}))
    with pytest.raises(ValueError, match='per-environment'):
        validate(*reversed(prepare(path, 'isaaclab3')[:2]))
    # Weld pose: the child root in the parent body frame.
    relative = _relative(Pose((1., 0., 0.), (0., 0., 0., 1.)), Pose((0., 0., .5)))
    assert relative.position == pytest.approx((1., 0., -.5)) and relative.orientation == (0., 0., 0., 1.)


def test_camera_shares_the_portable_signature_without_sdk():
    from inspect import signature
    from shared.assembly.assets import check_parameters
    from shared.backends.isaaclab3 import assets
    from shared.backends.mjlab import assets as mjlab
    assert signature(assets.camera) == signature(mjlab.camera) and 'camera' in assets.SENSORS
    with pytest.raises(ValueError, match='data_types'):
        check_parameters(assets.camera, {'data_types': ['thermal']})


def test_xform_colliders_move_onto_their_geometry():
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdPhysics
    from shared.backends.isaaclab3.spawners import gprim_colliders
    stage = Usd.Stage.CreateInMemory()
    # Isaac Sim's URDF importer layout: an instanceable `collisions` holding a collider Xform.
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, '/robot/link').GetPrim())
    collisions = UsdGeom.Xform.Define(stage, '/robot/link/collisions').GetPrim()
    holder = UsdGeom.Xform.Define(stage, '/robot/link/collisions/node').GetPrim()
    UsdPhysics.CollisionAPI.Apply(holder)
    UsdPhysics.MeshCollisionAPI.Apply(holder).CreateApproximationAttr('convexHull')
    UsdGeom.Mesh.Define(stage, '/robot/link/collisions/node/mesh')
    collisions.SetInstanceable(True)
    gprim_colliders(stage, '/robot')
    mesh = stage.GetPrimAtPath('/robot/link/collisions/node/mesh')
    assert not collisions.IsInstanceable() and not holder.HasAPI(UsdPhysics.CollisionAPI)
    assert mesh.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() == 'convexHull'

def test_the_preview_draws_through_the_camera_renderer_when_a_map_is_gaussians(tmp_path):
    import json
    from types import SimpleNamespace
    from shared.backends.isaaclab3.gaussians import has_splats
    asset = tmp_path / 'map'
    (asset / 'usd').mkdir(parents=True)
    (asset / 'usd' / 'map.usdc').write_bytes(b'')
    def scene(format, visible=True):
        (asset / 'IMPORT.json').write_text(json.dumps({'kind': 'map', 'format': format}))
        node = SimpleNamespace(parameters={'usd_path': str(asset / 'usd' / 'map.usdc')}, visible=visible)
        return SimpleNamespace(index=lambda: {'world/map': (node, None)})
    assert has_splats(scene('gaussian'))
    assert not has_splats(scene('points')) and not has_splats(scene('gaussian', visible=False))


pytestmark = pytest.mark.group_isaaclab3  # runs in the [isaaclab3] dependency group
