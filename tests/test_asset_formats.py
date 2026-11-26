import json
from pathlib import Path
import subprocess

import pytest

pytest.importorskip('mujoco')
pytest.importorskip('pxr')

from shared.asset_formats import (_footprint_boxes, compare, environment_layer, joint_order_problems,
                                  mjcf_joint_order, physx_stage,
                                  recorded_joint_order, source_problems, upstream_files, urdf_to_mjcf,
                                  usd_body_structure, usd_capsules_into_mjcf, usd_frames_into_mjcf, usd_joint_order,
                                  url_dependencies, vendor, vendor_url)
from shared.assembly.joint_order import canonical_joints

INERTIAL = '<inertial><origin xyz="{com}"/><mass value="{mass}"/><inertia ixx="0.01" iyy="0.02" izz="0.03" ixy="0" ixz="0" iyz="0"/></inertial>'


def write_urdf(directory, com='0 0 0.1', mass=1.0, rpy='1.5707963 0 0', visual_rpy='0 0 0', joint='revolute'):
    (directory / 'part.obj').write_text(
        'mtllib part.mtl\nv 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\n'
        'usemtl red\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n')
    (directory / 'part.mtl').write_text('newmtl red\nKd 0.9 0.1 0.1\n')
    path = directory / 'robot.urdf'
    path.write_text(f'''<robot name="robot">
  <link name="base">{INERTIAL.format(com='0 0 0', mass=2.0)}
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <link name="arm">{INERTIAL.format(com=com, mass=mass)}
    <visual><origin rpy="{visual_rpy}"/><geometry><mesh filename="part.obj"/></geometry></visual>
    <collision><geometry><mesh filename="part.obj"/></geometry></collision></link>
  <joint name="hinge" type="{joint}"><parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.2" rpy="{rpy}"/><axis xyz="0 0 1"/>
    <limit {'' if joint == 'continuous' else 'lower="-1" upper="1" '}effort="1" velocity="1"/></joint>
</robot>''')
    return path


def write_usd(path, com=(0.0, 0.0, 0.1), mass=1.0, limited=True):
    """The write_urdf robot: a box collider on base, a mesh collider on arm."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, '/robot')
    for name, translate, rotate, body_mass, centre in (
            ('base', (0, 0, 0), Gf.Quatf(1), 2.0, (0, 0, 0)),
            ('arm', (0, 0, 0.2), Gf.Quatf(0.7071068, 0.7071068, 0, 0), mass, com)):
        xform = UsdGeom.Xform.Define(stage, f'/robot/{name}')
        xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
        xform.AddOrientOp().Set(rotate)
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        api = UsdPhysics.MassAPI.Apply(xform.GetPrim())
        api.CreateMassAttr(body_mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*centre))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01, 0.02, 0.03))
        api.CreatePrincipalAxesAttr(Gf.Quatf(1))
        if name == 'base':
            UsdGeom.Cube.Define(stage, '/robot/base/collider').CreateSizeAttr(0.1)
        else:
            mesh = UsdGeom.Mesh.Define(stage, '/robot/arm/collider')  # part.obj
            mesh.CreatePointsAttr([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)])
            mesh.CreateFaceVertexCountsAttr([3] * 4)
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3])
        UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f'/robot/{name}/collider'))
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/robot/hinge')
    joint.CreateBody0Rel().SetTargets(['/robot/base'])
    joint.CreateBody1Rel().SetTargets(['/robot/arm'])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.2))
    joint.CreateLocalRot0Attr(Gf.Quatf(0.7071068, 0.7071068, 0, 0))
    joint.CreateAxisAttr('Z')
    if limited:
        joint.CreateLowerLimitAttr(-57.29578)
        joint.CreateUpperLimitAttr(57.29578)
    stage.Save()
    return path


def test_urdf_to_mjcf_keeps_body_and_colours_collision_geometry(tmp_path):
    import mujoco
    mjcf, step = urdf_to_mjcf(write_urdf(tmp_path), tmp_path / 'mjcf', 'robot')
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    arm = model.body('arm').id
    geoms = [index for index in range(model.ngeom) if model.geom_bodyid[index] == arm]
    assert step['visuals_replaced_by_collision_geometry'] == ['arm']
    assert step['visuals_kept'] == {} and step['meshes_simplified'] == {}
    assert len(geoms) == 1 and model.geom_rgba[geoms[0]] == pytest.approx([0.9, 0.1, 0.1, 1.0])
    assert sorted(path.name for path in (tmp_path / 'mjcf/assets').iterdir()) == ['part.stl']
    report = compare(write_usd(tmp_path / 'robot.usda'), mjcf)
    assert report['aligned'], report['mismatches']


def test_urdf_to_mjcf_keeps_visual_that_collision_geometry_misplaces(tmp_path):
    import mujoco
    mjcf, step = urdf_to_mjcf(write_urdf(tmp_path, visual_rpy='0 0 1.5707963'), tmp_path / 'mjcf', 'robot')
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    geoms = [index for index in range(model.ngeom) if model.geom_bodyid[index] == model.body('arm').id]
    assert step['visuals_replaced_by_collision_geometry'] == [] and step['visuals_kept'] == {'arm': 0.1}
    visual = [index for index in geoms if not model.geom_contype[index]]
    collision = [index for index in geoms if model.geom_contype[index]]
    assert len(visual) == len(collision) == 1
    assert model.geom_group[visual[0]] < 3
    assert model.geom_rgba[visual[0]] == pytest.approx([0.9, 0.1, 0.1, 1.0])
    assert model.geom_group[collision[0]] == 3


def test_meshes_over_the_face_limit_are_reduced(tmp_path, monkeypatch):
    import trimesh
    import shared.asset_formats as formats
    monkeypatch.setattr(formats, 'MESH_FACE_LIMIT', 500)
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.05)
    sphere.export(tmp_path / 'ball.stl')
    reduced = formats.write_mesh(tmp_path / 'ball.stl', tmp_path / 'out.stl')
    mesh = trimesh.load(tmp_path / 'out.stl', force='mesh')
    assert reduced[0] == len(sphere.faces) and reduced[1] == len(mesh.faces) <= 500
    assert mesh.bounds == pytest.approx(sphere.bounds, abs=2 * reduced[2])


def test_compare_reports_misplaced_centre_of_mass(tmp_path):
    mjcf, _ = urdf_to_mjcf(write_urdf(tmp_path, com='0 0.01 0.1'), tmp_path / 'mjcf', 'robot')
    report = compare(write_usd(tmp_path / 'robot.usda'), mjcf)
    assert not report['aligned']
    assert [item['item'] for item in report['mismatches']] == ['body arm centre of mass']


def test_massless_body_without_colliders_counts_with_the_physx_default_mass(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    mjcf, _ = urdf_to_mjcf(write_urdf(tmp_path), tmp_path / 'mjcf', 'robot')
    usd = write_usd(tmp_path / 'robot.usda')
    stage = Usd.Stage.Open(str(usd))
    world = UsdGeom.Xform.Define(stage, '/robot/world').GetPrim()  # an exported URDF's empty root link
    UsdPhysics.RigidBodyAPI.Apply(world)
    UsdPhysics.MassAPI.Apply(world).CreateMassAttr(0.0)
    UsdPhysics.MassAPI(stage.GetPrimAtPath('/robot/arm')).GetMassAttr().Clear()
    stage.Save()
    report = compare(usd, mjcf)
    assert [item['item'] for item in report['mismatches']] == [
        'body world (USD only): no mass and no colliders, PhysX assigns 1.0 kg']
    assert report['masses_from_colliders'] == ['arm']  # derived by each engine, listed rather than compared
    UsdPhysics.MassAPI(world).GetMassAttr().Set(0.001)
    stage.Save()
    assert compare(usd, mjcf)['aligned']


def test_turned_body_frame_is_restored_without_moving_geometry(tmp_path):
    import mujoco
    # The arm link frame is turned by pi about its z axis; COM, inertia and axis are symmetric to it.
    mjcf, _ = urdf_to_mjcf(write_urdf(tmp_path, rpy='-1.5707963 0 3.1415927'), tmp_path / 'mjcf', 'robot')
    usd = write_usd(tmp_path / 'robot.usda')
    report = compare(usd, mjcf)
    assert [item['item'] for item in report['mismatches']] == ['body arm frame orientation']

    def geometry(path):
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        data.qpos[:] = 0.3
        mujoco.mj_kinematics(model, data)
        return data.geom_xpos.copy(), data.geom_xmat.copy()

    before = geometry(mjcf)
    assert usd_frames_into_mjcf(mjcf, usd) == ['arm']
    assert compare(usd, mjcf)['aligned']
    for old, new in zip(before, geometry(mjcf)):
        assert new == pytest.approx(old, abs=1e-6)


def test_continuous_joints_align_without_limits(tmp_path):
    mjcf, _ = urdf_to_mjcf(write_urdf(tmp_path, joint='continuous'), tmp_path / 'mjcf', 'robot')
    assert compare(write_usd(tmp_path / 'robot.usda', limited=False), mjcf)['aligned']
    report = compare(write_usd(tmp_path / 'limited.usda'), mjcf)
    assert [item['kind'] for item in report['mismatches']] == ['type/limit']


def test_capsule_colliders_dropped_by_urdf_come_from_usd(tmp_path):
    import mujoco
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    mjcf, _ = urdf_to_mjcf(write_urdf(tmp_path, visual_rpy='0 0 1.5707963'), tmp_path / 'mjcf', 'robot')
    usd = write_usd(tmp_path / 'robot.usda')
    stage = Usd.Stage.Open(str(usd))
    capsule = UsdGeom.Capsule.Define(stage, '/robot/arm/wheel')
    capsule.AddTranslateOp().Set(Gf.Vec3d(0.01, 0.02, 0.05))
    capsule.AddScaleOp().Set(Gf.Vec3f(2, 1, 1))
    capsule.CreateAxisAttr('X')
    capsule.CreateRadiusAttr(0.03)
    capsule.CreateHeightAttr(0.1)
    UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
    stage.Save()
    report = compare(usd, mjcf)
    assert [(item['item'], item['usd'], item['mjcf']) for item in report['mismatches']] == [
        ('body arm colliders', {'capsule': 1, 'mesh': 1}, {'mesh': 1})]

    assert usd_capsules_into_mjcf(mjcf, usd) == {'arm': 1}
    assert compare(usd, mjcf)['aligned']
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    index = next(i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE)
    world = UsdGeom.XformCache().GetLocalToWorldTransform(capsule.GetPrim())
    assert data.geom_xpos[index] == pytest.approx(list(world.ExtractTranslation()), abs=1e-6)
    axis = world.RemoveScaleShear().TransformDir(Gf.Vec3d(1, 0, 0))
    assert data.geom_xmat[index].reshape(3, 3)[:, 2] == pytest.approx(list(axis), abs=1e-6)
    assert model.geom_size[index][:2] == pytest.approx([0.03, 0.1])  # radius; half length scaled by 2
    assert model.geom_group[index] == 3  # hidden like the arm's other collider: its visual mesh is kept


def test_fixed_joint_child_takes_the_pose_physx_simulates(tmp_path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    path = tmp_path / 'feet.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, '/robot')
    for name, z in (('shank', 0.), ('foot', -.3), ('loose', -.6), ('hinged', -.9)):
        body = UsdGeom.Xform.Define(stage, f'/robot/{name}')
        body.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    turns = {'foot': .0012, 'loose': .1, 'hinged': .0012}  # rad about x; authored on the child only
    for child, turn in turns.items():
        UsdGeom.Xformable(stage.GetPrimAtPath(f'/robot/{child}')).AddRotateXOp().Set(turn * 180 / 3.141592653589793)
        joint = (UsdPhysics.RevoluteJoint if child == 'hinged' else UsdPhysics.FixedJoint).Define(
            stage, f'/robot/{child}_joint')
        joint.CreateBody0Rel().SetTargets(['/robot/shank'])
        joint.CreateBody1Rel().SetTargets([f'/robot/{child}'])
        z = {'foot': -.3, 'loose': -.6, 'hinged': -.9}[child]
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, z))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    stage.Save()
    before = path.read_text()
    stage, moved = physx_stage(path)
    assert list(moved) == ['foot'] and abs(moved['foot']['angle'] - .0012) < 1e-6
    cache = UsdGeom.XformCache()
    foot = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/robot/foot'))
    assert Gf.IsClose(foot, Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, -.3)), 1e-6)
    # Gaps too large to be rounding, and any joint angle, stay as authored; the file is unchanged.
    for name in ('loose', 'hinged'):
        assert not Gf.IsClose(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f'/robot/{name}')),
                              Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, {'loose': -.6, 'hinged': -.9}[name])), 1e-6)
    assert path.read_text() == before


def drive(path, stiffness):
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(path))
    api = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath('/robot/hinge'), 'angular')
    api.CreateTypeAttr('force')
    api.CreateStiffnessAttr(stiffness)
    api.CreateDampingAttr(0.1)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/robot'))
    stage.SetDefaultPrim(stage.GetPrimAtPath('/robot'))
    stage.Save()
    return path


def test_mjlab_usd_robot_uses_cached_conversion_and_usd_drives(tmp_path, monkeypatch):
    pytest.importorskip('mjlab')
    import math
    from mjlab.scene import Scene, SceneCfg
    import shared.asset_formats as formats
    from shared.backends.mjlab.assets import usd_robot
    monkeypatch.setattr(formats, 'ROOT', tmp_path)
    source = drive(write_usd(tmp_path / 'robot.usda'), 2.0)
    model = Scene(SceneCfg(num_envs=1, entities={'robot': usd_robot(source)}), device='cpu').compile()
    assert model.nu == 1 and model.actuator_gainprm[0, 0] == pytest.approx(2.0 * 180 / math.pi)
    cached = list((tmp_path / '.cache/asset_mjcf').iterdir())
    assert len(cached) == 1 and json.loads((cached[0] / 'ASSET.json').read_text())['alignment']['aligned']
    assert formats.mjcf_for(source) == cached[0] / 'mjcf/robot.xml'


def test_recorded_conversion_is_reused_until_source_changes(tmp_path, monkeypatch):
    import shared.asset_formats as formats
    monkeypatch.setattr(formats, 'ROOT', tmp_path)
    source = drive(write_usd(tmp_path / 'robot.usda'), 2.0)
    record = formats.convert(source, tmp_path, forms=('mjcf',))
    assert record['alignment']['aligned']
    assert formats.mjcf_for(source) == tmp_path / 'mjcf/robot.xml'
    drive(source, 3.0)
    with pytest.raises(ValueError, match='changed after'):
        formats.mjcf_for(source)


def test_mjlab_usd_object_takes_inertia_from_collision_geometry(tmp_path, monkeypatch):
    pytest.importorskip('mjlab')
    from pxr import Usd, UsdGeom, UsdPhysics
    from mjlab.scene import Scene, SceneCfg
    import shared.asset_formats as formats
    from shared.backends.mjlab.assets import usd_object
    monkeypatch.setattr(formats, 'ROOT', tmp_path)
    stage = Usd.Stage.CreateNew(str(tmp_path / 'cube.usda'))
    root = UsdGeom.Xform.Define(stage, '/cube')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.2)
    cube = UsdGeom.Cube.Define(stage, '/cube/geometry')
    cube.CreateSizeAttr(0.06)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.Save()
    static = Scene(SceneCfg(num_envs=1, entities={'cube': usd_object(tmp_path / 'cube.usda')}), device='cpu').compile()
    free = Scene(SceneCfg(num_envs=1, entities={'cube': usd_object(tmp_path / 'cube.usda', mass=0.5)}),
                 device='cpu').compile()
    assert static.nq == 0 and static.body_inertia[-1] == pytest.approx([0.2 * 0.06 ** 2 / 6] * 3)
    assert free.nq == 7 and free.body_mass[-1] == pytest.approx(0.5)
    assert free.body_inertia[-1] == pytest.approx([0.5 * 0.06 ** 2 / 6] * 3)
    with pytest.raises(NotImplementedError, match='scale'):
        usd_object(tmp_path / 'cube.usda', scale=2.0)


def test_vendored_urdf_keeps_repository_paths_and_resolves_its_package(tmp_path):
    repository = tmp_path / 'upstream'
    package = repository / 'src/arm_description'
    (package / 'urdf').mkdir(parents=True)
    (package / 'meshes').mkdir()
    write_urdf(package / 'meshes').rename(package / 'urdf/robot.urdf')
    urdf = package / 'urdf/robot.urdf'
    urdf.write_text(urdf.read_text().replace('"part.obj"', '"package://arm_description/meshes/part.obj"'))
    (package / 'package.xml').write_text('<package><name>arm_description</name><license>MIT</license></package>')
    (repository / 'LICENSE').write_text('MIT')
    (repository / 'README.md').write_text('not loaded by the model')
    git = ['git', '-C', str(repository), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run(['git', 'init', '-q', str(repository)], check=True)
    subprocess.run([*git, 'remote', 'add', 'origin', 'https://mirror.example/https://github.com/org/arm.git'], check=True)
    subprocess.run([*git, 'add', '.'], check=True)
    subprocess.run([*git, 'commit', '-qm', 'arm'], check=True)

    record, copied, unresolved = vendor(urdf, tmp_path / 'asset')
    assert record['repository'] == 'https://github.com/org/arm' and unresolved == []
    assert sorted(record['sha256']) == ['LICENSE', 'src/arm_description/meshes/part.mtl',
                                        'src/arm_description/meshes/part.obj', 'src/arm_description/package.xml',
                                        'src/arm_description/urdf/robot.urdf']
    packages = {}
    upstream_files((tmp_path / 'asset/source/src/arm_description/urdf/robot.urdf').resolve(), packages)
    assert packages == {'arm_description': (tmp_path / 'asset/source/src/arm_description').resolve()}
    assert source_problems(tmp_path / 'asset') == []
    (tmp_path / 'asset/source/src/arm_description/meshes/part.mtl').write_text('edited')
    assert source_problems(tmp_path / 'asset') == ['changed source/src/arm_description/meshes/part.mtl']

    (package / 'meshes/part.obj').write_text('uncommitted')
    with pytest.raises(SystemExit, match='Uncommitted upstream changes'):
        vendor(urdf, tmp_path / 'other')


def test_vendored_mjcf_follows_includes_and_compiler_directories(tmp_path):
    repository = tmp_path / 'upstream'
    model = repository / 'robots/arm'
    (model / 'assets').mkdir(parents=True)
    (model / 'assets/part.obj').write_text('v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n')
    (model / 'assets/grid.png').write_bytes(b'png')
    (model / 'scene.xml').write_text('<mujoco><compiler meshdir="assets" texturedir="assets"/>'
                                     '<include file="arm.xml"/></mujoco>')
    (model / 'arm.xml').write_text('<mujoco><asset><mesh file="part.obj"/><texture name="grid" type="2d" file="grid.png"/>'
                                   '</asset></mujoco>')
    (model / 'LICENSE').write_text('Apache-2.0')
    (model / 'unused.obj').write_text('not loaded')
    (repository / 'LICENSE').write_text('MIT')
    git = ['git', '-C', str(repository), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run(['git', 'init', '-q', str(repository)], check=True)
    subprocess.run([*git, 'remote', 'add', 'origin', 'https://github.com/org/models.git'], check=True)
    subprocess.run([*git, 'add', '.'], check=True)
    subprocess.run([*git, 'commit', '-qm', 'arm'], check=True)

    record, copied, unresolved = vendor(model / 'scene.xml', tmp_path / 'asset')
    assert record['repository'] == 'https://github.com/org/models' and unresolved == []
    assert sorted(record['sha256']) == ['LICENSE', 'robots/arm/LICENSE', 'robots/arm/arm.xml',
                                        'robots/arm/assets/grid.png', 'robots/arm/assets/part.obj',
                                        'robots/arm/scene.xml']
    assert source_problems(tmp_path / 'asset') == []


def test_url_vendor_downloads_references_below_base(tmp_path):
    from pxr import Sdf

    server = tmp_path / 'server'
    root = server / 'Assets/Isaac/5.1'
    (root / 'Robots/Arm/Props').mkdir(parents=True)
    (root / 'Materials').mkdir()
    (root / 'Materials/paint.mdl').write_text('mdl 1.4;\nexport material paint() = '
                                              'material(texture: texture_2d("./textures/paint_<UDIM>.png"));\n')
    (root / 'Materials/textures').mkdir()
    (root / 'Materials/textures/paint_1001.png').write_bytes(b'png')
    payload = Sdf.Layer.CreateNew(str(root / 'Robots/Arm/Props/instanceable_meshes.usd'))
    payload.Save()
    layer = Sdf.Layer.CreateNew(str(root / 'Robots/Arm/arm.usd'))
    prim = Sdf.CreatePrimInLayer(layer, '/Arm')
    prim.specifier = Sdf.SpecifierDef
    prim.referenceList.Prepend(Sdf.Reference('./Props/instanceable_meshes.usd'))
    shader = Sdf.CreatePrimInLayer(layer, '/Arm/Paint')
    shader.specifier = Sdf.SpecifierDef
    for name, asset in (('custom', '../../Materials/paint.mdl'), ('builtin', 'OmniPBR.mdl')):
        attribute = Sdf.AttributeSpec(shader, f'info:{name}:sourceAsset', Sdf.ValueTypeNames.Asset)
        attribute.default = Sdf.AssetPath(asset)
    layer.Save()

    base = root.as_uri()
    record, model, unresolved = vendor_url(f'{base}/Robots/Arm/arm.usd', tmp_path / 'asset', base=base)
    assert record['url'] == base and unresolved == ['OmniPBR.mdl']
    assert sorted(record['sha256']) == ['Materials/paint.mdl', 'Materials/textures/paint_1001.png',
                                        'Robots/Arm/Props/instanceable_meshes.usd', 'Robots/Arm/arm.usd']
    assert (tmp_path / 'asset/source/Robots/Arm/arm.usd').is_file()
    assert json.loads((tmp_path / 'asset/source/SOURCE.json').read_text()) == record
    assert source_problems(tmp_path / 'asset') == []


def write_legs(directory):
    """Two two-joint legs: PhysX lists joints by depth (hips, then knees), MuJoCo leg by leg."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(str(directory / 'legs.usda'))
    UsdGeom.Xform.Define(stage, '/robot')
    for body in ('base', 'B_upper', 'B_lower', 'A_upper', 'A_lower'):  # authored out of name order
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f'/robot/{body}').GetPrim())
    for leg in 'BA':
        for name, parent, child in ((f'{leg}_hip', 'base', f'{leg}_upper'), (f'{leg}_knee', f'{leg}_upper', f'{leg}_lower')):
            joint = UsdPhysics.RevoluteJoint.Define(stage, f'/robot/{name}')
            joint.CreateBody0Rel().SetTargets([f'/robot/{parent}'])
            joint.CreateBody1Rel().SetTargets([f'/robot/{child}'])
    stage.Save()
    legs = ''.join(f'''<body name="{leg}_upper"><joint name="{leg}_hip"/><geom size=".01"/>
      <body name="{leg}_lower"><joint name="{leg}_knee"/><geom size=".01"/></body></body>''' for leg in 'AB')
    (directory / 'legs.xml').write_text(f'<mujoco><worldbody><body name="base"><geom size=".1"/>{legs}</body></worldbody></mujoco>')
    return directory / 'legs.usda', directory / 'legs.xml'


def test_joint_order_is_physx_breadth_first_and_checked_against_every_format(tmp_path):
    usd, mjcf = write_legs(tmp_path)
    order = ['A_hip', 'B_hip', 'A_knee', 'B_knee']
    assert usd_joint_order(usd) == order
    assert mjcf_joint_order(mjcf) == ['A_hip', 'A_knee', 'B_hip', 'B_knee']
    record = {'source': str(usd), 'formats': {'usd': str(usd), 'mjcf': str(mjcf)}, 'joint_order': order}
    assert joint_order_problems(record) == []
    assert joint_order_problems({**record, 'joint_order': order[:3]}) == [
        "usd joints differ from joint_order: missing [], not listed ['B_knee']",
        "mjcf joints differ from joint_order: missing [], not listed ['B_knee']"]
    assert joint_order_problems({**record, 'joint_order': None}) and not joint_order_problems(
        {'source': str(usd), 'formats': {}})
    (tmp_path / 'ASSET.json').write_text(json.dumps(record))
    assert recorded_joint_order(mjcf) == tuple(order) and recorded_joint_order(tmp_path / 'other.xml') is None
    (tmp_path / 'ASSET.json').write_text(json.dumps({key: value for key, value in record.items() if key != 'joint_order'}))
    with pytest.raises(ValueError, match='no joint_order'):
        recorded_joint_order(usd)


def test_canonical_joints_reorders_only_when_the_engine_order_differs():
    native = ('A_hip', 'A_knee', 'B_hip', 'B_knee')
    assert canonical_joints(native, None, 'robot') == (native, None)
    assert canonical_joints(native, native, 'robot') == (native, None)
    assert canonical_joints(native, ('A_hip', 'B_hip', 'A_knee', 'B_knee'), 'robot') == (
        ('A_hip', 'B_hip', 'A_knee', 'B_knee'), [0, 2, 1, 3])
    with pytest.raises(ValueError, match='differ from the asset joint_order'):
        canonical_joints(native, ('A_hip', 'B_hip', 'A_knee'), 'robot')


def test_environment_layer_makes_a_static_newton_loadable_scene(tmp_path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(str(tmp_path / 'scene.usda'))
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/Root')
    stage.SetDefaultPrim(root.GetPrim())
    floor = UsdGeom.Mesh.Define(stage, '/Root/floor')
    floor.CreatePointsAttr([(0, 0, 0), (100, 0, 0), (0, 100, 0)])
    floor.CreateFaceVertexCountsAttr([3])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    group = UsdGeom.Mesh.Define(stage, '/Root/wall')  # empty Mesh holding the collider for its child
    UsdPhysics.CollisionAPI.Apply(group.GetPrim())
    UsdGeom.Xformable(group).AddScaleOp().Set(Gf.Vec3f(-1.0))
    part = UsdGeom.Mesh.Define(stage, '/Root/wall/part')
    part.CreatePointsAttr([(0, 0, 0), (0, 10, 0), (0, 0, 10)])
    part.CreateFaceVertexCountsAttr([3])
    part.CreateFaceVertexIndicesAttr([0, 1, 2])
    crate = UsdGeom.Xform.Define(stage, '/Root/crate')
    UsdPhysics.RigidBodyAPI.Apply(crate.GetPrim())
    UsdGeom.Xform.Define(stage, '/Root/props/lost').GetPrim().GetReferences().AddReference('./missing.usd')
    stage.Save()

    report = environment_layer(tmp_path / 'scene.usda', tmp_path / 'usd/scene.usda')
    assert report['deactivated_missing'] == ['/Root/props']
    out = Usd.Stage.Open(str(tmp_path / 'usd/scene.usda'))
    assert not out.GetCompositionErrors()
    assert out.GetPrimAtPath('/Root/wall').GetTypeName() == 'Xform'
    assert out.GetPrimAtPath('/Root/wall/part').HasAPI(UsdPhysics.CollisionAPI)
    assert report['unmirrored_meshes'] == ['/Root/wall/part'] and report['removed_bodies'] == 1
    world = UsdGeom.XformCache().GetLocalToWorldTransform(out.GetPrimAtPath('/Root/wall/part'))
    assert world.ExtractRotationMatrix().GetDeterminant() > 0
    corner = world.Transform(Gf.Vec3d(*UsdGeom.Mesh(out.GetPrimAtPath('/Root/wall/part')).GetPointsAttr().Get()[1]))
    assert Gf.IsClose(corner, Gf.Vec3d(0, -0.1, 0), 1e-6)  # the mirrored surface stays where it was, in metres
    assert report['colliders'] == 2 and usd_body_structure(tmp_path / 'usd/scene.usda') == 'static'


def test_mdl_dependencies_include_relative_modules(tmp_path):
    material = tmp_path / 'road.mdl'
    material.write_text('import ::base::*;\nimport .::SimPBR_Core::*;\nimport ..::lib::Noise::fbm;\n'
                        'using .::OmniUe4Base import *;\ncolor: texture_2d("./tex/road.png")\n')
    assert url_dependencies(material) == ['./tex/road.png', './SimPBR_Core.mdl', '../lib/Noise.mdl',
                                          './OmniUe4Base.mdl']


def test_footprint_boxes_fill_a_turned_hollow_building_in_its_own_frame():
    import numpy as np
    corners = np.array([(0, 0), (6, 0), (6, 4), (0, 4)], float)
    walls = []
    for a, b in zip(corners, np.roll(corners, -1, 0)):
        low_a, low_b, high_a = (*a, 0.0), (*b, 0.0), (*a, 3.0)
        walls += [(low_a, low_b, high_a), (low_b, (*b, 3.0), high_a)]
    yaw = np.radians(30)
    turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    boxes, found, bottom, top = _footprint_boxes(np.array(walls) @ turn.T + (10, 20, 1))
    assert len(boxes) == 1 and np.isclose(found, yaw) and (bottom, top) == (1, 4)
    x, y, size_x, size_y = boxes[0]
    centre = turn[:2, :2] @ (3, 2) + (10, 20)
    assert np.allclose((x, y), centre, atol=0.2) and abs(size_x - 6) < 0.21 and abs(size_y - 4) < 0.21


def test_environment_layer_substitutes_a_missing_vendored_file(tmp_path):
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    (tmp_path / 'source').mkdir()
    (tmp_path / 'source/SOURCE.json').write_text('{}')
    stage = Usd.Stage.CreateNew(str(tmp_path / 'source/scene.usda'))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Root').GetPrim())
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, '/Root/floor').GetPrim())
    oak = UsdGeom.Xform.Define(stage, '/Root/tree')
    oak.GetPrim().GetReferences().AddReference('./trees/oak.usd')
    oak.AddRotateZOp().Set(0.0)
    house = UsdGeom.Xform.Define(stage, '/Root/props/house')
    house.AddTranslateOp().Set((5.0, 0.0, 0.0))
    walls = UsdGeom.Mesh.Define(stage, '/Root/props/house/walls')
    walls.CreatePointsAttr([(0, 0, 0), (0, 1, 0), (0, 0, 1)])
    walls.CreateFaceVertexCountsAttr([3])
    walls.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.Save()
    tree = Usd.Stage.CreateNew(str(tmp_path / 'maple.usda'))
    UsdGeom.SetStageMetersPerUnit(tree, 0.01)
    tree.SetDefaultPrim(UsdGeom.Xform.Define(tree, '/Maple').GetPrim())
    UsdGeom.Cube.Define(tree, '/Maple/crown')
    tree.Save()

    report = environment_layer(tmp_path / 'source/scene.usda', tmp_path / 'usd/scene.usda',
                               {'oak.usd': tmp_path / 'maple.usda'}, ['/Root/props'])
    assert report['substituted_missing'] and not report['stubbed_missing'] and not report['deactivated_missing']
    out = Usd.Stage.Open(str(tmp_path / 'usd/scene.usda'))
    walls = out.GetPrimAtPath('/Root/props/house/walls')
    assert report['footprint_boxes'] == {'/Root/props/house': 1} and not walls.HasAPI(UsdPhysics.CollisionAPI)
    box = out.GetPrimAtPath('/Root/footprint_colliders/house')
    assert box.HasAPI(UsdPhysics.CollisionAPI) and UsdGeom.Imageable(box).ComputePurpose() == UsdGeom.Tokens.guide
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.guide]).ComputeWorldBound(box).ComputeAlignedRange()
    # the wall's cross-sections at 0.3 and 0.9 m span y 0-0.7 m on a 0.2 m grid, from its base to its top
    assert np.allclose(bound.GetMin(), (5, 0, 0)) and np.allclose(bound.GetMax(), (5.2, 0.8, 1))
    crown = out.GetPrimAtPath('/Root/tree/substitute/crown')
    assert crown.IsValid()
    scale = UsdGeom.XformCache().GetLocalToWorldTransform(crown).ExtractRotationMatrix().GetRow(0).GetLength()
    assert abs(scale - 0.01) < 1e-6
    # without the substitute, the same missing file becomes an empty stub again
    report = environment_layer(tmp_path / 'source/scene.usda', tmp_path / 'usd2/scene.usda')
    assert report['stubbed_missing'] and not report['substituted_missing']


def test_joint_springs_are_written_as_drives_with_a_target_inside_the_limits(tmp_path, monkeypatch):
    import math
    from pxr import Usd, UsdPhysics
    import shared.asset_formats as formats
    monkeypatch.setattr(formats, 'ROOT', tmp_path)
    source = write_usd(tmp_path / 'robot.usda')  # hinge limited to +-1 rad
    layer = formats.joint_spring_layer(source, {'hinge': {'stiffness': 2., 'damping': .1}})
    assert layer.parent == tmp_path / '.cache/usd_springs'
    stage = Usd.Stage.Open(str(layer))
    drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath('/robot/hinge'), 'angular')
    # UsdPhysics angular drives are per degree; Newton replaces a target outside the limits by their middle.
    assert drive.GetStiffnessAttr().Get() == pytest.approx(2 * math.pi / 180)
    assert drive.GetDampingAttr().Get() == pytest.approx(.1 * math.pi / 180)
    assert drive.GetTargetPositionAttr().Get() == 0
    assert formats.joint_spring_layer(source, {'hinge': {'stiffness': 2., 'damping': .1}}) == layer
    with pytest.raises(ValueError, match='outside the joint limits'):
        formats.joint_spring_layer(source, {'hinge': {'stiffness': 2., 'target': 1.5}})
    with pytest.raises(ValueError, match="unknown joint 'elbow'"):
        formats.joint_spring_layer(source, {'elbow': {'stiffness': 2.}})
    with pytest.raises(ValueError, match='non-negative'):
        formats.joint_spring_layer(source, {'hinge': {'stiffness': -1.}})


def test_simready_layer_puts_the_root_body_on_the_asset_origin(tmp_path):
    """Isaac Lab places the root body at the scene pose: a body 2 m up would start 2 m under the ground."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from shared.asset_formats import simready_layer, usd_bounds, usd_root_offset
    source = tmp_path / 'ladder.usda'
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/ladder').GetPrim())
    for name, translate in (('frame', (0, .2, 2.)), ('wheel', (.3, .5, .05))):
        body = UsdGeom.Xform.Define(stage, f'/ladder/{name}')
        body.AddTranslateOp().Set(Gf.Vec3d(*translate))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        cube = UsdGeom.Cube.Define(stage, f'/ladder/{name}/collider')
        cube.CreateSizeAttr(.1)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/ladder/frame'))
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/ladder/axle')
    joint.CreateBody0Rel().SetTargets(['/ladder/frame'])
    joint.CreateBody1Rel().SetTargets(['/ladder/wheel'])
    joint.CreateLocalPos0Attr(Gf.Vec3f(.3, .3, -1.95))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLowerLimitAttr(-10)
    joint.CreateUpperLimitAttr(10)
    stage.Save()
    assert usd_root_offset(source) == pytest.approx([0, .2, 2.])
    report = simready_layer(source, tmp_path / 'wrapped.usda')
    assert report['rerooted']['offset'] == pytest.approx([0, .2, 2.])
    wrapped = tmp_path / 'wrapped.usda'
    assert usd_root_offset(wrapped) is None
    assert [v for corner in usd_bounds(wrapped) for v in corner] == pytest.approx([v for c in usd_bounds(source) for v in c])
    out, cache = Usd.Stage.Open(str(wrapped)), UsdGeom.XformCache()
    # The joint frame keeps its world pose: (0.3, 0.5, 0.05), the wheel's centre.
    axle = UsdPhysics.Joint(out.GetPrimAtPath('/ladder/axle'))
    world = Gf.Matrix4d().SetTranslate(Gf.Vec3d(axle.GetLocalPos0Attr().Get())) * \
        cache.GetLocalToWorldTransform(out.GetPrimAtPath('/ladder/frame'))
    assert list(world.ExtractTranslation()) == pytest.approx([.3, .5, .05], abs=1e-6)


def test_mjcf_geom_defaults_are_written_out_for_the_isaac_importer(tmp_path):
    import mujoco
    import numpy as np
    import xml.etree.ElementTree as ElementTree
    from shared.asset_formats import mjcf_geom_defaults
    (tmp_path / 'arm.xml').write_text('''<mujoco><default><default class="arm"><joint axis="0 1 0"/>
      <default class="collision"><geom type="capsule" group="3"/><default class="tip"><geom type="cylinder"/></default></default>
      </default></default><worldbody><body name="base" childclass="arm">
        <geom class="collision" size="0.05 0.1"/><body name="link" pos="0 0 0.2"><joint name="hinge"/>
          <geom class="tip" size="0.03 0.05"/><geom type="box" size="0.01 0.01 0.01"/></body></body></worldbody></mujoco>''')
    assert mjcf_geom_defaults(tmp_path / 'arm.xml', tmp_path / 'out.xml') == 2
    types = [geom.get('type') for geom in ElementTree.parse(tmp_path / 'out.xml').getroot().find('worldbody').iter('geom')]
    assert types == ['capsule', 'cylinder', 'box']
    a, b = (mujoco.MjModel.from_xml_path(str(tmp_path / name)) for name in ('arm.xml', 'out.xml'))
    assert all(np.array_equal(getattr(a, field), getattr(b, field)) for field in ('geom_type', 'geom_size', 'geom_group'))
    (tmp_path / 'plain.xml').write_text('<mujoco><worldbody><geom type="plane" size="1 1 1"/></worldbody></mujoco>')
    assert mjcf_geom_defaults(tmp_path / 'plain.xml', tmp_path / 'none.xml') == 0 and not (tmp_path / 'none.xml').exists()


def test_an_mjcf_made_to_be_included_gets_its_geoms_masses_on_its_own(tmp_path):
    import mujoco
    from shared.asset_formats import mjcf_standalone_inertia
    # robosuite / LIBERO objects: inertiagrouprange 4 4 with every geom in group 0, masses set by the includer
    door = '''<mujoco><compiler inertiagrouprange="4 4"/><worldbody><body name="box"><geom type="box" size=".1 .1 .1" mass=".5"/>
      <body name="door" pos=".1 0 0"><joint name="hinge" axis="0 0 1"/><geom type="box" size=".01 .1 .1" mass=".2"/></body>
      </body></worldbody></mujoco>'''
    (tmp_path / 'source').mkdir()
    (tmp_path / 'source' / 'oven.xml').write_text(door)
    assert mjcf_standalone_inertia(tmp_path / 'source' / 'oven.xml', tmp_path / 'mjcf' / 'oven.xml')
    model = mujoco.MjModel.from_xml_path(str(tmp_path / 'mjcf' / 'oven.xml'))
    assert abs(model.body('door').mass[0] - .2) < 1e-9
    (tmp_path / 'plain.xml').write_text(door.replace(' inertiagrouprange="4 4"', ''))
    assert not mjcf_standalone_inertia(tmp_path / 'plain.xml', tmp_path / 'none.xml') and not (tmp_path / 'none.xml').exists()


def test_joints_that_cannot_be_at_zero_start_at_their_nearest_limit(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdPhysics
    from shared.asset_formats import usd_zero_outside_limits
    stage = Usd.Stage.CreateNew(str(tmp_path / 'leg.usda'))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/leg').GetPrim())
    for name, (low, high) in {'knee': (30., 160.), 'hip': (-30., 30.), 'calf': (-160., -30.)}.items():
        joint = UsdPhysics.RevoluteJoint.Define(stage, f'/leg/{name}')
        joint.CreateLowerLimitAttr(low)
        joint.CreateUpperLimitAttr(high)
    stage.GetRootLayer().Save()
    nearest = usd_zero_outside_limits(tmp_path / 'leg.usda')  # DeepRobotics Lite3's knees: 0.52 to 2.79 rad
    assert nearest.keys() == {'knee', 'calf'}
    assert nearest['knee'] == pytest.approx(0.5236, abs=1e-4) and nearest['calf'] == pytest.approx(-0.5236, abs=1e-4)


def test_a_coupled_joint_follows_its_leader_through_the_physx_mimic_schema(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdPhysics
    from shared.asset_formats import joint_coupling_layer
    stage = Usd.Stage.CreateNew(str(tmp_path / 'bin.usda'))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/bin').GetPrim())
    for name, axis in (('pedal', 'Y'), ('lid', 'Y'), ('drawer', 'X')):
        joint = (UsdPhysics.PrismaticJoint if name == 'drawer' else UsdPhysics.RevoluteJoint).Define(stage, f'/bin/{name}')
        joint.CreateAxisAttr(axis)
    for name, stiffness in (('pedal', 100.0), ('lid', 625.0)):  # the importer writes a drive for every joint
        UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(f'/bin/{name}'), 'angular').CreateStiffnessAttr(stiffness)
    stage.GetRootLayer().Save()
    layer = joint_coupling_layer(tmp_path / 'bin.usda', {'lid': {'leader': 'pedal', 'ratio': -6.4, 'offset': .1}})
    coupled = Usd.Stage.Open(str(layer))
    lid = coupled.GetPrimAtPath('/bin/lid')
    assert 'PhysxMimicJointAPI:rotY' in lid.GetMetadata('apiSchemas').GetAddedOrExplicitItems()  # unregistered here
    # PhysX (and Newton's import of it): lid + gearing * pedal + offset = 0
    assert lid.GetAttribute('physxMimicJoint:rotY:gearing').Get() == pytest.approx(6.4)
    assert lid.GetAttribute('physxMimicJoint:rotY:offset').Get() == pytest.approx(-.1)
    assert lid.GetRelationship('physxMimicJoint:rotY:referenceJoint').GetTargets() == ['/bin/pedal']
    # The follower takes no drive of its own (the linkage moves it); the leader keeps the one it authors.
    assert UsdPhysics.DriveAPI.Get(lid, 'angular').GetStiffnessAttr().Get() == 0.0
    pedal = coupled.GetPrimAtPath('/bin/pedal')
    assert UsdPhysics.DriveAPI.Get(pedal, 'angular').GetStiffnessAttr().Get() == 100.0
    for couplings, match in (({'lid': {'leader': 'lid'}}, 'itself'), ({'lid': {'leader': 'pedal'}, 'pedal': {'leader': 'drawer'}}, 'follows another'),
                             ({'lid': {'leader': 'door'}}, 'unknown joint')):
        with pytest.raises(ValueError, match=match):
            joint_coupling_layer(tmp_path / 'bin.usda', couplings)

pytestmark = pytest.mark.group_mjlab  # runs in the [mjlab] dependency group
