"""Scanned maps (3D Gaussian splats, point clouds): reading, alignment, collision and the USD written for them
(docs/DEMO_PLAN.md)."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pxr')

from shared import scan_map as S
from shared.asset_import import _is_scan, import_asset, library_entry


def write_gaussian_ply(path, positions, *, colours=(1.0, 0.0, -1.0), sh_rest=15, binary=True):
    """A 3DGS PLY as the trainers write it: log scales, logit opacity, w-first quaternions, f_rest per channel."""
    count = len(positions)
    names = (['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2']
             + [f'f_rest_{index}' for index in range(sh_rest * 3)]
             + ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'])
    values = {'x': positions[:, 0], 'y': positions[:, 1], 'z': positions[:, 2],
              'nx': np.zeros(count), 'ny': np.zeros(count), 'nz': np.ones(count),
              'f_dc_0': np.full(count, colours[0]), 'f_dc_1': np.full(count, colours[1]),
              'f_dc_2': np.full(count, colours[2]), 'opacity': np.full(count, 2.0),  # logit -> 0.8808
              'scale_0': np.full(count, np.log(.01)), 'scale_1': np.full(count, np.log(.02)),
              'scale_2': np.full(count, np.log(.03)),
              'rot_0': np.ones(count), 'rot_1': np.zeros(count), 'rot_2': np.zeros(count), 'rot_3': np.zeros(count)}
    for index in range(sh_rest * 3):
        values[f'f_rest_{index}'] = np.full(count, 0.01 * index)
    header = f'ply\nformat {"binary_little_endian" if binary else "ascii"} 1.0\nelement vertex {count}\n'
    header += ''.join(f'property float {name}\n' for name in names) + 'end_header\n'
    if binary:
        data = np.zeros(count, np.dtype([(name, '<f4') for name in names]))
        for name in names:
            data[name] = values[name]
        path.write_bytes(header.encode() + data.tobytes())
    else:
        with path.open('w') as stream:
            stream.write(header)
            for row in range(count):
                stream.write(' '.join(f'{values[name][row]:.6f}' for name in names) + '\n')
    return path


def write_points_ply(path, points, colours=None):
    names = ['x', 'y', 'z'] + (['red', 'green', 'blue'] if colours is not None else [])
    with path.open('w') as stream:
        stream.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\n')
        stream.write(''.join(f'property {("uchar" if name in ("red", "green", "blue") else "float")} {name}\n'
                             for name in names) + 'end_header\n')
        for index, point in enumerate(points):
            tail = '' if colours is None else ' ' + ' '.join(str(int(v)) for v in colours[index])
            stream.write('%.6f %.6f %.6f%s\n' % (*point, tail))
    return path


def write_pcd(path, points):
    with path.open('w') as stream:
        stream.write(f'# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
                     f'WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA ascii\n')
        for point in points:
            stream.write('%.6f %.6f %.6f\n' % tuple(point))
    return path


def room(points_floor=20000, ceiling=True, tilt_degrees=12.0, scale=1.0, offset=(3.0, -2.0, 1.7), seed=1):
    """A scanned room: floor 6 x 4 m, four walls, a cabinet, optionally a ceiling; tilted and moved."""
    rng = np.random.default_rng(seed)
    floor = np.c_[rng.uniform(0, 6, points_floor), rng.uniform(0, 4, points_floor), np.zeros(points_floor)]
    walls = np.concatenate([np.c_[np.zeros(2000), rng.uniform(0, 4, 2000), rng.uniform(0, 2.5, 2000)],
                            np.c_[np.full(2000, 6), rng.uniform(0, 4, 2000), rng.uniform(0, 2.5, 2000)],
                            np.c_[rng.uniform(0, 6, 2000), np.zeros(2000), rng.uniform(0, 2.5, 2000)],
                            np.c_[rng.uniform(0, 6, 2000), np.full(2000, 4), rng.uniform(0, 2.5, 2000)]])
    furniture = np.c_[rng.uniform(1, 2, 1500), rng.uniform(1, 2, 1500), rng.uniform(0, 1, 1500)]
    parts = [floor, walls, furniture]
    if ceiling:
        parts.append(np.c_[rng.uniform(0, 6, 6000), rng.uniform(0, 4, 6000), np.full(6000, 2.5)])
    cloud = np.concatenate(parts) * scale
    angle = np.radians(tilt_degrees)
    turn = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    return cloud @ turn.T + np.asarray(offset) * scale, floor * scale @ turn.T + np.asarray(offset) * scale


def test_a_gaussian_ply_is_read_in_the_units_a_usd_prim_holds(tmp_path):
    path = write_gaussian_ply(tmp_path / 'splat.ply', np.random.default_rng(0).normal(size=(50, 3)))
    assert S.scan_kind(path) == 'gaussian'
    gaussians = S.read_gaussians(path)
    assert gaussians['positions'].shape == (50, 3) and gaussians['sh'].shape == (50, 48)  # 3 coefficients * 16
    assert gaussians['degree'] == 3
    assert np.allclose(gaussians['scales'][0], [.01, .02, .03], rtol=1e-5)  # log scale undone
    assert np.allclose(gaussians['opacities'][0], 1 / (1 + np.exp(-2.0)), rtol=1e-5)  # logit undone
    assert np.allclose(gaussians['rotations'][0], [0, 0, 0, 1])  # w first on disk, (x, y, z, w) here
    assert np.allclose(gaussians['sh'][0, :3], [1.0, 0.0, -1.0])  # the degree-0 colour term
    assert np.allclose(gaussians['sh'][0, 3:6], [0.0, .15, .30])  # coefficient 1 of R, G, B: f_rest per channel
    assert np.allclose(gaussians['colours'][0], [0.5 + S.SH_C0, 0.5, 0.5 - S.SH_C0])


def test_point_clouds_are_read_with_their_colours(tmp_path):
    points = np.random.default_rng(1).uniform(size=(40, 3))
    colours = np.full((40, 3), [200, 100, 50])
    ply = write_points_ply(tmp_path / 'cloud.ply', points, colours)
    pcd = write_pcd(tmp_path / 'cloud.pcd', points)
    assert S.scan_kind(ply) == S.scan_kind(pcd) == 'pointcloud'
    assert _is_scan(ply) and _is_scan(pcd)
    read, read_colours = S.read_points(ply)
    assert np.allclose(read, points, atol=1e-5)
    assert np.allclose(read_colours[0], np.array([200, 100, 50]) / 255, atol=1e-5)
    from_pcd, _ = S.read_points(pcd)
    assert np.allclose(from_pcd, points, atol=1e-5)
    # A mesh PLY (faces) is not a scan.
    mesh = tmp_path / 'mesh.ply'
    mesh.write_bytes(b'ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n'
                     b'property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n'
                     b'0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n')
    assert S.scan_kind(mesh) == 'mesh' and not _is_scan(mesh)


def test_alignment_finds_the_floor_at_zero_and_the_room_above_it():
    cloud, floor = room()
    alignment = S.align(cloud)
    assert 11.0 < alignment['tilt'] < 13.0  # what the file's frame was off by, reported not hidden
    placed = S.apply(alignment['matrix'], cloud)
    on_floor = np.abs(placed[:, 2]) <= 0.02
    assert on_floor.mean() > 0.4  # the floor, not the ceiling, is what was levelled
    assert abs(float(np.median(placed[on_floor, 2]))) < 0.005
    assert np.mean(placed[:, 2] > -0.05) > 0.98  # everything is above the floor
    floor_placed = S.apply(alignment['matrix'], floor)
    assert np.allclose(floor_placed[:, 2], 0, atol=0.02)
    # The ceiling stayed above the floor rather than becoming it.
    assert float(np.percentile(placed[:, 2], 99.9)) > 2.0


def test_alignment_guesses_centimetres_and_can_be_told_the_up_axis():
    cloud, _ = room(points_floor=4000, ceiling=False, tilt_degrees=0.0)
    centimetres = cloud * 100.0  # a scan whose file unit is a centimetre
    assert S.align(centimetres)['scale'] == 0.01
    placed = S.apply(S.align(centimetres)['matrix'], centimetres)
    assert abs(float(np.median(placed[:4000, 2]))) < 0.004  # metres back: the floor is at 0
    # A Y-up file: the same room turned so +y is up, told so.
    y_up = np.c_[cloud[:, 0], cloud[:, 2], -cloud[:, 1]]
    alignment = S.align(y_up, up='y')
    assert alignment['tilt'] < 1.0
    assert abs(float(np.median(S.apply(alignment['matrix'], y_up)[:4000, 2]))) < 0.01


def test_a_known_up_axis_is_not_tilted_onto_a_slope_and_small_tilts_are_levelled():
    """Outdoors the largest plane is often a lawn or ramp: told the file is Z-up, only the ground's height is fitted;
    in auto a fit within a few degrees of an axis is that axis."""
    rng = np.random.default_rng(3)
    street = np.c_[rng.uniform(0, 10, 3000), rng.uniform(0, 10, 3000), np.zeros(3000)]
    lawn = np.c_[rng.uniform(10, 40, 12000), rng.uniform(0, 30, 12000), np.zeros(12000)]
    lawn[:, 2] = np.tan(np.radians(12)) * (lawn[:, 0] - 10)  # a 12-degree slope, larger than the street
    scan = np.concatenate([street, lawn])
    assert S.align(scan)['tilt'] > 10  # the slope wins a free fit
    told = S.align(scan, up='z')
    assert told['tilt'] == 0.0 and abs(float(np.median(S.apply(told['matrix'], street)[:, 2]))) < 0.05
    level = np.c_[rng.uniform(0, 6, 8000), rng.uniform(0, 4, 8000), np.zeros(8000)]
    turn = np.radians(2)
    tilted = level @ np.array([[1, 0, 0], [0, np.cos(turn), -np.sin(turn)], [0, np.sin(turn), np.cos(turn)]]).T
    assert S.align(tilted)['tilt'] == 0.0


def test_an_outdoor_scan_stored_upside_down_is_turned_over():
    """Ground dense at one end and a long thin tail (trees, sky) at the other: the tail is up, whichever sign the file's
    axis has (a splat with -Y up, as GaussGym's cute_bridge)."""
    rng = np.random.default_rng(6)
    ground = np.c_[rng.uniform(0, 20, 60000), rng.uniform(0, 20, 60000), rng.normal(0, 0.03, 60000)]
    trees = np.c_[rng.uniform(0, 20, 8000), rng.uniform(0, 20, 8000), rng.exponential(3, 8000)]
    scene = np.concatenate([ground, trees])
    stored = np.c_[scene[:, 0], -scene[:, 2], scene[:, 1]]  # file axes: up is -y
    placed = S.apply(S.align(stored)['matrix'], stored)
    assert np.median(placed[60000:, 2]) > 1.0 and abs(np.median(placed[:60000, 2])) < 0.1


def test_the_scanned_area_is_where_the_scan_is_dense_not_its_far_background():
    rng = np.random.default_rng(5)
    walked = np.c_[rng.uniform(0, 8, 40000), rng.uniform(0, 5, 40000)]
    background = rng.uniform(-80, 80, (3000, 2))  # what a splat saw from there: sparse and far
    x0, x1, y0, y1 = S.dense_extent(np.concatenate([walked, background]))
    assert -0.6 < x0 and x1 < 8.6 and -0.6 < y0 and y1 < 5.6 and x1 - x0 > 7.5


def test_heightfield_is_a_floor_with_solid_walls_and_no_holes():
    rng = np.random.default_rng(4)
    floor = np.c_[rng.uniform(0, 6, 30000), rng.uniform(0, 4, 30000), np.zeros(30000)]
    wall = np.c_[np.zeros(4000), rng.uniform(0, 4, 4000), rng.uniform(0, 2, 4000)]
    # A gap in the floor's samples: the collision must still be walkable there.
    keep = ~((floor[:, 0] > 2) & (floor[:, 0] < 2.6) & (floor[:, 1] > 1) & (floor[:, 1] < 1.6))
    field = S.heightfield(np.concatenate([floor[keep], wall]))
    assert field['faces'].shape[1] == 3 and len(field['faces']) > 100
    assert field['holes_filled'] > 0 and field['coverage'] > 0.95
    assert np.isfinite(field['vertices']).all()
    assert field['vertices'][:, 2].min() > -0.05
    assert field['vertices'][:, 2].max() <= 2.01  # nothing higher than the scan itself: filling a hole must not
    assert field['vertices'][:, 0].max() <= 6.001 and field['vertices'][:, 1].max() <= 4.001
    # The wall is a column: its top is its own height, not the floor's.
    near_wall = field['vertices'][field['vertices'][:, 0] < 0.2]
    assert float(near_wall[:, 2].max()) > 1.5
    inside = (field['vertices'][:, 0] > 3) & (field['vertices'][:, 0] < 3.6)
    assert float(field['vertices'][inside, 2].max()) < 0.05


def test_the_robot_stands_on_the_main_flat_level_near_the_middle_of_the_scan():
    rng = np.random.default_rng(6)
    ground = np.c_[rng.uniform(0, 10, 60000), rng.uniform(0, 6, 60000), np.full(60000, -1.0)]
    ground[:, 2] += rng.normal(0, .01, len(ground))
    deck = np.c_[rng.uniform(4, 6, 8000), rng.uniform(0, 6, 8000), np.zeros(8000)]  # a bridge across the middle
    floaters = np.c_[rng.uniform(0, 10, 300), rng.uniform(0, 6, 300), rng.uniform(-1.3, -0.6, 300)]
    points = np.concatenate([ground[(ground[:, 0] < 4) | (ground[:, 0] > 6)], deck, floaters])
    x, y, z = S.standing_spot(S.heightfield(points, ceiling=None))
    # the ground most of the scan walks on, beside the bridge and near the middle, not the deck at z = 0
    assert z == pytest.approx(-1.0, abs=.1) and abs(y - 3) < 1 and (3 < x < 4 or 6 < x < 7)


def test_a_ceiling_is_dropped_instead_of_turning_every_cell_into_a_column():
    cloud, _ = room(points_floor=20000, ceiling=True, tilt_degrees=0.0, offset=(0.0, 0.0, 0.0))
    field = S.heightfield(cloud)
    assert field['ceiling_dropped'] == pytest.approx(2.5, abs=0.1)  # reported, not silently ignored
    # The walkable middle of the room is the floor, not the ceiling 2.5 m up.
    middle = field['vertices'][(field['vertices'][:, 0] > 2) & (field['vertices'][:, 0] < 3)
                               & (field['vertices'][:, 1] > 1) & (field['vertices'][:, 1] < 2)]
    assert float(middle[:, 2].max()) < 0.1
    # The walls still are: a robot has to be stopped at the room's edge.
    assert float(field['vertices'][:, 2].max()) > 2.0
    # Without a ceiling nothing is dropped.
    plain, _ = room(points_floor=20000, ceiling=False, tilt_degrees=0.0, offset=(0.0, 0.0, 0.0))
    assert S.heightfield(plain)['ceiling_dropped'] is None


def test_the_collision_is_tiled_before_the_appearance(tmp_path):
    cloud, _ = room(points_floor=8000, ceiling=False, tilt_degrees=0.0, offset=(0.0, 0.0, 0.0))
    field = S.heightfield(cloud)
    collision = {'vertices': field['vertices'], 'faces': field['faces']}
    small = tmp_path / 'small.usda'
    S.write_usd(small, {'mesh': collision}, collision, name='small', tile=20.0)
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(small))
    assert stage.GetPrimAtPath('/small/collision').HasAPI(UsdPhysics.CollisionAPI)  # one piece keeps its name
    wide = tmp_path / 'wide.usda'
    S.write_usd(wide, {'mesh': collision}, collision, name='wide', tile=2.0)
    stage = Usd.Stage.Open(str(wide))
    pieces = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert 4 <= len(pieces) <= 400  # 6 x 4 m at 2 m a piece
    assert all(prim.GetAttribute('purpose').Get() == UsdGeom.Tokens.guide for prim in pieces)
    # Newton's MuJoCo export drops the collision masks of a shape authored before a splat prim: order matters.
    order = [str(prim.GetPath()) for prim in stage.Traverse()]
    assert order.index('/wide/appearance') > max(order.index(str(prim.GetPath())) for prim in pieces)


def test_the_map_usd_holds_a_gaussian_prim_and_a_guide_collision(tmp_path):
    cloud, _ = room(points_floor=3000, ceiling=False, tilt_degrees=0.0)
    gaussians = {'positions': cloud.astype(np.float32),
                 'rotations': np.tile(np.array([0, 0, 0, 1], np.float32), (len(cloud), 1)),
                 'scales': np.full((len(cloud), 3), .01, np.float32),
                 'opacities': np.full(len(cloud), .9, np.float32),
                 'sh': np.tile(np.array([1., 1., 1.], np.float32), (len(cloud), 1)), 'degree': 0,
                 'colours': np.full((len(cloud), 3), .8, np.float32)}
    field = S.heightfield(cloud)
    target = tmp_path / 'map.usda'
    S.write_usd(target, {'gaussians': gaussians}, {'vertices': field['vertices'], 'faces': field['faces']},
                name='map')
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(target))
    prim = stage.GetPrimAtPath('/map/appearance')
    assert prim.GetTypeName() == 'ParticleField3DGaussianSplat'
    assert len(prim.GetAttribute('positions').Get()) == len(cloud)
    assert np.allclose(np.array(prim.GetAttribute('positions').Get())[0], cloud[0], atol=1e-4)
    assert prim.GetAttribute('radiance:sphericalHarmonicsDegree').Get() == 0
    collision = stage.GetPrimAtPath('/map/collision')
    assert collision.HasAPI(UsdPhysics.CollisionAPI)
    assert collision.GetAttribute('purpose').Get() == UsdGeom.Tokens.guide  # collision only: nothing renders it
    # A re-import over the open file shows the new content.
    S.write_usd(target, {'gaussians': {**gaussians, 'positions': gaussians['positions'][:10]}},
                {'vertices': field['vertices'], 'faces': field['faces']}, name='map')
    stage = Usd.Stage.Open(str(target))
    assert len(stage.GetPrimAtPath('/map/appearance').GetAttribute('positions').Get()) == 10


def test_the_preview_logs_the_gaussians_of_environment_zero(tmp_path):
    """Newton's viewer draws no splat prim, so ``view`` logs them; a map is one prim per environment, one is drawn."""
    pytest.importorskip('newton')
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdVol
    from shared.backends.isaaclab3 import gaussians
    cloud = np.random.default_rng(5).normal(size=(32, 3)) + [0, 0, 2]
    source = tmp_path / 'map.usda'
    S.write_usd(source, {'gaussians': {
        'positions': cloud.astype(np.float32), 'rotations': np.tile(np.array([0, 0, 0, 1], np.float32), (32, 1)),
        'scales': np.full((32, 3), .02, np.float32), 'opacities': np.full(32, .9, np.float32),
        'sh': np.tile(np.array([1., 1., 1.], np.float32), (32, 1)), 'degree': 0}}, name='map')
    stage = Usd.Stage.CreateInMemory()
    for env in (0, 1):
        UsdGeom.Xform.Define(stage, f'/World/envs/env_{env}')
        stage.DefinePrim(f'/World/envs/env_{env}/map').GetReferences().AddReference(str(source))
    raised = stage.DefinePrim('/World/envs/env_0/raised')
    raised.GetReferences().AddReference(str(source))
    UsdGeom.Xformable(raised).AddTranslateOp().Set(Gf.Vec3d(0, 0, 5))
    hidden = UsdVol.ParticleField3DGaussianSplat.Define(stage, '/World/other/appearance').GetPrim()
    hidden.GetAttribute('positions').Set(np.zeros((4, 3), np.float32))
    UsdGeom.Imageable(hidden).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    assert [str(prim.GetPath()) for prim in gaussians.splat_prims(stage)] == [
        '/World/envs/env_0/map/appearance', '/World/envs/env_0/raised/appearance',
        '/World/envs/env_1/map/appearance']

    class Viewer:
        def __init__(self):
            self.logged = []

        def log_gaussian(self, name, gaussian, xform=None):
            self.logged.append((name, int(gaussian.count), xform))

    viewer = Viewer()
    logged = gaussians.log_gaussians(type('Visualizer', (), {'_viewer': viewer})(), stage)
    assert logged == ['/World/envs/env_0/map/appearance', '/World/envs/env_0/raised/appearance']  # environment 0
    assert viewer.logged[0][1] == 32 and viewer.logged[0][2] is None  # every splat, no transform at the origin
    assert viewer.logged[1][2] is not None  # a splat under a moved prim follows it


def test_a_gaussian_map_is_imported_as_a_static_scene(tmp_path):
    cloud, _ = room(points_floor=4000, ceiling=False)
    source = tmp_path / 'map' / 'source'
    source.mkdir(parents=True)
    write_gaussian_ply(source / 'scan.ply', cloud)
    record = import_asset(tmp_path / 'map', kind='map', progress=lambda _: None)
    assert record['kind'] == 'map' and record['format'] == 'gaussian'
    assert record['collision']['mode'] == 'heightfield' and record['collision']['triangles'] > 0
    assert record['counts']['gaussians'] == len(cloud) and record['counts']['points'] == len(cloud)
    assert 11.0 < record['alignment']['tilt'] < 13.0
    assert len(record['alignment']['transform']) == 4 and len(record['alignment']['transform'][0]) == 4
    assert record['size'][0] > 5.5 and record['size'][1] > 3.5  # the room, in metres
    assert (tmp_path / 'map' / 'IMPORT.json').is_file()
    preview = np.load(tmp_path / 'map' / 'preview' / 'map.npz')
    assert preview['points'].shape[1] == 3 and len(preview['points']) <= S.PREVIEW_POINTS
    entry = library_entry(tmp_path / 'map', record)
    assert entry['factory'] == 'usd_object' and entry['category'] == 'terrain'
    assert entry['parameters'] == {'usd_path': record['usd']}  # static: no fix_root_link
    assert 'heightfield' in entry['note'] and '高斯' in entry['note']


def test_a_splatfacto_splat_is_brought_back_to_metres(tmp_path):
    """nerfstudio trains in a normalised frame (dataparser_transforms.json): the room comes back at its own size."""
    cloud, _ = room(points_floor=4000, ceiling=False, tilt_degrees=0.0)
    scale, shift = 0.25, np.array([-3.0, 1.0, -1.7])
    source = tmp_path / 'map' / 'source' / 'splatfacto'
    source.mkdir(parents=True)
    write_gaussian_ply(source / 'splat.ply', scale * (cloud + shift))
    (source / 'dataparser_transforms.json').write_text(json.dumps(
        {'transform': [[1, 0, 0, shift[0]], [0, 1, 0, shift[1]], [0, 0, 1, shift[2]]], 'scale': scale}))
    record = import_asset(tmp_path / 'map', kind='map', progress=lambda _: None)
    assert record['alignment']['scale'] == 1.0 and 5.5 < record['size'][0] < 6.5 and 3.5 < record['size'][1] < 4.5


def test_lidar_coordinates_are_read_in_the_unit_their_coordinate_system_names(tmp_path):
    """A .laz in feet (Autzen, Oregon) is not guessed from its extent: the WKT's unit says 0.3048."""
    laspy = pytest.importorskip('laspy')
    pytest.importorskip('lazrs')
    header = laspy.LasHeader(point_format=3, version='1.4')
    header.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(
        'PROJCS["NAD83 / Oregon GIC Lambert (ft)",GEOGCS["NAD83",UNIT["degree",0.0174532925199433]],'
        'UNIT["foot",0.3048,AUTHORITY["EPSG","9002"]]]'))
    las = laspy.LasData(header)
    cloud, _ = room(points_floor=2000, ceiling=False, tilt_degrees=0.0, scale=1 / 0.3048)
    las.x, las.y, las.z = cloud[:, 0] + 635000, cloud[:, 1] + 849000, cloud[:, 2] + 400
    las.write(tmp_path / 'city.laz')
    assert abs(S.las_unit(tmp_path / 'city.laz') - 0.3048) < 1e-9


def test_a_point_cloud_imports_without_being_told_it_is_a_map(tmp_path):
    cloud, _ = room(points_floor=4000, ceiling=False, tilt_degrees=0.0)
    source = tmp_path / 'scan' / 'source'
    source.mkdir(parents=True)
    write_pcd(source / 'cloud.pcd', cloud)
    record = import_asset(tmp_path / 'scan', kind='object', progress=lambda _: None)  # kind ignored: it is a scan
    assert record['kind'] == 'map' and record['format'] == 'pointcloud'
    assert record['collision']['mode'] == 'heightfield'
    assert entry_has_appearance_mesh(tmp_path / 'scan' / 'usd' / 'scan.usdc')


def entry_has_appearance_mesh(path):
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(path))
    appearance = stage.GetPrimAtPath('/scan/appearance')
    colliders = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    return appearance.GetTypeName() == 'Mesh' and len(appearance.GetAttribute('points').Get()) > 100 and colliders


def test_an_uploaded_mesh_is_the_collision_when_there_is_one(tmp_path):
    cloud, _ = room(points_floor=4000, ceiling=False, tilt_degrees=0.0)
    source = tmp_path / 'both' / 'source'
    source.mkdir(parents=True)
    write_points_ply(source / 'cloud.ply', cloud)
    import trimesh
    box = trimesh.creation.box(extents=(6.0, 4.0, 0.2))
    box.apply_translation([3.0, 2.0, -0.1])
    box.export(source / 'mesh.ply')
    record = import_asset(tmp_path / 'both', kind='map', progress=lambda _: None)
    assert record['collision']['mode'] == 'provided' and record['collision']['source'] == 'mesh.ply'
    assert record['collision']['triangles'] == 12
    assert any(path.endswith('mesh.ply') for path in record['source'])


def test_a_gaussian_map_rebuilt_as_a_mesh(tmp_path):
    pytest.importorskip('open3d')
    rng = np.random.default_rng(9)
    # Two crossing planes: enough for a surface, small enough for a quick reconstruction.
    plane = np.c_[rng.uniform(0, 2, 3000), rng.uniform(0, 2, 3000), np.zeros(3000)]
    wall = np.c_[np.zeros(3000), rng.uniform(0, 2, 3000), rng.uniform(0, 2, 3000)]
    cloud = np.concatenate([plane, wall])
    rebuilt = S.poisson(cloud, cell=0.05)
    assert len(rebuilt['faces']) > 100 and np.isfinite(rebuilt['vertices']).all()
    source = tmp_path / 'solid' / 'source'
    source.mkdir(parents=True)
    write_points_ply(source / 'cloud.ply', cloud)
    record = import_asset(tmp_path / 'solid', kind='map', progress=lambda _: None,
                          map_options={'collision': 'mesh', 'cell': 0.05})
    assert record['collision']['mode'] == 'mesh' and 'poisson' in record['collision']['method']


def test_a_map_without_collision_says_so(tmp_path):
    cloud, _ = room(points_floor=2000, ceiling=False, tilt_degrees=0.0)
    source = tmp_path / 'shell' / 'source'
    source.mkdir(parents=True)
    write_points_ply(source / 'cloud.ply', cloud)
    record = import_asset(tmp_path / 'shell', kind='map', progress=lambda _: None, map_options={'collision': 'none'})
    assert record['collision'] == {'mode': 'none'}
    assert '不参与' in library_entry(tmp_path / 'shell', record)['note']
    from pxr import Usd
    assert not Usd.Stage.Open(record_usd(tmp_path / 'shell')).GetPrimAtPath('/shell/collision')


def record_usd(directory):
    return json.loads((directory / 'IMPORT.json').read_text())['usd']


pytestmark = pytest.mark.group_import  # runs in the [import] dependency group


def test_the_preview_keeps_the_faint_splats_a_floor_is_made_of_and_drops_the_sky():
    rng = np.random.default_rng(7)
    floor = np.c_[rng.uniform(0, 4, 6000), rng.uniform(0, 4, 6000), np.zeros(6000)]
    sky = np.c_[rng.uniform(-60, 60, (300, 2)), rng.uniform(10, 30, 300)]
    placed = np.concatenate([floor, sky])
    gaussians = {'opacities': np.r_[np.full(6000, .04), np.full(300, .9)],  # a floor is many faint splats
                 'scales': np.r_[np.full((6000, 3), .03), np.full((300, 3), 3.0)]}
    chosen = S._splats_worth_drawing(placed, gaussians, cap=100_000)
    assert len(chosen) > 5500 and chosen.max() < 6000
    # Over the cap, the ones covering most of the picture are kept.
    gaussians['opacities'][:3000] = .5
    assert np.mean(S._splats_worth_drawing(placed, gaussians, cap=3000) < 3000) > .95


def test_the_preview_carries_what_the_editor_draws_as_splats(tmp_path):
    """A Gaussian map's preview holds centres, metres-scale axes, the turn and the opacity — what viser splats need."""
    cloud, _ = room(points_floor=4000, ceiling=False, tilt_degrees=0.0)
    source = tmp_path / 'map' / 'source'
    source.mkdir(parents=True)
    write_gaussian_ply(source / 'scan.ply', cloud)
    record = import_asset(tmp_path / 'map', kind='map', progress=lambda _: None)
    display = S.map_display(record_usd(tmp_path / 'map'))
    assert display['kind'] == 'gaussian'
    assert display['points'].shape == display['scales'].shape[:1] + (3,)
    assert display['scales'].min() > 0  # metres, straight from the file's log scales
    rotations = display['rotations']
    assert np.allclose(np.linalg.norm(rotations, axis=-1), 1, atol=1e-4)  # unit quaternions (x, y, z, w)
    assert 0 <= display['opacities'].min() and display['opacities'].max() <= 1
    # A point cloud has no splats: the editor falls back to drawing points.
    points_source = tmp_path / 'cloud' / 'source'
    points_source.mkdir(parents=True)
    write_points_ply(points_source / 'cloud.ply', cloud)
    import_asset(tmp_path / 'cloud', kind='map', progress=lambda _: None)
    assert S.map_display(record_usd(tmp_path / 'cloud')).get('kind') is None
