"""Scanned maps as scenes: 3D Gaussian splats and point clouds read, aligned, collided and written as USD.

A scan is what a phone, a LiDAR or a photogrammetry run gives: no scene graph, no metric guarantee, no
collision. The import builds the two representations a simulator needs (docs/DEMO_PLAN.md):

- **appearance**: the Gaussians themselves (a ``UsdVol.ParticleField3DGaussianSplat`` prim, which Newton reads
  and renders) or, for a point cloud, a surface reconstructed from the points;
- **collision**: a static mesh (or nothing), because Gaussians are render-only everywhere: Newton's
  ``add_shape_gaussian`` keeps ``has_shape_collision=False`` and its only automatic proxy (a convex hull of the
  whole scene) is useless for a room.

Alignment comes before either: the scan is rotated so its floor is horizontal, moved so the floor is at z = 0,
and scaled to metres. The floor is found without assuming an up axis (the largest plane with almost every point
above it and a dense band of points just above it), so Y-up COLMAP exports and Z-up scans both work.

Collision modes:

    provided     a mesh uploaded with the scan (Polycam, LiDAR, RGB-D): already aligned with the visuals
    heightfield  the top surface per cell over the floor (sturdiest for a legged robot: walls become cliffs)
    mesh         Poisson reconstruction of the points (or of the Gaussian centres); closed, nothing falls through
    none         appearance only; the map is not solid

The collision is written as pieces of a few square metres (``tile``): Newton's MuJoCo export collides a mesh through
its convex hull, and one hull of a whole room encloses the space a robot walks in. The prims are authored before the
appearance, and the map belongs to each environment rather than to the scene as a whole: Newton gives a global static
mesh no collision masks once a scene has several environments (docs/SCENE_BACKENDS.md).

Poisson needs Open3D (``pip install open3d``, the ``scan`` extra): the other modes work without it.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SCAN_SUFFIXES = {'.ply', '.pcd', '.las', '.laz'}
COLLISION_MODES = ('auto', 'provided', 'heightfield', 'mesh', 'none')
UPAXES = ('auto', 'z', 'y')
MESH_SUFFIXES = {'.obj', '.stl', '.ply', '.glb', '.gltf', '.off', '.dae', '.3mf'}
SH_C0 = 0.28209479177387814  # the degree-0 spherical harmonic's constant: colour = 0.5 + SH_C0 * f_dc
PREVIEW_POINTS = 200_000     # points the editor loads for display (a full map is millions)
PREVIEW_GAUSSIANS = 120_000  # splats the editor draws: each carries a 3x3 covariance and is sorted every frame

PLY_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2',
             'ushort': 'u2', 'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
             'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}
PCD_TYPES = {('F', 4): 'f4', ('F', 8): 'f8', ('U', 1): 'u1', ('U', 2): 'u2', ('U', 4): 'u4', ('U', 8): 'u8',
             ('I', 1): 'i1', ('I', 2): 'i2', ('I', 4): 'i4', ('I', 8): 'i8'}


# ----------------------------------------------------------------------------------------------------- reading

def scan_kind(path):
    """``'gaussian'`` (a 3DGS ``.ply``), ``'pointcloud'`` (a file of x/y/z points) or ``'mesh'`` (anything else)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.ply':
        try:
            with open(path, 'rb') as stream:
                _, layout = _ply_header(stream)
        except (OSError, ValueError):
            return 'mesh'
        vertex = _ply_element(layout, 'vertex')
        properties = {item[1] for item in vertex[2]} if vertex else set()
        if {'f_dc_0', 'f_dc_1', 'f_dc_2'} <= properties or {'scale_0', 'rot_0', 'opacity'} <= properties:
            return 'gaussian'
        face = _ply_element(layout, 'face')
        if face and face[1] > 0:  # a triangulated surface, not a scan
            return 'mesh'
        return 'pointcloud' if {'x', 'y', 'z'} <= properties else 'mesh'
    if suffix == '.pcd':
        try:
            with open(path, 'rb') as stream:
                return 'pointcloud' if {'x', 'y', 'z'} <= set(_pcd_header(stream)['fields']) else 'mesh'
        except (OSError, ValueError):
            return 'mesh'
    return 'pointcloud' if suffix in ('.las', '.laz') else 'mesh'


def ply_properties(path):
    """Vertex property names of a PLY, from its header."""
    with open(path, 'rb') as stream:
        _, layout = _ply_header(stream)
    vertex = _ply_element(layout, 'vertex')
    return [item[1] for item in vertex[2]] if vertex else []


def ply_read(path, element='vertex'):
    """``{property: array}`` of one PLY element (ascii, binary little/big endian)."""
    with open(path, 'rb') as stream:
        fmt, layout = _ply_header(stream)
        for name, count, properties in layout:
            if name != element:
                _skip_element(stream, fmt, count, properties, Path(path).name)
                continue
            return _ply_rows(stream, fmt, count, properties, Path(path).name)
    raise ValueError(f'{Path(path).name}: PLY 里没有 {element} 元素')


def read_points(path):
    """``(positions [N, 3] float64 in the file's units, colours [N, 3] float32 0-1 or None)`` of a point cloud."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.ply':
        columns = ply_read(path)
        return np.stack([columns['x'], columns['y'], columns['z']], 1).astype(np.float64), _ply_colours(columns)
    if suffix == '.pcd':
        columns = _read_pcd(path)
        return np.stack([columns['x'], columns['y'], columns['z']], 1).astype(np.float64), _pcd_colours(columns)
    if suffix in ('.las', '.laz'):
        return _read_las(path)
    raise ValueError(f'{path.name}: 不是可读取的点云（支持 .ply、.pcd、.las/.laz）')


def read_gaussians(path):
    """A 3DGS ``.ply`` as the arrays a USD Gaussian prim holds: ``positions`` [N, 3], ``rotations`` [N, 4]
    (x, y, z, w), ``scales`` [N, 3] (linear, not log), ``opacities`` [N] (0-1, not logit), ``sh`` [N, 3*(d+1)^2],
    ``degree`` and ``colours`` [N, 3] (from the degree-0 term).

    The file's conventions are the ones every 3DGS trainer writes (INRIA, gsplat, nerfstudio): log scales, logit
    opacities, w-first quaternions, ``f_rest`` stored per colour channel.
    """
    name = Path(path).name
    columns = ply_read(path)
    for key in ('x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2'):
        if key not in columns:
            raise ValueError(f'{name}: 高斯 .ply 缺少 {key}（有 {sorted(columns)[:10]}）')
    positions = np.stack([columns['x'], columns['y'], columns['z']], 1).astype(np.float32)
    count = len(positions)
    scales = np.exp(np.stack([columns[key] for key in ('scale_0', 'scale_1', 'scale_2')], 1).astype(np.float32)) \
        if all(key in columns for key in ('scale_0', 'scale_1', 'scale_2')) else np.ones((count, 3), np.float32)
    opacities = 1.0 / (1.0 + np.exp(-columns['opacity'].astype(np.float32))) if 'opacity' in columns \
        else np.ones(count, np.float32)
    if all(key in columns for key in ('rot_0', 'rot_1', 'rot_2', 'rot_3')):
        rotations = np.stack([columns['rot_1'], columns['rot_2'], columns['rot_3'], columns['rot_0']],
                             1).astype(np.float32)  # rot_0 is w on disk; the prim holds (x, y, z, w)
        length = np.linalg.norm(rotations, axis=1, keepdims=True)
        rotations = (rotations / np.where(length > 0, length, 1)).astype(np.float32)
    else:
        rotations = np.tile(np.array([0, 0, 0, 1], np.float32), (count, 1))
    sh = _sh_coefficients(columns, count, name)
    colours = np.clip(0.5 + SH_C0 * np.stack([columns['f_dc_0'], columns['f_dc_1'], columns['f_dc_2']], 1),
                      0, 1).astype(np.float32)
    degree = int(round(np.sqrt(sh.shape[1] / 3) - 1)) if sh.shape[1] else 0
    return {'positions': positions, 'rotations': rotations, 'scales': scales, 'opacities': opacities.reshape(-1),
            'sh': sh, 'degree': degree, 'colours': colours}


def _sh_coefficients(columns, count, name):
    """``[N, 3*(d+1)^2]``: the degree-0 term of the three channels, then the rest interleaved per coefficient
    (``f_rest_*`` is stored channel by channel: all of R, then G, then B)."""
    rest = sorted((key for key in columns if key.startswith('f_rest_')), key=lambda key: int(key[7:]))
    base = np.stack([columns['f_dc_0'], columns['f_dc_1'], columns['f_dc_2']], 1)
    if not rest:
        return base.astype(np.float32)
    block = len(rest) // 3
    if block * 3 != len(rest):
        raise ValueError(f'{name}: f_rest 有 {len(rest)} 项，三个颜色通道不等长')
    channels = np.stack([np.stack([columns[key] for key in rest[index * block:(index + 1) * block]], 1)
                         for index in range(3)], 2)  # [N, block, 3]
    return np.concatenate([base, channels.reshape(count, -1)], 1).astype(np.float32)


def _ply_header(stream):
    """``(format, [(element, count, properties)])``; a property is ``(type, name)`` or
    ``('list', count_type, item_type, name)``."""
    if stream.readline().decode('ascii', 'replace').strip() != 'ply':
        raise ValueError('不是 PLY 文件（首行应为 ply）')
    fmt, layout, current = None, [], None
    while True:
        raw = stream.readline()
        if not raw:
            raise ValueError('PLY 头部没有 end_header')
        line = raw.decode('ascii', 'replace').strip()
        if not line or line.startswith(('comment', 'obj_info')):
            continue
        if line == 'end_header':
            return fmt, layout
        parts = line.split()
        if parts[0] == 'format':
            fmt = parts[1]
        elif parts[0] == 'element':
            current = [parts[1], int(parts[2]), []]
            layout.append(current)
        elif parts[0] == 'property' and current is not None:
            current[2].append(('list', parts[2], parts[3], parts[4]) if parts[1] == 'list'
                              else (parts[1], parts[2]))


def _ply_element(layout, name):
    return next((element for element in layout if element[0] == name), None)


def _skip_element(stream, fmt, count, properties, name):
    """Step over an element this module does not read; only a scalar element may come before the one read."""
    if fmt == 'ascii':
        for _ in range(count):
            stream.readline()
        return
    if any(item[0] == 'list' for item in properties):
        raise ValueError(f'{name}: 顶点元素之前有带列表属性的元素（如 face），请把顶点数据放在最前面')
    dtype = np.dtype([(item[1], PLY_TYPES[item[0]]) for item in properties])
    stream.seek(count * dtype.itemsize, 1)


def _ply_rows(stream, fmt, count, properties, name):
    scalar = [(PLY_TYPES[item[0]], item[1]) for item in properties if item[0] != 'list']
    if any(item[0] == 'list' for item in properties):
        raise ValueError(f'{name}: 顶点元素带列表属性，不支持')
    if fmt == 'ascii':
        rows = [stream.readline().split() for _ in range(count)]
        if any(len(row) != len(scalar) for row in rows):
            raise ValueError(f'{name}: 顶点数据与头部声明的属性数不符')
        table = np.array(rows, dtype=object) if rows else np.zeros((0, len(scalar)), object)
        return {key: (np.asarray(table[:, index], np.float64) if rows else np.zeros(0))
                for index, (_, key) in enumerate(scalar)}
    order = '<' if fmt == 'binary_little_endian' else '>'
    dtype = np.dtype([(key, order + code) for code, key in scalar])
    data = np.frombuffer(stream.read(count * dtype.itemsize), dtype=dtype)
    if len(data) != count:
        raise ValueError(f'{name}: PLY 数据比头部声明的短')
    return {key: np.asarray(data[key]) for _, key in scalar}


def _ply_colours(columns):
    if all(key in columns for key in ('red', 'green', 'blue')):
        rgb = np.stack([columns['red'], columns['green'], columns['blue']], 1).astype(np.float32)
        return (rgb / 255.0 if rgb.max(initial=0) > 1.5 else np.clip(rgb, 0, 1)).astype(np.float32)
    if all(key in columns for key in ('f_dc_0', 'f_dc_1', 'f_dc_2')):
        return np.clip(0.5 + SH_C0 * np.stack([columns['f_dc_0'], columns['f_dc_1'], columns['f_dc_2']], 1),
                       0, 1).astype(np.float32)
    return None


def _read_pcd(path):
    with open(path, 'rb') as stream:
        header = _pcd_header(stream)
        if header['compressed']:
            raise ValueError(f'{Path(path).name}: 压缩的 PCD（binary_compressed）请先转为 ascii 或 binary')
        keys = [key for key, kind, size in zip(header['fields'], header['types'], header['sizes'])
                if kind is not None]
        if header['data'] == 'ascii':
            rows = [row.split() for row in stream.read().decode('ascii', 'replace').splitlines() if row.strip()]
            table = np.array(rows, dtype=object) if rows else np.zeros((0, len(keys)), object)
            return {key: (np.asarray(table[:, index], np.float64) if rows else np.zeros(0))
                    for index, key in enumerate(keys)}
        dtype = np.dtype([(key, '<' + PCD_TYPES[(kind, size)])
                          for key, kind, size in zip(header['fields'], header['types'], header['sizes'])])
        data = np.frombuffer(stream.read(header['points'] * dtype.itemsize), dtype=dtype)
        if len(data) != header['points']:
            raise ValueError(f'{Path(path).name}: PCD 数据比头部声明的短')
        return {key: np.asarray(data[key]) for key in keys}


def _pcd_header(stream):
    fields, sizes, types, points, data = [], [], [], 0, 'ascii'
    while True:
        raw = stream.readline()
        if not raw:
            raise ValueError('PCD 头部没有 DATA 行')
        line = raw.decode('ascii', 'replace').strip()
        if not line or line.startswith('#'):
            continue
        key, _, value = line.partition(' ')
        if key == 'FIELDS':
            fields = value.split()
        elif key == 'SIZE':
            sizes = [int(item) for item in value.split()]
        elif key == 'TYPE':
            types = value.split()
        elif key == 'POINTS':
            points = int(value)
        elif key == 'DATA':
            data = value.split()[0]
            return {'fields': fields, 'sizes': sizes, 'types': types, 'points': points, 'data': data,
                    'compressed': data == 'binary_compressed'}


def _pcd_colours(columns):
    if all(key in columns for key in ('r', 'g', 'b')):
        rgb = np.stack([columns['r'], columns['g'], columns['b']], 1).astype(np.float32)
        return (rgb / 255.0 if rgb.max(initial=0) > 1.5 else np.clip(rgb, 0, 1)).astype(np.float32)
    if 'rgb' in columns:  # PCL packs the three bytes into a float, in memory order R, G, B, A
        packed = np.ascontiguousarray(columns['rgb'].astype(np.float32)).view(np.uint8).reshape(-1, 4)[:, :3]
        return (packed.astype(np.float32) / 255.0).astype(np.float32)
    return None


def _read_las(path):
    try:
        import laspy
    except ImportError:  # optional: only LiDAR scans need it
        raise ValueError(f'{Path(path).name}: 读取 .las/.laz 需要 laspy（pip install "laspy[lazrs]"）') from None
    las = laspy.read(str(path))
    positions = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], 1).astype(np.float64)
    dims = set(las.point_format.dimension_names)
    for names in (('red', 'green', 'blue'), ('Red', 'Green', 'Blue')):
        if set(names) <= dims:
            rgb = np.stack([np.asarray(getattr(las, key)) for key in names], 1).astype(np.float32)
            return positions, (rgb / 65535.0 if rgb.max(initial=0) > 255 else rgb / 255.0).astype(np.float32)
    return positions, None


# --------------------------------------------------------------------------------------------------- alignment

def align(points, up='auto', tolerance=None, scale=None, seed=0, sample=80_000):
    """The transform putting an axis-aligned floor at z = 0 with the scan above it, in metres.

    ``points`` [N, 3] in the file's own frame and units. The floor is the largest plane with almost every point
    above it and a dense band of points just above (a room's floor; a ceiling has little above it, a wall has
    points on both sides). ``up='z'`` or ``'y'`` restricts the search to planes facing that axis.

    Returns ``{'matrix': 4x4, 'normal', 'tilt' (degrees the floor was off horizontal), 'inliers' (fraction of the
    sample on the floor), 'ground' (the plane's offset in the file frame), 'scale' (metres per file unit), 'extent'
    ([x, y] of the floor's points), 'up'}``.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 16:
        raise ValueError(f'点太少（{len(points)}），无法找到地面')
    if up not in UPAXES:
        raise ValueError(f'未知的上方向 {up}（可选 {", ".join(UPAXES)}）')
    sample_points = _thin(points, sample)
    extent = np.percentile(sample_points, 99, axis=0) - np.percentile(sample_points, 1, axis=0)
    # Metres are assumed; a model in centimetres or millimetres would put the robot metres off.
    scale = float(scale) if scale else (0.001 if extent.max() > 5000 else 0.01 if extent.max() > 500 else 1.0)
    # A file frame that is not Z-up is turned first; the result is folded into the matrix handed back.
    frame = np.eye(3) if up != 'y' else np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # Y-up -> Z-up
    thinned = (sample_points * scale) @ frame.T
    tolerance = float(tolerance) if tolerance else max(0.01, 0.004 * float(np.linalg.norm(extent * scale)))
    normal, offset = _ransac_plane(thinned, tolerance, seed)
    inliers = np.abs(thinned @ normal - offset) <= tolerance
    if inliers.sum() >= 3:  # total least squares on the inliers
        centre = thinned[inliers].mean(0)
        normal = np.linalg.svd(thinned[inliers] - centre)[2][2]
        normal = normal / np.linalg.norm(normal)
        offset = float(normal @ centre)
        if np.mean(thinned @ normal - offset > -tolerance) < 0.5:
            normal, offset = -normal, -offset
        inliers = np.abs(thinned @ normal - offset) <= tolerance
    rotation = _turn_to_z(normal)
    levelled = (thinned - offset * normal) @ rotation.T  # the floor's plane through the origin, facing +z
    on_plane = np.abs(levelled[:, 2]) <= 3 * tolerance
    # The floor's own centre goes to the origin: a robot at (0, 0, 0) stands in the middle of the scanned floor
    # (the fit leaves a millimetre or two in z).
    shift = np.median(levelled[on_plane], axis=0) if on_plane.any() else np.zeros(3)
    matrix = np.eye(4)
    matrix[:3, :3] = scale * (rotation @ frame)
    # ``offset`` and ``shift`` are already in metres (the sample was scaled): not scaled again.
    matrix[:3, 3] = -offset * (rotation @ normal) - shift
    placed = apply(matrix, points)
    floor = np.abs(placed[:, 2]) <= 3 * tolerance
    low, high = np.percentile(placed[floor, :2], [1, 99], axis=0) if floor.any() else (np.zeros(2), np.zeros(2))
    return {'matrix': matrix, 'normal': [round(float(v), 6) for v in normal],
            'tilt': round(float(np.degrees(np.arccos(min(1.0, abs(float(normal[2])))))), 3),
            'inliers': round(float(np.mean(inliers)), 4), 'ground': round(float(offset), 4),
            'scale': round(scale, 6), 'extent': [round(float(v), 3) for v in (high - low)], 'up': up}


def _thin(points, cap):
    """At most ``cap`` points, one per voxel, so the sample still covers the floor of a huge scan."""
    if len(points) <= cap:
        return points
    low = points.min(0)
    extent = np.maximum(points.max(0) - low, 1e-9)
    cell = float((np.prod(extent) / cap) ** (1 / 3))
    _, index = np.unique(np.floor((points - low) / cell).astype(np.int64), axis=0, return_index=True)
    chosen = points[index]
    return chosen if len(chosen) <= cap else chosen[np.linspace(0, len(chosen) - 1, cap).astype(np.int64)]


def _ransac_plane(points, tolerance, seed, iterations=500):
    """The floor's plane: most inliers among planes with most points above them and a dense band just above.

    A ceiling has as many inliers as the floor and, facing down, also has the room above it; it differs in what
    sits just above it (the floor has walls, furniture legs, feet; the ceiling has little). A wall has points on
    both sides, so ``share ** 2`` rules it out.
    """
    rng = np.random.default_rng(seed)
    best, best_score = (np.array([0.0, 0.0, 1.0]), 0.0), -1.0
    for _ in range(iterations):
        triple = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(triple[1] - triple[0], triple[2] - triple[0])
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal = normal / length
        offset = float(normal @ triple[0])
        above = points @ normal - offset
        # On the plane counts as above it: a floor's own points are the ones on it, and a strict ">" puts half of
        # them below a fitted plane.
        share = float(np.mean(above > -tolerance))
        if share < 0.5:  # face the side most points are on: a floor faces up, a ceiling down
            normal, offset, above = -normal, -offset, -above
            share = float(np.mean(above > -tolerance))
        inside = int(np.sum(np.abs(above) <= tolerance))
        if not inside:
            continue
        band = float(np.mean((above > tolerance) & (above <= 1.0)))
        score = inside * share ** 2 * (1.0 + band)
        if score > best_score:
            best, best_score = (normal, offset), score
    if best_score < 0:
        raise ValueError('没有找到地面平面：点云可能只有墙面或过于稀疏')
    return best


def _turn_to_z(normal):
    """The smallest rotation taking ``normal`` to +z."""
    normal = np.asarray(normal, np.float64)
    normal = normal / np.linalg.norm(normal)
    if normal[2] > 1 - 1e-9:
        return np.eye(3)
    if normal[2] < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])  # half a turn about x
    axis = np.cross(normal, [0.0, 0.0, 1.0])
    axis = axis / np.linalg.norm(axis)
    angle = float(np.arccos(np.clip(normal[2], -1, 1)))
    x, y, z = axis
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def apply(matrix, points):
    """``points`` through a 4x4 column-vector transform."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


# --------------------------------------------------------------------------------------------------- collision

def heightfield(points, cell=0.1, max_cells=400, vertical=0.35, ceiling=3.0, extent=None):
    """The top surface per grid cell over the floor, as a triangle mesh (a walkable map's collision).

    Each cell keeps its lowest point above the floor, so a room with a ceiling still has a floor to walk on; where
    the points in a cell span more than ``vertical`` metres (a wall, a cabinet) the cell is a solid column and
    keeps its highest point, so it is a cliff nothing passes. A horizontal surface that covers most of the
    footprint (a ceiling, a roof) is not an obstacle but the scan's own top: it is dropped, or every cell would be
    a column up to it. Points above ``ceiling`` metres are dropped. Empty cells are filled from their neighbours:
    a floor must not have a hole to fall through.

    ``points`` are metres, z up, floor at 0 (after :func:`align`); ``extent`` is ``[x0, x1, y0, y1]`` (else the
    0.5-99.5 percentile of the points, which drops floaters).
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 16:
        raise ValueError('点太少，无法生成碰撞网格')
    points = points[(points[:, 2] >= -1.0) & (points[:, 2] <= ceiling)]
    if len(points) < 16:
        raise ValueError('地面以上没有足够的点，无法生成碰撞网格')
    if extent is None:
        low, high = np.percentile(points[:, :2], [0.5, 99.5], axis=0)
        extent = (low[0], high[0], low[1], high[1])
    x0, x1 = float(min(extent[0], extent[1])), float(max(extent[0], extent[1]))
    y0, y1 = float(min(extent[2], extent[3])), float(max(extent[2], extent[3]))
    points = points[(points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)]
    width, height = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    cell = float(max(cell, width / max_cells, height / max_cells))
    columns, rows = max(int(np.ceil(width / cell)), 1), max(int(np.ceil(height / cell)), 1)
    cell_x, cell_y = width / columns, height / rows  # the grid spans the extent exactly
    ix = np.clip(((points[:, 0] - x0) / cell_x).astype(np.int64), 0, columns - 1)
    iy = np.clip(((points[:, 1] - y0) / cell_y).astype(np.int64), 0, rows - 1)
    flat = iy * columns + ix
    covered = _covering_height(points, flat)  # a ceiling, dropped below
    if covered is not None:
        keep = np.abs(points[:, 2] - covered) > max(vertical / 8, 0.02)
        points, flat = points[keep], flat[keep]
        if len(points) < 16:
            raise ValueError('地面以上没有足够的点，无法生成碰撞网格')
    low = np.full(columns * rows, np.inf)
    high = np.full(columns * rows, -np.inf)
    np.minimum.at(low, flat, points[:, 2])
    np.maximum.at(high, flat, points[:, 2])
    seen = np.isfinite(low).reshape(rows, columns)
    low, high = low.reshape(rows, columns), high.reshape(rows, columns)
    surface = np.where(seen, np.where(high - low > vertical, high, low), 0.0)
    holes = int((~seen).sum())
    surface = _fill_holes(surface, ~seen)
    # Vertex heights: the highest adjacent cell, so a wall's face stays closed rather than bevelled open.
    vertex_z = np.full((rows + 1, columns + 1), -np.inf)
    for dy in (0, 1):
        for dx in (0, 1):
            np.maximum(vertex_z[dy:dy + rows, dx:dx + columns], surface,
                       out=vertex_z[dy:dy + rows, dx:dx + columns])
    vertex_z[~np.isfinite(vertex_z)] = 0.0
    grid_x, grid_y = np.meshgrid(x0 + np.arange(columns + 1) * cell_x, y0 + np.arange(rows + 1) * cell_y)
    vertices = np.stack([grid_x, grid_y, vertex_z], -1).reshape(-1, 3)
    index = np.arange((rows + 1) * (columns + 1)).reshape(rows + 1, columns + 1)
    quads = np.stack([index[:-1, :-1].ravel(), index[:-1, 1:].ravel(),
                      index[1:, 1:].ravel(), index[1:, :-1].ravel()], 1)
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return {'vertices': vertices, 'faces': faces.astype(np.int64), 'cell': round(max(cell_x, cell_y), 4),
            'columns': columns, 'rows': rows, 'coverage': round(float(seen.mean()), 4), 'holes_filled': holes,
            'extent': [round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)],
            'ceiling_dropped': None if covered is None else round(float(covered), 3)}


def _covering_height(points, flat, share=0.6, band=0.05, walking=1.0):
    """Height of the highest horizontal surface spanning at least ``share`` of the footprint, else ``None``.

    That is a ceiling or a roof (the floor and the ground also cover the footprint but lie below ``walking``): a
    band of levels whose points reach most of the cells the scan touches. Sampled bands measure both the surface
    and whatever reaches it, so the count of touched cells, not points, decides."""
    occupied = np.unique(flat).size
    if occupied == 0:
        return None
    above = points[:, 2] > walking
    if not above.any():
        return None
    levels = np.round(points[above, 2] / band).astype(np.int64)
    for level in np.unique(levels)[::-1]:
        picked = levels == level
        if np.unique(flat[above][picked]).size >= share * occupied:
            return float(np.median(points[above, 2][picked]))
    return None



def _fill_holes(surface, holes, passes=64):
    """Empty cells take the mean of their filled neighbours, ring by ring; what is left becomes the floor's median
    height (holes far outside the scan)."""
    surface = surface.copy()
    holes = holes.copy()
    if not holes.any():
        return surface
    known = ~holes
    for _ in range(passes):
        if not holes.any():
            break
        padded = np.pad(np.where(known, surface, 0.0), 1, mode='constant')
        weights = np.pad(known.astype(np.float64), 1, mode='constant')
        total = np.zeros_like(surface)
        count = np.zeros_like(surface)
        for dy in range(3):
            for dx in range(3):
                if dy == 1 and dx == 1:
                    continue
                total += padded[dy:dy + surface.shape[0], dx:dx + surface.shape[1]]
                count += weights[dy:dy + surface.shape[0], dx:dx + surface.shape[1]]
        ready = holes & (count > 0)
        surface[ready] = total[ready] / count[ready]
        known = known | ready
        holes = holes & ~ready
    if holes.any():
        surface[holes] = float(np.median(surface[known])) if known.any() else 0.0
    return surface


def poisson(points, cell=None, depth=9, density_quantile=0.02, bounds=None):
    """A closed triangle mesh through ``points`` (Open3D's Poisson reconstruction).

    Gaussian centres and point clouds sample a surface: Poisson joins them into a watertight surface, which is
    what a collision shape wants. Low-density vertices (the extrapolated skirt around the scanned area) are cut,
    and ``bounds`` (``[[low], [high]]``) clips the rest: an open scan's reconstruction closes over its openings
    and bulges past the room.
    """
    try:
        import open3d as o3d
    except ImportError:
        raise RuntimeError('点云重建需要 Open3D：pip install open3d（或把碰撞方式改为 heightfield / provided）') from None
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 100:
        raise ValueError('点太少，无法重建网格')
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if cell:
        cloud = cloud.voxel_down_sample(float(cell))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=max(0.05, 4 * (cell or 0.05)), max_nn=40))
    cloud.orient_normals_consistent_tangent_plane(30)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=int(depth))
    densities = np.asarray(densities)
    if density_quantile and len(densities):
        mesh.remove_vertices_by_mask(densities < np.quantile(densities, float(density_quantile)))
    if bounds is not None:
        low, high = (np.asarray(side, float) for side in bounds)
        inside = np.all((np.asarray(mesh.vertices) >= low - 1e-9) & (np.asarray(mesh.vertices) <= high + 1e-9), 1)
        mesh.remove_vertices_by_mask(~inside)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if not len(faces):
        raise ValueError('点云重建没有生成三角面')
    return {'vertices': vertices, 'faces': faces.astype(np.int64), 'points': int(len(points)),
            'method': f'poisson depth {depth}'}


def read_mesh(path):
    """A mesh file as ``{'vertices', 'faces'}`` (trimesh reads OBJ, STL, PLY, glTF, OFF, DAE, 3MF)."""
    import trimesh
    loaded = trimesh.load(str(path), force='scene', process=False)
    vertices, faces, offset = [], [], 0
    for node in loaded.graph.nodes_geometry:
        transform, geometry = loaded.graph[node]
        mesh = loaded.geometry[geometry]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        vertices.append(trimesh.transform_points(np.asarray(mesh.vertices), transform))
        faces.append(np.asarray(mesh.faces) + offset)
        offset += len(mesh.vertices)
    if not faces:
        raise ValueError(f'{Path(path).name}: 文件里没有三角网格')
    return {'vertices': np.concatenate(vertices), 'faces': np.concatenate(faces).astype(np.int64)}


# ----------------------------------------------------------------------------------------------------- writing

def write_usd(target, appearance, collision=None, name=None, color=(0.72, 0.72, 0.72), transform=None, tile=None):
    """One USD for a map: its appearance (a Gaussian prim or a mesh) and its collision (``guide`` purpose, so nothing
    renders it). ``transform`` (4x4) bakes an extra placement into every vertex and Gaussian.

    ``tile`` (metres) splits the collision into pieces of that footprint, one prim each: a mesh collider is collided
    through its convex hull, and one hull of a whole scanned room encloses the space a robot walks in (the robot
    falls through it), while a hull per few square metres stays close to the scan and a wall stays a wall.

    The collision prims are authored before the appearance: Newton's MuJoCo export loses the collision masks of a
    shape that precedes a splat prim in the stage (one collider next to a Gaussian has none at all), and a stage
    ordered collision-first keeps every collider's masks."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdVol
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()  # exported at the end: writing over an asset that is open is no error
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/' + (name or target.stem))
    stage.SetDefaultPrim(root.GetPrim())
    low = high = None

    def placed(vertices):
        return np.asarray(vertices, np.float64) if transform is None else apply(transform, vertices)

    pieces = []
    if collision is not None:
        pieces = _tiles({'vertices': placed(collision['vertices']), 'faces': collision['faces']}, tile)
        for index, piece in enumerate(pieces):
            vertices = piece['vertices']
            prim = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(
                'collision' if len(pieces) == 1 else f'collision_{index}'))
            _mesh_geometry(prim, vertices, np.asarray(piece['faces'], np.int64))
            prim.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr('none')
            low = vertices.min(0) if low is None else np.minimum(low, vertices.min(0))
            high = vertices.max(0) if high is None else np.maximum(high, vertices.max(0))

    gaussians = appearance.get('gaussians')
    if gaussians is not None:
        positions = placed(gaussians['positions'])
        prim = UsdVol.ParticleField3DGaussianSplat.Define(stage, root.GetPath().AppendChild('appearance')).GetPrim()
        prim.GetAttribute('positions').Set(np.asarray(positions, np.float32))
        prim.GetAttribute('orientations').Set(np.asarray(
            gaussians['rotations'] if transform is None else _turn(gaussians['rotations'], transform), np.float32))
        scale = 1.0 if transform is None else float(np.cbrt(abs(np.linalg.det(np.asarray(transform)[:3, :3]))))
        prim.GetAttribute('scales').Set(np.asarray(gaussians['scales'] * scale, np.float32))
        prim.GetAttribute('opacities').Set(np.asarray(gaussians['opacities'], np.float32))
        prim.GetAttribute('radiance:sphericalHarmonicsCoefficients').Set(
            np.asarray(gaussians['sh'], np.float32).reshape(-1, 3))
        prim.GetAttribute('radiance:sphericalHarmonicsDegree').Set(int(gaussians['degree']))
        low, high = positions.min(0), positions.max(0)
        prim.GetAttribute('extent').Set([Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))])
    else:
        vertices = placed(appearance['mesh']['vertices'])
        faces = np.asarray(appearance['mesh']['faces'], np.int64)
        mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild('appearance'))
        _mesh_geometry(mesh, vertices, faces)
        colours = appearance.get('colors')
        if colours is not None and len(colours) == len(vertices):
            mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set([Gf.Vec3f(*map(float, c)) for c in colours])
        else:
            mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*map(float, color))])
        look = UsdShade.Material.Define(stage, root.GetPath().AppendPath('Looks/map'))
        shader = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('Surface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.8)
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
        look.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface', Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
        low, high = vertices.min(0), vertices.max(0)
    root.GetPrim().CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
        [Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))])
    temporary = target.with_name(target.name + '.tmp')
    stage.GetRootLayer().Export(str(temporary))
    temporary.replace(target)
    if Sdf.Layer.Find(str(target)) is not None:  # open in this process (a re-import): show the new file
        Sdf.Layer.Find(str(target)).Reload(force=True)
    return {'usd': str(target), 'bounds': [[round(float(v), 4) for v in low], [round(float(v), 4) for v in high]],
            'size': [round(float(v), 4) for v in (high - low)], 'collision_pieces': len(pieces)}


def map_display(usd_path):
    """What the editor draws for an imported map, or None when ``usd_path`` is not one.

    The preview beside the USD (``preview/<名>.npz``, written by :func:`import_map`) is a thinned copy of the scan:
    ``{'points', 'colors'}`` and, when the scan is made of Gaussians, ``{'kind': 'gaussian', 'scales', 'rotations'
    (x, y, z, w), 'opacities'}`` too, so the editor can draw the splats rather than their centres."""
    directory = Path(usd_path).parent.parent / 'preview'
    files = sorted(directory.glob('*.npz')) if directory.is_dir() else []
    if not files:
        return None
    try:
        with np.load(max(files, key=lambda path: path.stat().st_size)) as data:
            display = {'points': np.asarray(data['points'], np.float32).reshape(-1, 3)}
            colours = np.asarray(data['colors'], np.float32) if 'colors' in data else None
            if colours is not None:
                display['colors'] = np.clip(colours.reshape(-1, 3), 0, 1)
            if 'scales' in data and 'rotations' in data and 'opacities' in data:
                display.update(kind='gaussian', scales=np.asarray(data['scales'], np.float32).reshape(-1, 3),
                               rotations=np.asarray(data['rotations'], np.float32).reshape(-1, 4),
                               opacities=np.asarray(data['opacities'], np.float32).reshape(-1))
    except (OSError, ValueError, KeyError):
        return None
    return display


def collision_pieces(usd_path):
    """The collision meshes of a map USD (one per tile), each ``{'vertices', 'faces'}``; empty when it has none."""
    from pxr import Usd, UsdGeom, UsdPhysics, Vt
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return []
    pieces = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], np.float32).reshape(-1, 3)
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], np.int64)
        if not len(points) or not len(indices) or set(counts) != {3}:
            continue  # the editor draws triangles only
        pieces.append({'vertices': points, 'faces': indices.reshape(-1, 3)})
    return pieces


def scale_display(geometry, scale):
    """``geometry`` (collision pieces, or a map display) scaled by ``usd_object.scale``: positions move, the splats'
    axes scale by the mean factor."""
    factors = np.asarray(scale if isinstance(scale, (list, tuple)) else [scale] * 3, np.float32)
    if np.allclose(factors, 1.0):
        return geometry
    if isinstance(geometry, dict):
        scaled = {**geometry, 'points': geometry['points'] * factors}
        if 'scales' in geometry:
            scaled['scales'] = geometry['scales'] * float(np.cbrt(np.prod(factors)))
        return scaled
    return [{**piece, 'vertices': piece['vertices'] * factors} for piece in geometry]


def _tiles(mesh, size=None, limit=400):
    """The collision mesh split into pieces of at most ``size`` metres of footprint (one piece when ``size`` is
    ``None`` or the mesh fits).

    Triangles belong to the piece their centroid falls in, so a piece spans one footprint cell and its convex hull
    follows the scan instead of bridging it. More than ``limit`` pieces grow the size until they fit: a collider per
    piece costs solver work."""
    vertices = np.asarray(mesh['vertices'], dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(mesh['faces'], dtype=np.int64).reshape(-1, 3)
    if size is None or not len(faces):
        return [{'vertices': vertices, 'faces': faces}]
    low, high = vertices[:, :2].min(0), vertices[:, :2].max(0)
    span = np.maximum(high - low, 1e-6)
    size = max(float(size), 1e-3)
    columns, rows = np.ceil(span / size).astype(np.int64)
    while int(columns * rows) > limit:
        size *= 1.2
        columns, rows = np.ceil(span / size).astype(np.int64)
    cell = np.clip(((vertices[faces].mean(1)[:, :2] - low) / size).astype(np.int64), 0, (columns - 1, rows - 1))
    key = cell[:, 1] * int(columns) + cell[:, 0]
    pieces = []
    for value in np.unique(key):
        selected = faces[key == value]
        used = np.unique(selected)
        pieces.append({'vertices': vertices[used], 'faces': np.searchsorted(used, selected)})
    return pieces


def _mesh_geometry(prim, vertices, faces):
    from pxr import Gf, UsdGeom
    prim.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in vertices])
    prim.CreateFaceVertexCountsAttr([3] * len(faces))
    prim.CreateFaceVertexIndicesAttr([int(i) for i in faces.reshape(-1)])
    prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    prim.CreateDoubleSidedAttr(True)
    prim.CreateExtentAttr([Gf.Vec3f(*map(float, vertices.min(0))), Gf.Vec3f(*map(float, vertices.max(0)))])


def _turn(rotations, matrix):
    """Quaternions (x, y, z, w) turned by the rotation part of ``matrix``; unchanged when it is not a rotation."""
    rotation = np.asarray(matrix, np.float64)[:3, :3]
    scale = float(np.cbrt(abs(np.linalg.det(rotation)))) or 1.0
    rotation = rotation / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3):
        return rotations
    trace = float(np.trace(rotation))
    if trace > 3 - 1e-9:
        return rotations
    angle = float(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    length = np.linalg.norm(axis)
    if length < 1e-9:
        return rotations
    x2, y2, z2 = axis / length * np.sin(angle / 2)
    w2 = np.cos(angle / 2)
    x1, y1, z1, w1 = (rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3])
    return np.stack([w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
                     w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
                     w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1,
                     w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1], 1)


# --------------------------------------------------------------------------------------------------- importing

def import_map(directory, name=None, collision='auto', up='auto', scale=None, cell=None, tile=2.0,
               progress=print):
    """Read, align, collide and write the scan in ``directory/source``: returns the ``ASSET.json`` record.

    ``tile`` (metres) is the footprint of one collision piece (see :func:`write_usd`)."""
    from .asset_formats import workspace_path
    directory = Path(directory).resolve()
    source_root = directory / 'source'
    name = name or directory.name
    files = sorted(p for p in source_root.rglob('*')
                   if p.is_file() and not any(part.startswith('.') for part in p.relative_to(source_root).parts))
    scans = [p for p in files if p.suffix.lower() in SCAN_SUFFIXES and scan_kind(p) != 'mesh']
    meshes = [p for p in files if p.suffix.lower() in MESH_SUFFIXES and scan_kind(p) == 'mesh']
    if not scans:
        raise ValueError('没有找到点云或高斯文件：支持 .ply（点云或 3DGS）、.pcd、.las/.laz')
    scan = max(scans, key=lambda p: p.stat().st_size)
    kind = scan_kind(scan)
    progress(f'读取{"高斯" if kind == "gaussian" else "点云"} {scan.name}…')
    gaussians = read_gaussians(scan) if kind == 'gaussian' else None
    points, colours = (gaussians['positions'], gaussians['colours']) if gaussians else read_points(scan)
    if len(points) < 100:
        raise ValueError(f'{scan.name}: 只有 {len(points)} 个点')
    progress(f'找地面并对齐（{len(points)} 个点）…')
    alignment = align(points, up=up, scale=scale, seed=42)
    matrix = alignment['matrix']
    placed = apply(matrix, points)
    mode = collision
    if mode == 'auto':
        mode = 'provided' if meshes else 'heightfield'
    if mode not in COLLISION_MODES:
        raise ValueError(f'未知的碰撞方式 {mode}（可选 {", ".join(COLLISION_MODES)}）')
    if mode == 'provided' and not meshes:
        raise ValueError('碰撞方式 provided 需要同时上传地图网格（OBJ、STL、PLY 或 glTF），或改用 heightfield / mesh')
    progress(f'生成碰撞（{mode}）…')
    collision_mesh, collision_info = None, {'mode': mode}
    if mode == 'provided':
        given = read_mesh(meshes[0])
        collision_mesh = {'vertices': apply(matrix, given['vertices']), 'faces': given['faces']}
        collision_info['source'] = meshes[0].name
    elif mode == 'heightfield':
        field = heightfield(placed, cell=cell or 0.1)
        collision_mesh = {'vertices': field['vertices'], 'faces': field['faces']}
        collision_info.update({key: field[key] for key in ('cell', 'coverage', 'holes_filled', 'extent')})
        if field['ceiling_dropped'] is not None:
            collision_info['ceiling_dropped'] = field['ceiling_dropped']
    elif mode == 'mesh':
        rebuilt = poisson(placed, cell=cell)
        collision_mesh = {'vertices': rebuilt['vertices'], 'faces': rebuilt['faces']}
        collision_info.update(method=rebuilt['method'], points=rebuilt['points'])
    if collision_mesh is not None:
        collision_info['triangles'] = int(len(collision_mesh['faces']))
    if gaussians is not None:
        appearance = {'gaussians': {**gaussians, 'positions': placed,
                                    'rotations': _turn(gaussians['rotations'], matrix),
                                    'scales': gaussians['scales'] * float(alignment['scale'])}}
    else:
        # A point cloud has no surface of its own: show the reconstruction, or the collision it produced.
        surface = collision_mesh
        if mode in ('none', 'heightfield'):
            try:
                # The picture wants a surface like the scan, not the collision grid: its own voxel size, clipped
                # to the scan.
                rebuilt = poisson(placed, cell=min(cell or 0.05, 0.1), bounds=_scan_bounds(placed))
                surface = {'vertices': rebuilt['vertices'], 'faces': rebuilt['faces']}
            except (RuntimeError, ValueError):
                surface = collision_mesh or heightfield(placed, cell=cell or 0.1)
        appearance = {'mesh': {'vertices': surface['vertices'], 'faces': surface['faces']},
                      'colors': _vertex_colours(surface['vertices'], placed, colours) if colours is not None else None}
    progress('写 USD…')
    target = directory / 'usd' / f'{name}.usda'
    written = write_usd(target, appearance, collision_mesh, name=name, tile=tile)
    if written['collision_pieces'] > 1:
        collision_info['pieces'] = written['collision_pieces']
    preview = directory / 'preview' / f'{name}.npz'
    preview.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(preview, **_preview_arrays(placed, colours, gaussians, matrix))
    counts = {'points': int(len(points))}
    if gaussians is not None:
        counts.update(gaussians=int(len(points)), sh_degree=int(gaussians['degree']))
    record = {'source': [workspace_path(scan)] + ([workspace_path(meshes[0])] if mode == 'provided' else []),
              'kind': 'map', 'format': kind, 'tool': 'shared.scan_map',
              'usd': workspace_path(target), 'preview': workspace_path(preview), 'counts': counts,
              'alignment': {key: alignment[key] for key in ('up', 'normal', 'tilt', 'inliers', 'ground',
                                                            'scale', 'extent')}
              | {'transform': [[round(float(v), 8) for v in row] for row in matrix]},
              'collision': collision_info, 'bounds': written['bounds'], 'size': written['size']}
    return record


def _scan_bounds(points, margin=0.1):
    """The box a reconstruction may bulge into: the scan's 0.5-99.5 percentile extent, plus a tenth of it."""
    low, high = np.percentile(points, [0.5, 99.5], axis=0)
    pad = np.maximum((high - low) * margin, 0.05)
    return [[float(v) for v in low - pad], [float(v) for v in high + pad]]


def _preview(placed, colours, cap=PREVIEW_POINTS):
    """A thinned copy of the map's points for the editor."""
    index = _preview_index(len(placed), cap)
    points = np.asarray(placed[index], np.float32)
    return points, None if colours is None else np.clip(np.asarray(colours, np.float32)[index], 0, 1)


def _preview_index(count, cap):
    return np.arange(count) if count <= cap else np.linspace(0, count - 1, cap).astype(np.int64)


def _preview_arrays(placed, colours, gaussians, matrix):
    """What the editor draws: the points and their colours, and for a Gaussian map also what makes a splat —
    metres-scale axes, the turn (x, y, z, w) and the opacity, thinned to the same points."""
    cap = PREVIEW_POINTS if gaussians is None else min(PREVIEW_POINTS, PREVIEW_GAUSSIANS)
    index = _preview_index(len(placed), cap)
    arrays = {'points': np.asarray(placed[index], np.float32)}
    if colours is not None:
        arrays['colors'] = np.clip(np.asarray(colours, np.float32)[index], 0, 1)
    if gaussians is not None:
        arrays.update(kind='gaussian', scales=np.asarray(gaussians['scales'], np.float32)[index],
                      rotations=np.asarray(_turn(gaussians['rotations'], matrix), np.float32)[index],
                      opacities=np.asarray(gaussians['opacities'], np.float32)[index])
    return arrays


def _vertex_colours(vertices, points, colours):
    """Each vertex takes the colour of its nearest scan point (a surface keeps the scan's colours)."""
    import trimesh
    tree = trimesh.PointCloud(np.asarray(points, np.float64)).kdtree
    _, index = tree.query(np.asarray(vertices, np.float64), k=1)
    return np.clip(np.asarray(colours, np.float32)[index], 0, 1)
