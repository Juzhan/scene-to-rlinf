"""Default preview camera: frame environment 0's authored scene, close but whole.

``view``/``record`` use this only when neither ``--camera-eye`` nor ``--camera-target`` is
given. The extent is read from the scene description (no simulator): robots and objects (with a
margin around their roots), abstract points and regions at their authored poses; terrain, lights,
sensors and global entities are left out, so a large ground does not push the camera away. The
camera looks down 35° at the extent's centre, from the side (of a few tried) that lets it come
nearest, at the nearest distance from which every point is inside the picture (the viewers' 45°
vertical field of view, 16:9).
A scene of robots only is followed (the camera moves with the first robot's root); one with
objects, regions or targets is framed where they are and stays. Each backend applies the result
with its own viewer (Newton visualizer, MuJoCo camera).
"""
import math

from .spec import Abstract

ELEVATION = 35.  # Degrees the camera looks down.
# Directions (azimuth, degrees, of the eye seen from the centre) tried in this order; the nearest wins, an earlier one
# on a near tie: from the front (-y) first. A region is usually square to the axes, and seen square on it needs the
# camera nearest.
AZIMUTHS = (-90, 0, 180, 90, -60, -120, -30, -150, 30, 150, 60, 120)
MINIMUM_DISTANCE = 2.5
MARGIN = .4  # Metres around a robot's or object's root: a pose is a root, not the body's extent.
HEIGHT = .5  # A robot's or object's top above its root, roughly.
VERTICAL_FOV = 45.  # Degrees, Newton's viewer and MuJoCo's free camera.
ASPECT = 16 / 9
FILL = 1.08  # A little room around what is framed.


def _points(description):
    from .catalog import _ASSETS, entity_category
    robots, points, others = [], [], False
    for path, (node, pose) in description.index().items():
        position = tuple(pose.position)
        if isinstance(node, Abstract):
            if node.mount is not None:
                continue  # Follows a body; its authored pose is relative to that root.
            others = True
            if node.shape in ('rectangle', 'box'):
                half = [value / 2 for value in node.size[:2]]
                points += [(position[0] + x, position[1] + y, position[2])
                           for x in (-half[0], half[0]) for y in (-half[1], half[1])]
            else:
                points.append(position)
            continue
        if not node.factory or node.scope == 'global' or node.mount is not None:
            continue
        capabilities = _ASSETS.get(node.factory, (None, None, []))[2]
        category = entity_category(capabilities, node.kind, node.factory)
        if category in ('robot', 'object'):
            x, y, z = position
            points += [(x + dx, y + dy, z) for dx in (-MARGIN, MARGIN) for dy in (-MARGIN, MARGIN)]
            points.append((x, y, z + HEIGHT))
            if category == 'robot':  # Native scene key, the same rule for every backend.
                robots.append((path.removeprefix(description.root.name + '/').replace('/', '__'), position))
            else:
                others = True
    return robots, points, others


def _distance(points, centre, direction):
    """The nearest distance from ``centre`` along ``direction`` at which every point is in the picture."""
    norm = math.hypot(*direction)
    forward = [-d / norm for d in direction]  # eye -> centre
    right = [forward[1], -forward[0], 0.]
    length = math.hypot(*right)
    right = [r / length for r in right]
    up = [right[1] * forward[2] - right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2],
          right[0] * forward[1] - right[1] * forward[0]]
    tan_v = math.tan(math.radians(VERTICAL_FOV) / 2)
    tan_h = tan_v * ASPECT
    need = 0.
    for point in points:
        q = [p - c for p, c in zip(point, centre)]
        dot = lambda axis: sum(a * b for a, b in zip(q, axis))
        across, height, depth = dot(right), dot(up), dot(forward)
        need = max(need, abs(across) / tan_h - depth, abs(height) / tan_v - depth)
    return max(MINIMUM_DISTANCE, FILL * need)


def preview_camera(description):
    """``eye``/``lookat`` (metres) and ``follow`` (robot scene key or None); empty without content.

    With ``follow`` the coordinates are relative to that robot's authored root position,
    otherwise to environment 0's origin, as the explicit preview options are."""
    robots, points, others = _points(description)
    if not points:
        return {}
    centre = [(min(axis) + max(axis)) / 2 for axis in zip(*points)]
    rise = math.tan(math.radians(ELEVATION))
    best = None
    for azimuth in AZIMUTHS:
        direction = (math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth)), rise)
        distance = _distance(points, centre, direction)
        if best is None or distance < best[0] / 1.02:
            best = (distance, direction)
    distance, direction = best
    norm = math.hypot(*direction)
    eye = [c + distance * d / norm for c, d in zip(centre, direction)]
    follow, origin = (robots[0] if robots and not others else (None, (0., 0., 0.)))
    relative = lambda point: tuple(round(p - o, 4) for p, o in zip(point, origin))
    return {'eye': relative(eye), 'lookat': relative(centre), 'follow': follow}


def complete_viewer(viewer, description):
    """The preview viewer with the default framing unless the user placed the camera."""
    if viewer is None or {'eye', 'lookat'} & viewer.keys():
        return viewer
    return {**viewer, **preview_camera(description)}
