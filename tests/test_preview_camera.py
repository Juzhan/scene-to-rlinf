"""Default preview camera framing from the scene description, without a simulator."""
import math

from shared.assembly.framing import complete_viewer, preview_camera
from shared.assembly.layout import world_spec_from_config


def world(*entities, tmp_path):
    return world_spec_from_config({"schema_version": 1, "name": "world", "entities": list(entities)},
                                  directory=tmp_path)


def at(name, factory, position, **fields):
    return {"name": name, "factory": factory, "pose": {"position": list(position)}, **fields}


def _inside(camera, point):
    """Whether a point (same frame as the camera) is in the 45° x 16:9 picture."""
    eye, lookat = camera["eye"], camera["lookat"]
    forward = [l - e for l, e in zip(lookat, eye)]
    norm = math.hypot(*forward)
    forward = [f / norm for f in forward]
    right = [forward[1], -forward[0], 0.]
    right = [r / math.hypot(*right) for r in right]
    up = [right[1] * forward[2] - right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2],
          right[0] * forward[1] - right[1] * forward[0]]
    q = [p - e for p, e in zip(point, eye)]
    dot = lambda axis: sum(a * b for a, b in zip(q, axis))
    tan_v = math.tan(math.radians(22.5))
    return dot(forward) > 0 and abs(dot(up)) <= tan_v * dot(forward) + 1e-6 and \
        abs(dot(right)) <= tan_v * 16 / 9 * dot(forward) + 1e-6


def test_framing_sees_robot_objects_and_areas_whole_and_close_but_not_ground(tmp_path):
    description = world(
        at("robot", "go2", (0., 0., .4), kind="robot"),
        at("ground", "ground_plane", (0., 0., 0.)),
        at("cube", "dex_cube", (4., 0., .05)),
        {"name": "goal", "kind": "abstract", "shape": "rectangle", "size": [2., 2.],
         "pose": {"position": [0., 6., 0.]}},
        tmp_path=tmp_path)
    camera = preview_camera(description)
    assert camera["follow"] is None  # objects and a region: framed where they are, not following the robot
    corners = [(0, 0, .4), (4, 0, .05), (-1, 5, 0), (1, 7, 0), (-1, 7, 0), (1, 5, 0)]
    assert all(_inside(camera, point) for point in corners)
    assert camera["eye"][2] > camera["lookat"][2]
    # nearer than the bounding sphere's 2.2 radii the old framing kept
    reach = max(math.dist(camera["lookat"], point) for point in corners)
    assert math.dist(camera["eye"], camera["lookat"]) < 2.2 * reach


def test_a_robot_alone_is_followed_and_a_small_scene_keeps_a_minimum_distance(tmp_path):
    camera = preview_camera(world(at("robot", "go2", (1., 0., .4), kind="robot"), tmp_path=tmp_path))
    assert camera["follow"] == "robot" and camera["lookat"][:2] == (0., 0.)
    assert math.isclose(math.dist(camera["eye"], camera["lookat"]), 2.5, abs_tol=1e-3)
    camera = preview_camera(world(at("cube", "dex_cube", (1., 0., 0.)), tmp_path=tmp_path))
    assert camera["follow"] is None and camera["lookat"][:2] == (1., 0.)
    assert preview_camera(world(at("ground", "ground_plane", (0., 0., 0.)), tmp_path=tmp_path)) == {}


def test_explicit_camera_options_are_kept(tmp_path):
    description = world(at("robot", "go2", (0., 0., .4), kind="robot"), tmp_path=tmp_path)
    assert complete_viewer(None, description) is None
    explicit = {"resolution": (640, 480), "eye": (1., 2., 3.)}
    assert complete_viewer(explicit, description) == explicit
    assert complete_viewer({"resolution": (640, 480)}, description)["follow"] == "robot"

import pytest  # noqa: E402 - collection marker

pytestmark = pytest.mark.group_core  # runs in the [core] dependency group
