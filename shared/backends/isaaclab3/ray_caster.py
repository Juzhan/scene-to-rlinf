"""A height scanner that hits only its target meshes, also ones that are per environment (a scanned map), and leaves
the scene's shared shape BVH to the cameras.

Newton's ray query selects shapes by world, not by mesh: a ray of environment ``i`` hits every shape in the BVH of
world ``i`` (the robot carrying the sensor included) and the global world. Isaac Lab's Newton ray caster therefore
offers either the global world alone (``global_world_only``: terrain and ground planes only) or everything in the
environment; and to reach colliders it widens the model's one shape BVH to collision shapes, which the Warp cameras
render from too -- a map's hidden collision tiles then cover its Gaussians in every camera image.

:class:`TargetedRayCaster` builds a BVH of its own over just its targets, on a shallow copy of the model (the shapes'
data is shared, the BVH fields are not), refits it in its update and casts there; the shared BVH keeps the visible
shapes only.
"""
import copy
import re

import newton
import warp as wp
from isaaclab_newton.sensors.ray_caster.newton_raycast_sensor import (NewtonRaycastSensor, NewtonRaycastSensorData,
                                                                      RayCaster, _resolve_bvh_hits_kernel)

TARGET = 1  # the stand-in shape flag marking a target in the scanner's own copy of the model


def target_patterns(prim_paths):
    """Regular expressions of the shapes under each target prim (``{ENV_REGEX_NS}`` for every environment)."""
    patterns = []
    for path in prim_paths:
        escaped = re.escape(path).replace(re.escape('{ENV_REGEX_NS}'), '/World/envs/env_[^/]+')
        patterns.append(re.compile(f'^{escaped}(/.*)?$'))
    return patterns


class TargetedRayCaster(RayCaster):
    """Newton's ray caster that reads only the shapes under ``cfg.mesh_prim_paths`` (in any environment)."""

    def __init__(self, cfg):
        # NewtonRaycastSensor.__init__ without widening the shared BVH to collision shapes.
        if cfg.max_distance <= 0.0:
            raise ValueError(f'max_distance must be positive, received {cfg.max_distance}.')
        super(NewtonRaycastSensor, self).__init__(cfg)
        self._data = NewtonRaycastSensorData()
        self._graph = None

    def _initialize_impl(self):
        super()._initialize_impl()
        model = self.backend.model
        patterns = target_patterns(self.cfg.mesh_prim_paths)
        mask = [TARGET if any(pattern.match(str(label)) for pattern in patterns) else 0 for label in model.shape_label]
        if not any(mask):
            raise RuntimeError(f'{self.cfg.prim_path}: no collision shape under {list(self.cfg.mesh_prim_paths)} '
                               'to cast rays at')
        self._targets = copy.copy(model)
        self._targets.shape_flags = wp.array(mask, dtype=wp.int32, device=model.device)
        self._targets.bvh_build_shapes(self.backend.state_0, shape_flags=TARGET)

    def _launch_raycast(self):
        self._update_ray_infos(self._is_outdated)
        self._targets.bvh_refit_shapes(self.backend.state_0)  # a target may move (a kinematic body)
        newton.intersect_ray(self._targets, ray_origins=self._ray_starts_w_flat,
                             ray_directions=self._ray_directions_w_flat, ray_worlds=self._ray_worlds,
                             enable_global_world=True, out_dist=self._hit_dist, out_normal=self._hit_normal)
        wp.launch(_resolve_bvh_hits_kernel, dim=(self._num_envs, self.num_rays),
                  inputs=[self._is_outdated, self._ray_starts_w, self._ray_directions_w, self._hit_dist,
                          self._hit_normal, float(self.cfg.max_distance), self.ray_cast_drift.warp],
                  outputs=[self._data._ray_hits_w, self._data._ray_distances, self._data._ray_normals_w],
                  device=self._device)
