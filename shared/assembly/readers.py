"""Bind common scene information; backends provide only physical tensor readers."""
import torch
from .targets import target_catalog
from .abstract import mounted_pose, tensor_field
from .robot import FRAME_FIELDS, frame_observations


def bind_common(env, settings, path, *, bind_physical, bind_sampled_target, robots=None):
    targets = target_catalog(settings)
    frame = frame_observations(settings.get('_robot_frames') or {}).get(path)
    if frame is not None:
        # A named robot frame is read through the backend's robot interface, like frame_pose.
        robot, name, field = frame
        kinematics = robots(robot)
        index = FRAME_FIELDS.index(field)
        return lambda: kinematics.frame_pose(name)[index]
    if path in targets:
        value = targets[path][0]
        if isinstance(value, dict) and value['commanded']:
            return bind_sampled_target(value)
        if isinstance(value, dict):
            # A mounted abstract entity follows its entity's root, one of its bodies (a robot's link, read through the
            # robot interface like frame_pose), or another abstract entity (read the same way, wherever its pose comes
            # from); a reading only, composed from the backend's physical readers.
            if value.get('mount_body'):
                kinematics = robots(value['mount'])
                body = value['mount_body']
                return lambda: tensor_field(mounted_pose(*kinematics.frame_pose(body), value['pose']), value['field'])

            def followed(field):
                key = value['mount'] + '.' + field
                if key in targets:
                    return bind_common(env, settings, key, bind_physical=bind_physical,
                                       bind_sampled_target=bind_sampled_target, robots=robots)
                return bind_physical(key)
            position, orientation = followed('position'), followed('orientation')
            return lambda: tensor_field(mounted_pose(position(), orientation(), value['pose']), value['field'])
        return lambda: torch.tensor(value, device=env.device, dtype=torch.float32).expand(env.num_envs, -1)
    if path == 'simulation.step_dt':
        return lambda: torch.full((env.num_envs, 1), env.step_dt, device=env.device)
    if path == 'simulation.time':
        return lambda: env.episode_length_buf[:, None] * env.step_dt
    if path.split('.')[0] in settings.get('control', {}).get('components', {}):
        role, field, *suffix = path.split('.')
        # input, output, previous_output, or an entry of a layer returning a dict
        if suffix:
            if field != 'input':
                raise ValueError(f'Component output is a tensor: {path}')
            return lambda: env._assembly_control_chain.read(role, 'input')['.'.join(suffix)]
        return lambda: env._assembly_control_chain.read(role, field)
    return bind_physical(path)
