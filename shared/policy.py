"""What policy.py builds networks with: ``mlp`` for a plain network and ``flat`` to join inputs.

A layer's ``forward(obs)`` returns a Tensor, or a dict of Tensors when its result has parts the next layer reads by
name::

    def forward(self, obs: UpperObs) -> dict:
        return {'goal': goal,        # [B, 3] 目标位置（m，环境坐标）
                'heading': heading}  # [B, 1] 目标朝向（rad）

and the next layer reads ``obs.upper.goal``. The keys label the editor's arrow between the layers, the comment after
each entry (shape and meaning) is their tooltip; observation.py reads both from the source, and sizes a comment does
not give are measured on the first step. The trained layer returns its actions as one Tensor.
"""
import torch
from torch import nn


def mlp(*sizes, activation=nn.ELU):
    """``mlp(256, 128, 12)``: hidden layers of 256 and 128 units with ``activation`` between them and 12 outputs.
    The input size is taken from the first batch (LazyLinear), so concatenate whatever the layer reads."""
    if len(sizes) < 1:
        raise ValueError('mlp needs at least the output size')
    layers = []
    for size in sizes[:-1]:
        layers += [nn.LazyLinear(size), activation()]
    return nn.Sequential(*layers, nn.LazyLinear(sizes[-1]))


def flat(*tensors):
    """Concatenate [B, ...] tensors into [B, features] (each flattened after the batch axis)."""
    return torch.cat([tensor.flatten(1) for tensor in tensors], -1)

def flatten_obs(obs):
    """Every tensor field of a typed observation view, flattened and concatenated, in declaration order.

    Presets read inputs by what scene.yaml selects instead of by name. Quaternions become six numbers (the first two
    columns of the rotation matrix), which curve continuously through the double cover a wxyz quaternion has, so a
    network never sees the sign flip at the same orientation."""
    pieces = []
    for name, value in _fields(obs):
        if isinstance(value, torch.Tensor):
            number = value
            if _orientation(name) and number.shape[-1] == 4:  # a wxyz quaternion (with a time axis under history too)
                number = _rotation_columns(number)
            pieces.append(number.flatten(1) if number.is_floating_point() else number.flatten(1).float())
        elif value is not None and not callable(value):
            pieces.append(flatten_obs(value))
    if not pieces:
        raise ValueError('这个观察里没有可展平的张量：先在 scene.yaml 里给这一层选输入')
    return torch.cat(pieces, -1)


def _fields(obs):
    """``(name, value)`` of an observation in declaration order. A typed view (observation.py) reads lazily, so its
    fields are its annotations, not its ``__dict__``; an untyped view lists the next level of what it can read."""
    from shared.assembly.objects import ObjectView
    if isinstance(obs, ObjectView):
        names = []
        for klass in reversed(type(obs).__mro__):
            names += [name for name in getattr(klass, '__annotations__', {}) if name not in names]
        if not names:
            prefix = obs._prefix
            names = sorted({path[len(prefix):].split('.')[0] for path in obs._paths if path.startswith(prefix)})
        return [(name, getattr(obs, name)) for name in names]
    return list(vars(obs).items())


def _orientation(name):
    return name == 'orientation' or name.endswith(('_orientation', 'quaternion', '_quat'))


# Camera outputs (shared/backends: the camera factory's data_types) read as images: [B, H, W, C], or [B, T, H, W, C]
# with history. Decided by name, so the network is built before it sees a batch and a checkpoint loads into it.
IMAGE_FIELDS = frozenset({'rgb', 'rgba', 'depth', 'distance_to_image_plane', 'distance_to_camera', 'normals',
                          'semantic_segmentation', 'instance_segmentation_fast', 'instance_id_segmentation_fast'})


def input_kind(name):
    """``'image'`` for a camera output (encoded by a convolution), ``'vector'`` for anything else (flattened)."""
    return 'image' if name in IMAGE_FIELDS else 'vector'


def field_paths(obs_type, prefix=''):
    """Dotted paths of a generated observation type's tensor fields (``robot.joint_position``), declaration order."""
    paths = []
    for klass in reversed(getattr(obs_type, '__mro__', ())):
        for name, annotation in getattr(klass, '__annotations__', {}).items():
            path = prefix + name
            if any(existing == path or existing.startswith(path + '.') for existing in paths):
                continue
            if isinstance(annotation, type) and hasattr(annotation, '__annotations__') and annotation is not torch.Tensor:
                paths += field_paths(annotation, path + '.')
            else:
                paths.append(path)
    return paths


class ImageEncoder(nn.Module):
    """A camera image to ``features`` numbers: three convolutions (the Atari network's), pooled to 4 × 4.

    Takes ``[B, H, W, C]`` (or ``[B, T, H, W, C]``, the frames stacked as channels); uint8 colours are scaled to
    0–1 and non-finite depth (no hit) becomes 0. Images of at least 36 × 36 pixels."""

    def __init__(self, features=128):
        super().__init__()
        self.net = nn.Sequential(nn.LazyConv2d(32, 8, stride=4), nn.ELU(), nn.Conv2d(32, 64, 4, stride=2), nn.ELU(),
                                 nn.Conv2d(64, 64, 3, stride=1), nn.ELU(), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                 nn.Linear(64 * 16, features), nn.ELU())

    def forward(self, image):
        if image.dtype == torch.uint8:
            image = image.float() / 255
        image = torch.nan_to_num(image.float(), nan=0., posinf=0., neginf=0.)
        if image.ndim == 5:  # frames of a history: one stack of channels
            image = image.permute(0, 2, 3, 1, 4).flatten(3)
        if image.ndim != 4:
            raise ValueError(f'图像输入应为 [B, H, W, C]（带历史时 [B, T, H, W, C]），收到 {tuple(image.shape)}')
        return self.net(image.permute(0, 3, 1, 2))


POSITIONS = ('position', 'positions')  # a field read in the environment frame: a point (or points, [..., 3])
VECTORS = ('linear_velocity', 'angular_velocity', 'direction')  # a free vector in the environment frame
DOWN = (0., 0., -1.)


class ObsNet(nn.Module):
    """The network a layer gets without writing one: every input of its observation type, each by its kind.

    Numbers (joint positions, velocities, a target's position) are flattened and joined, orientations as six
    continuous numbers; every camera image goes through its own ``ImageEncoder``. The joined features then pass
    ``hidden`` fully connected layers to ``outputs`` numbers. ``ObsNet(PolicyObs, config.hidden_dims, actions)``.

    ``body`` (an entity, e.g. the robot the layer drives) reads the scene as that body sees it: other things'
    positions relative to it and every velocity and direction in its frame, its own orientation as the gravity
    direction it feels (its own position and heading in the scene are dropped). A walking robot does not have to
    learn the coordinate transform first; it needs ``<body>.position`` and ``<body>.orientation`` among the inputs."""

    def __init__(self, obs_type, hidden, outputs, image_features=128, body=None):
        super().__init__()
        self.paths = field_paths(obs_type)
        if not self.paths:
            raise ValueError(f'{getattr(obs_type, "__name__", obs_type)} 没有输入：先在 scene.yaml 里给这一层选输入')
        self.body = body
        if body is not None:
            missing = [f'{body}.{field}' for field in ('position', 'orientation') if f'{body}.{field}' not in self.paths]
            if missing:
                raise ValueError(f'以 {body} 为参照（ObsNet body）：输入里还要选 {"、".join(missing)}')
        self.images = nn.ModuleDict({path.replace('.', '__'): ImageEncoder(image_features)
                                     for path in self.paths if input_kind(path.rsplit('.', 1)[-1]) == 'image'})
        self.head = mlp(*hidden, outputs)

    def forward(self, obs):
        pieces = []
        frame = None
        if self.body is not None:
            seen = getattr(obs, self.body)
            frame = (seen.position, seen.orientation)
        for path in self.paths:
            value = obs
            for part in path.split('.'):
                value = getattr(value, part)
            key = path.replace('.', '__')
            if key in self.images:
                pieces.append(self.images[key](value))
            elif isinstance(value, torch.Tensor):
                entity, _, name = path.rpartition('.')
                number = _seen_from(frame, entity == self.body, name, value) if frame is not None else None
                if number is None:
                    number = _rotation_columns(value) if _orientation(name) and value.shape[-1] == 4 else value
                pieces.append(number.flatten(1) if number.is_floating_point() else number.flatten(1).float())
        return self.head(torch.cat(pieces, -1))


def _seen_from(frame, own, name, value):
    """An input as the reference body sees it (``frame``: its position and wxyz orientation), or None to keep it.
    ``own``: a field of the body itself. A time axis (history) is broadcast over."""
    position, orientation = frame
    if value.ndim == 3 and value.shape[-1] in (3, 4) and name not in ('frame_positions',):
        position, orientation = position[:, None], orientation[:, None]  # [B, T or N, ...]
    if name in POSITIONS and value.shape[-1] == 3:
        if own:
            return value[..., :0]  # its place in the scene says nothing it can act on: dropped
        return inverse_rotate(value - position, orientation)
    if name in VECTORS and value.shape[-1] == 3:
        return inverse_rotate(value, orientation)
    if _orientation(name) and value.shape[-1] == 4:
        if own:  # the gravity direction it feels: its tilt, without its heading in the scene
            return inverse_rotate(value.new_tensor(DOWN).expand(value.shape[:-1] + (3,)), value)
        conjugate = orientation * orientation.new_tensor((1., -1., -1., -1.))
        return _rotation_columns(quaternion_multiply(conjugate, value))
    return None


def quaternion_multiply(a, b):
    """``a * b`` of wxyz quaternions (broadcasting)."""
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.linalg.cross(av, bv, dim=-1)), -1)


def _rotation_columns(quaternion):
    """``[B, 6]``: the first two columns of a wxyz quaternion's rotation matrix."""
    norm = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = norm.unbind(-1)
    columns = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z),
               2 * (x * y - w * z), 1 - 2 * (x * x + z * z),
               2 * (x * z + w * y), 2 * (y * z - w * x))
    return torch.stack(columns, -1)


def inverse_rotate(vector, quaternion):
    """Rotate ``vector`` into the frame of a wxyz ``quaternion`` (broadcasting over the batch axis)."""
    xyz = quaternion[..., 1:]
    cross = 2 * torch.linalg.cross(xyz, vector, dim=-1)
    return vector - quaternion[..., :1] * cross + torch.linalg.cross(xyz, cross, dim=-1)


def yaw(quaternion):
    """Heading about +Z in radians, shape (..., ); wxyz quaternion."""
    w, x, y, z = quaternion.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def relative_goal(position, quaternion, goal_position, goal_heading):
    """Goal position and heading error in the robot frame: ``(relative [..., 3], error [..., 1])``."""
    heading = yaw(quaternion)
    offset = goal_position - position
    c, s = heading.cos(), heading.sin()
    relative = torch.stack((c * offset[..., 0] + s * offset[..., 1],
                            -s * offset[..., 0] + c * offset[..., 1], offset[..., 2]), -1)
    difference = goal_heading - heading
    wrapped = (difference + torch.pi) % (2 * torch.pi)
    error = torch.where((wrapped == 0) & (difference > 0), torch.pi, wrapped - torch.pi)
    return relative, error.unsqueeze(-1)
