"""Backend-neutral domain randomization declared in an environment's ``init_params``.

``env.train.init_params.randomization`` (evaluation follows it unless ``env.eval`` names its own)
maps scene entities to physical properties; each backend's ``randomization`` hook binds them to
its native event terms::

    randomization:
      cube:
        mass: {scale: [0.5, 2.0]}            # or add / abs; optional bodies: [link, ...]
        friction: [0.4, 1.2]                 # sliding friction of every collision shape
      robot:
        mass: {bodies: [base], add: [-1.0, 3.0]}
        com: {bodies: [base], x: [-0.03, 0.03], y: [-0.03, 0.03]}
        push: {interval_s: [8, 12], velocity: {x: [-0.5, 0.5], y: [-0.5, 0.5]}}
        actuator: {stiffness: [0.5, 1.0], damping: [0.5, 1.5], distribution: log_uniform}
        latency: {steps: [0, 2], time_constant_s: [0.1, 0.2]}
      ball:
        observation_noise:
          position: {bias: 0.003, drift: 0.004, drift_time: 2.0, white: 0.001}

Mass, centre of mass, friction and actuator gains are sampled once per environment when it is
created; pushes add a sampled root velocity at random intervals. Mass changes scale the inertia by
the same ratio. Friction is the entity's coefficient as a PhysX material: against a friction-1
partner the pair gets :func:`unit_contact_friction` of it under the scene's
``simulation.physics_material.friction_combine_mode``.

``actuator`` scales a robot's joint stiffness and damping (its PD gains: soft, sagging servos).
``latency`` delays a driven robot's joint targets by a whole number of the policy's decision steps,
drawn per environment at every reset, so the policy acts on what it saw that many steps earlier.
Its optional ``time_constant_s`` then passes the delayed targets through a first-order lag at the
physics rate (time constant drawn per environment at every reset): a servo that eases toward each
new target, as a position-controlled arm with its own trajectory planner does.
``observation_noise`` is a sensor model on what the policy layers read (``<entity>.<quantity>``,
never the Task): per element a bias drawn at every reset, a slow drift (an Ornstein-Uhlenbeck
process with standard deviation ``drift`` and time constant ``drift_time`` seconds) and white
noise drawn at every decision, each a standard deviation in the quantity's unit. Nothing here
imports a simulator.
"""
from dataclasses import dataclass, field
from math import isfinite

PROPERTIES = ('mass', 'friction', 'com', 'push', 'actuator', 'latency', 'observation_noise')
# Properties applied by the shared policy runtime or the control chain, not by a native event term.
ACTUATOR_GAINS = ('stiffness', 'damping')
NOISE_TERMS = ('bias', 'drift', 'drift_time', 'white')
OPERATIONS = ('scale', 'add', 'abs')
DISTRIBUTIONS = ('uniform', 'log_uniform')
VELOCITY_AXES = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
COM_AXES = ('x', 'y', 'z')
# PhysX friction of a material against the default friction-1 material, per combine mode.
COMBINE = {'average': lambda value: (value + 1) / 2, 'min': lambda value: min(value, 1.),
           'multiply': lambda value: value, 'max': lambda value: max(value, 1.)}


@dataclass
class Randomization:
    """One property of one entity; ``key`` is the backend scene key of ``path``.

    Not frozen: Isaac Lab's configclass rewrites fields of the settings it copies."""
    path: str
    key: str
    property: str
    bodies: tuple = ()
    operation: str = 'abs'
    distribution: str = 'uniform'
    range: tuple = ()
    axes: dict = field(default_factory=dict)
    interval_s: tuple = ()


def _range(where, value, *, positive=False):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x) for x in value)):
        raise ValueError(f'{where}: expected [low, high] finite numbers, got {value!r}')
    low, high = float(value[0]), float(value[1])
    if high < low:
        raise ValueError(f'{where}: high {high} is below low {low}')
    if positive and low <= 0:
        raise ValueError(f'{where}: values must be positive, got {value!r}')
    return low, high


def _bodies(where, value):
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(b, str) and b for b in value):
        raise ValueError(f'{where}.bodies: list body names explicitly')
    if any(set(b) & set('.*[]()+?\\|^$') for b in value):
        raise ValueError(f'{where}.bodies: name each body; patterns are not accepted')
    return tuple(value)


def _axes(where, value, names):
    if not isinstance(value, dict) or not value or value.keys() - set(names):
        raise ValueError(f'{where}: expected a mapping of {list(names)} to [low, high]')
    return {axis: _range(f'{where}.{axis}', value[axis]) for axis in names if axis in value}


def _steps(where, value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in value) or value[1] < value[0]):
        raise ValueError(f'{where}: expected [low, high] whole numbers of decision steps (0 or more), got {value!r}')
    return int(value[0]), int(value[1])


def _noise(where, value):
    """{quantity: {bias, drift, drift_time, white}} with nonnegative standard deviations."""
    if not isinstance(value, dict) or not value:
        raise ValueError(f'{where}: map the quantities the policy reads (e.g. position) to their noise')
    result = {}
    for quantity, terms in value.items():
        place = f'{where}.{quantity}'
        if not isinstance(quantity, str) or not quantity.isidentifier():
            raise ValueError(f'{place}: name one quantity of the entity, such as position')
        if not isinstance(terms, dict) or not terms or terms.keys() - set(NOISE_TERMS):
            raise ValueError(f'{place}: expected some of {list(NOISE_TERMS)}')
        numbers = {}
        for term, number in terms.items():
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not isfinite(number) or number < 0:
                raise ValueError(f'{place}.{term}: expected a nonnegative number, got {number!r}')
            numbers[term] = float(number)
        if numbers.get('drift') and not numbers.get('drift_time'):
            raise ValueError(f'{place}: a drift needs drift_time (seconds it takes to wander)')
        result[quantity] = numbers
    return result


def _entity(name, index, root):
    if not isinstance(name, str) or not name:
        raise ValueError(f'randomization: entity names must be strings, got {name!r}')
    path = name if name.startswith(root + '/') else f'{root}/{name.replace(".", "/")}'
    if path not in index:
        raise ValueError(f'randomization.{name}: unknown entity {path}')
    node = index[path][0]
    if not node.factory or getattr(node, 'kind', None) in ('abstract', 'sensor'):
        raise ValueError(f'randomization.{name}: only physical entities (robots and objects) can be randomized')
    return path, path.removeprefix(root + '/').replace('/', '__')


def resolve(spec, description):
    """Validate a declaration against the scene; returns a tuple of :class:`Randomization`."""
    if spec is None:
        return ()
    if not isinstance(spec, dict):
        raise ValueError('randomization must map entity names to properties')
    index, root = description.index(), description.root.name
    result = []
    for name, properties in spec.items():
        where = f'randomization.{name}'
        if not isinstance(properties, dict) or not properties or properties.keys() - set(PROPERTIES):
            raise ValueError(f'{where}: expected a mapping with some of {list(PROPERTIES)}')
        # Observation noise is about what the policy reads, so any entity (an abstract one too); the rest are physical.
        path, key = (_entity_any if properties.keys() == {'observation_noise'} else _entity)(name, index, root)
        for prop, value in properties.items():
            place = f'{where}.{prop}'
            if prop == 'friction':
                result.append(Randomization(path, key, prop, range=_range(place, value)))
                if result[-1].range[0] < 0:
                    raise ValueError(f'{place}: friction must be nonnegative')
                continue
            if not isinstance(value, dict):
                raise ValueError(f'{place}: expected a mapping')
            if prop in ('actuator', 'latency') and not _driven(index[path][0]):
                raise ValueError(f'{place}: only a robot driven by the policy has {prop}')
            if prop == 'actuator':
                if not value.keys() & set(ACTUATOR_GAINS) or value.keys() - {*ACTUATOR_GAINS, 'distribution'}:
                    raise ValueError(f'{place}: give scale ranges for some of {list(ACTUATOR_GAINS)}, optional distribution')
                distribution = value.get('distribution', 'uniform')
                if distribution not in DISTRIBUTIONS:
                    raise ValueError(f'{place}.distribution must be one of {list(DISTRIBUTIONS)}')
                result.append(Randomization(path, key, prop, operation='scale', distribution=distribution,
                                            axes={gain: _range(f'{place}.{gain}', value[gain], positive=True)
                                                  for gain in ACTUATOR_GAINS if gain in value}))
                continue
            if prop == 'latency':
                if 'steps' not in value or value.keys() - {'steps', 'time_constant_s'}:
                    raise ValueError(f'{place}: expected steps: [low, high], optional time_constant_s: [low, high]')
                lag = ({'time_constant_s': _range(f'{place}.time_constant_s', value['time_constant_s'], positive=True)}
                       if 'time_constant_s' in value else {})
                result.append(Randomization(path, key, prop, range=_steps(f'{place}.steps', value['steps']), axes=lag))
                continue
            if prop == 'observation_noise':
                result.append(Randomization(path, key, prop, axes=_noise(place, value)))
                continue
            if prop == 'mass':
                operations = [op for op in OPERATIONS if op in value]
                if len(operations) != 1 or value.keys() - {*OPERATIONS, 'bodies', 'distribution'}:
                    raise ValueError(f'{place}: give exactly one of {list(OPERATIONS)}, optional bodies and distribution')
                operation = operations[0]
                distribution = value.get('distribution', 'uniform')
                if distribution not in DISTRIBUTIONS:
                    raise ValueError(f'{place}.distribution must be one of {list(DISTRIBUTIONS)}')
                bounds = _range(f'{place}.{operation}', value[operation],
                                positive=operation != 'add' or distribution == 'log_uniform')
                result.append(Randomization(path, key, prop, bodies=_bodies(place, value.get('bodies')),
                                            operation=operation, distribution=distribution, range=bounds))
            elif prop == 'com':
                if 'bodies' not in value:
                    raise ValueError(f'{place}: name the bodies whose centre of mass moves')
                result.append(Randomization(path, key, prop, bodies=_bodies(place, value['bodies']),
                                            operation='add', axes=_axes(place, {k: v for k, v in value.items()
                                                                                if k != 'bodies'}, COM_AXES)))
            else:  # push
                if value.keys() != {'interval_s', 'velocity'}:
                    raise ValueError(f'{place}: expected interval_s and velocity')
                interval = _range(f'{place}.interval_s', value['interval_s'], positive=True)
                result.append(Randomization(path, key, prop, axes=_axes(f'{place}.velocity', value['velocity'],
                                                                        VELOCITY_AXES), interval_s=interval))
    return tuple(result)


def _driven(node):
    from .control import actuated
    return actuated(node)


def _entity_any(name, index, root):
    """Like _entity, for observation noise: any entity the policy can read, including abstract ones."""
    if not isinstance(name, str) or not name:
        raise ValueError(f'randomization: entity names must be strings, got {name!r}')
    path = name if name.startswith(root + '/') else f'{root}/{name.replace(".", "/")}'
    if path not in index:
        raise ValueError(f'randomization.{name}: unknown entity {path}')
    return path, path.removeprefix(root + '/').replace('/', '__')


def noise_sources(randomizations):
    """``{'<entity>.<quantity>': terms}``: the policy inputs observation noise applies to."""
    return {f'{item.key.replace("__", ".")}.{quantity}': terms
            for item in randomizations if item.property == 'observation_noise'
            for quantity, terms in item.axes.items()}


def latency_steps(randomizations):
    """``{robot scene key: (low, high)}`` decision steps by which its targets are delayed."""
    return {item.key: item.range for item in randomizations if item.property == 'latency'}


def latency_lags(randomizations):
    """``{robot scene key: (low, high)}`` time constants (s) of the first-order lag after the delay."""
    return {item.key: item.axes['time_constant_s'] for item in randomizations
            if item.property == 'latency' and 'time_constant_s' in item.axes}


def unit_contact_friction(value, settings):
    """Pair coefficient against a friction-1 partner. MuJoCo-family engines have no combine mode:
    they give the entity's geoms contact priority and this coefficient, as PhysX would combine it."""
    mode = settings.get('simulation', {}).get('physics_material', {}).get('friction_combine_mode', 'average')
    return COMBINE[mode](value)


def refuse(backend, randomizations, properties):
    """Hook body for a backend that binds only some properties: refuse the others instead of ignoring them."""
    missing = sorted({item.property for item in randomizations} & set(properties))
    if missing:
        raise NotImplementedError(f'{backend} does not implement randomization {missing} yet; remove it from '
                                  'init_params.randomization or run on isaaclab3')


def unsupported(backend, randomizations):
    """Hook body for backends without native randomization: refuse instead of ignoring."""
    if randomizations:
        raise NotImplementedError(f'{backend} does not implement domain randomization '
                                  f'({sorted({r.property for r in randomizations})}); remove init_params.randomization')


# ------------------------------------------------------------------------------- what the editor's table offers
# One row randomizes one property of one entity; a new row starts from these values. Each argument is a number, a
# range ``[low, high]`` or a choice (``choices``: ``[[value, label], ...]``); ``unit`` labels the field only.
KINDS = {
    'mass': {'label': '质量', 'category': '物理', 'args': (
        {'name': 'operation', 'label': '方式', 'kind': 'choice', 'default': 'scale',
         'choices': [['scale', '缩放'], ['add', '增加'], ['abs', '绝对值']]},
        {'name': 'range', 'label': '范围', 'kind': 'range', 'default': [0.8, 1.2], 'step': 0.05})},
    'friction': {'label': '摩擦', 'category': '物理', 'args': (
        {'name': 'range', 'label': '范围', 'kind': 'range', 'default': [0.4, 1.2], 'step': 0.05},)},
    'push': {'label': '推力扰动', 'category': '物理', 'args': (
        {'name': 'interval', 'label': '间隔', 'kind': 'range', 'default': [8.0, 12.0], 'step': 1, 'unit': 's'},
        {'name': 'x', 'label': '速度', 'kind': 'range', 'default': [-0.5, 0.5], 'step': 0.05, 'unit': 'm/s'})},
    'actuator': {'label': '执行器增益', 'category': '机器人', 'args': (
        {'name': 'stiffness', 'label': '刚度', 'kind': 'range', 'default': [0.5, 1.0], 'step': 0.05},
        {'name': 'damping', 'label': '阻尼', 'kind': 'range', 'default': [0.5, 1.5], 'step': 0.05})},
    'latency': {'label': '控制延迟', 'category': '机器人', 'args': (
        {'name': 'steps', 'label': '步数', 'kind': 'range', 'default': [0, 2], 'step': 1, 'integer': True},)},
    'noise': {'label': '观测噪声', 'category': '机器人', 'args': (
        {'name': 'bias', 'label': '偏置', 'kind': 'number', 'default': 0.003, 'step': 0.001, 'unit': 'm'},
        {'name': 'drift', 'label': '漂移', 'kind': 'number', 'default': 0.004, 'step': 0.001, 'unit': 'm'},
        {'name': 'drift_time', 'label': '漂移时间', 'kind': 'number', 'default': 2.0, 'step': 0.5, 'unit': 's'},
        {'name': 'white', 'label': '白噪声', 'kind': 'number', 'default': 0.001, 'step': 0.001, 'unit': 'm'})},
}
CATEGORIES = ('物理', '机器人')
PROPERTY_LABELS = {'mass': '质量', 'friction': '摩擦', 'com': '质心', 'push': '推力扰动', 'actuator': '执行器增益',
                   'latency': '控制延迟', 'observation_noise': '观测噪声'}


def default(kind):
    """The arguments a new row of ``kind`` starts from."""
    return {arg['name']: (list(arg['default']) if isinstance(arg['default'], list) else arg['default'])
            for arg in KINDS[kind]['args']}


def _pair(value):
    return [value[0], value[1]]


def _row(prop, value):
    """``(kind, args)`` of one property as the editor's fields read it; None when they do not cover it."""
    if prop == 'friction':
        return ('friction', {'range': _pair(value)})
    if not isinstance(value, dict):
        return None
    if prop == 'mass' and value.keys() <= {*OPERATIONS, 'bodies', 'distribution'}:
        operations = [op for op in OPERATIONS if op in value]
        if len(operations) == 1 and 'bodies' not in value and 'distribution' not in value:
            return ('mass', {'operation': operations[0], 'range': _pair(value[operations[0]])})
    elif prop == 'push' and set(value) == {'interval_s', 'velocity'} and set(value['velocity']) <= {'x'}:
        return ('push', {'interval': _pair(value['interval_s']),
                         'x': _pair(value['velocity']['x']) if 'x' in value['velocity'] else [-0.5, 0.5]})
    elif prop == 'actuator' and set(value) <= set(ACTUATOR_GAINS) and set(value) & set(ACTUATOR_GAINS):
        return ('actuator', {gain: _pair(bounds) for gain, bounds in value.items()})
    elif prop == 'latency' and set(value) == {'steps'}:
        return ('latency', {'steps': _pair(value['steps'])})
    elif prop == 'observation_noise' and set(value) == {'position'}:
        return ('noise', {term: float(value['position'].get(term, 0.0)) for term in NOISE_TERMS})
    return None


def entries(spec):
    """The editor's rows of a declaration: ``{'kind', 'entity', 'args'}`` per randomizable property, and for one the
    fields do not cover (a per-body mass, a com, extra push axes) ``{'kind': <property>, 'entity', 'raw', 'note'}``,
    kept as written."""
    rows = []
    for entity, properties in (spec or {}).items():
        for prop, value in (properties or {}).items():
            row = _row(prop, value)
            if row is None:  # ``kind`` 'raw': its property is kept as written
                rows.append({'kind': 'raw', 'property': prop, 'entity': entity, 'raw': value,
                             'label': PROPERTY_LABELS.get(prop, prop), 'note': '在 train.yaml 里改'})
            else:
                rows.append({'kind': row[0], 'entity': entity, 'args': row[1]})
    return rows


def spec_of(rows):
    """The ``init_params.randomization`` mapping the rows declare (rows kept as written included)."""
    spec = {}
    for row in rows:
        kind, entity = row.get('kind'), row.get('entity')
        if kind == 'raw':
            spec.setdefault(entity, {})[row.get('property')] = row.get('raw')
            continue
        if kind not in KINDS:
            raise ValueError(f'未知的随机化项 {kind}')
        args = dict(row.get('args') or {})
        if kind == 'mass':
            spec.setdefault(entity, {})['mass'] = {args.get('operation', 'scale'): list(args.get('range') or [1, 1])}
        elif kind == 'friction':
            spec.setdefault(entity, {})['friction'] = list(args.get('range') or [0, 1])
        elif kind == 'push':
            spec.setdefault(entity, {})['push'] = {'interval_s': list(args.get('interval') or [8, 12]),
                                                  'velocity': {'x': list(args.get('x') or [0, 0])}}
        elif kind == 'actuator':
            spec.setdefault(entity, {})['actuator'] = {gain: list(args[gain]) for gain in ACTUATOR_GAINS
                                                       if args.get(gain)}
        elif kind == 'latency':
            steps = args.get('steps') or [0, 0]
            spec.setdefault(entity, {})['latency'] = {'steps': [int(round(step)) for step in steps]}
        elif kind == 'noise':
            spec.setdefault(entity, {})['observation_noise'] = {
                'position': {term: float(args.get(term, 0.0)) for term in NOISE_TERMS}}
    return spec
