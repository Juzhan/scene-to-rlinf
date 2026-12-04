"""Reward terms a task pays for, by category, as the editor's reward card offers them (like the asset shelf).

Every term is one ``kind`` (a class of shared/tasks.py, ``class``) with its arguments (scene things it measures) and a
signed weight: points per second per unit of what it measures, added (positive) or taken away (negative); the
catalog's ``weight`` is only where a new term starts. Kinds with a ``half`` (its default) can also be measured as
closeness: ``half`` on a term makes it ``weight * Closeness(term, half)``, ``weight`` a second at zero, halving every
``half`` further. Those kinds start as closeness, a positive ``close`` weight (points a second at the goal): a new term,
and the terms a condition brings (shared/tasks.py reads the same numbers), so a reward to approach reads as points
gained; ``weight`` (negative, per unit) is where 按量 starts.

A task's conditions bring their own terms by default (靠近某点 -> 距离 from its subject to its
point), but those are ordinary entries of this catalog, kept, weighted or removed like any other.

Argument kinds say what can fill them (the editor lists the scene's candidates):

- ``thing``: something with a position -- ``entity:<name>`` or a coordinate-measuring frame ``frame:<name>``;
- ``target``: a point to measure to -- anything with a position by name (``destination``, ``robot``) or ``frame:<name>``;
- ``region``: an abstract rectangle or box; ``direction``: ``up`` (vertical) or an abstract direction; ``heading``: an
  abstract direction (a horizontal one to face);
- ``oriented``: an entity with an orientation; ``moving``: an entity with a linear velocity;
- ``robot``: a robot entity; ``joint``: ``joint:<robot>:<joint name>``; ``number``: a value (with ``unit``; a new
  term starts at the kind's ``defaults``, else 0);
- ``spinning``: an entity with an angular velocity; ``contact``: a contact sensor (its ``contact_force``, one row per
  body its mount matches, e.g. every foot).
"""
CATEGORIES = ('空间', '机器人', '物体')
KINDS = {
    'distance': {'half': 0.5, 'close': 10.0, 'class': 'Distance', 'label': '距离', 'category': '空间', 'weight': -4.0, 'unit': 'm',
                 'args': (('from', '谁', 'thing'), ('to', '到', 'target'))},
    'outside': {'half': 0.15, 'close': 10.0, 'class': 'Outside', 'label': '区域外距离', 'category': '空间', 'weight': -20.0, 'unit': 'm',
                'args': (('from', '谁', 'thing'), ('region', '区域', 'region'))},
    'centre': {'half': 0.1, 'close': 2.0, 'class': 'OffCentre', 'label': '离区域中心', 'category': '空间', 'weight': -5.0, 'unit': 'm',
               'args': (('from', '谁', 'thing'), ('region', '区域', 'region'))},
    'angle': {'half': 0.5, 'close': 2.0, 'class': 'Angle', 'label': '朝向夹角', 'category': '空间', 'weight': -10.0, 'unit': 'rad',
              'args': (('of', '谁', 'oriented'), ('axis', '方向', 'direction'))},
    'heading': {'half': 0.5, 'close': 2.0, 'class': 'Heading', 'label': '水平朝向差', 'category': '空间', 'weight': -5.0, 'unit': 'rad',
                'args': (('of', '谁', 'oriented'), ('axis', '方向', 'heading'))},
        'joint_error': {'half': 0.3, 'close': 2.0, 'class': 'JointError', 'label': '关节角度误差', 'category': '机器人', 'weight': -10.0, 'unit': 'rad',
                    'args': (('joint', '关节', 'joint'), ('angle', '目标', 'number'))},
    'action': {'class': 'ActionChange', 'label': '动作变化', 'category': '机器人', 'weight': -0.01, 'unit': '', 'args': ()},
    'joint_speed': {'class': 'JointSpeed', 'label': '关节速度', 'category': '机器人', 'weight': -0.001, 'unit': 'rad/s',
                    'args': (('robot', '机器人', 'robot'),)},
    'posture': {'class': 'Posture', 'label': '偏离初始姿态', 'category': '机器人', 'weight': -0.1, 'unit': 'rad',
                'args': (('robot', '机器人', 'robot'),)},
    'effort': {'class': 'Effort', 'label': '关节力矩', 'category': '机器人', 'weight': -0.0001, 'unit': 'N·m',
               'args': (('robot', '机器人', 'robot'),)},
    'bounce': {'class': 'Bounce', 'label': '上下颠簸', 'category': '机器人', 'weight': -2.0, 'unit': 'm/s',
               'args': (('of', '谁', 'moving'),)},
    'wobble': {'class': 'Wobble', 'label': '机身晃动', 'category': '机器人', 'weight': -0.5, 'unit': 'rad/s',
               'args': (('of', '谁', 'spinning'),)},
    'height': {'half': 0.05, 'close': 2.0, 'class': 'BodyHeight', 'label': '机身高度差', 'category': '机器人', 'weight': -10.0, 'unit': 'm',
               'args': (('of', '谁', 'thing'), ('height', '高度', 'number'))},
    'air_time': {'class': 'AirTime', 'label': '迈步', 'category': '机器人', 'weight': 1.0, 'unit': 's',
                 'args': (('feet', '足端接触', 'contact'), ('robot', '机器人', 'moving'), ('threshold', '离地', 'number')),
                 'defaults': {'threshold': 0.5}},
    'lifted': {'class': 'Lifted', 'label': '抬起', 'category': '物体', 'weight': 5.0, 'unit': '',
               'args': (('of', '谁', 'thing'), ('above', '高于', 'number'))},
    'held': {'class': 'Held', 'label': '抓起', 'category': '物体', 'weight': 15.0, 'unit': '',
             'args': (('of', '谁', 'thing'), ('region', '在', 'region'), ('above', '高于', 'number'))},
    'speed': {'class': 'Speed', 'label': '移动速度', 'category': '物体', 'weight': -0.05, 'unit': 'm/s',
              'args': (('of', '谁', 'moving'),)},
    'approach': {'class': 'Towards', 'label': '朝目标速度', 'category': '机器人', 'weight': 5.0, 'unit': 'm/s',
                 'args': (('of', '谁', 'moving'), ('to', '到', 'target'))},
}


def start(kind):
    """Where a new ``kind`` term starts: ``{'weight', 'half'}`` as closeness for the kinds that have it, else its weight."""
    spec = KINDS[kind]
    return {'weight': spec['close'], 'half': spec['half']} if 'close' in spec else {'weight': spec['weight']}


def check(term):
    """A term ``{'kind', 'args', 'weight'}`` with its arguments complete; raises ValueError when one is missing."""
    kind = term.get('kind')
    if kind not in KINDS:
        raise ValueError(f'未知的奖励项 {kind}')
    spec, args = KINDS[kind], dict(term.get('args') or {})
    for name, label, what in spec['args']:
        if args.get(name) in (None, ''):
            raise ValueError(f'奖励项「{spec["label"]}」要先选{label}')
        if what == 'number':
            args[name] = float(args[name])
    checked = {'kind': kind, 'args': args, 'weight': float(term.get('weight', spec['weight']))}
    if term.get('half') is not None:
        if 'half' not in spec:
            raise ValueError(f'奖励项「{spec["label"]}」只能按量计')
        if float(term['half']) <= 0:
            raise ValueError('减半距离须大于 0')
        checked['half'] = float(term['half'])
    return checked


def label(term, names=None):
    """How the card and task.py name a term: ``距离 robot → destination``, ``动作变化``."""
    spec, args, names = KINDS[term['kind']], term['args'], names or {}
    shown = [names.get(str(args[name]), _readable(args[name])) for name, _, what in spec['args'] if what != 'number']
    numbers = [f'{args[name]:g}' for name, _, what in spec['args'] if what == 'number']
    joined = ' → '.join(shown) if term['kind'] == 'distance' else ' · '.join(shown)
    return ' '.join(part for part in (spec['label'], joined, *numbers) if part)


def _readable(value):
    if value == 'up':
        return '竖直向上'
    kind, _, rest = str(value).partition(':')
    if kind in ('joint', 'point'):
        native, _, part = rest.partition(':')
        return f'{native} · {part}'
    return rest if kind in ('entity', 'frame') else str(value)


def encode(term):
    """The term as the marker line of task.py writes it: ``distance(from=entity:robot,to=destination)=4``."""
    args = ','.join(f'{name}={term["args"][name]}' for name, _, _ in KINDS[term['kind']]['args'])
    return f'{term["kind"]}({args})={term["weight"]:g}'


def decode(text):
    """The inverse of ``encode``; None for something it does not read."""
    import re
    found = re.fullmatch(r'(\w+)\((.*)\)=([-\d.eE+]+)', text.strip())
    if not found or found.group(1) not in KINDS:
        return None
    args = dict(part.split('=', 1) for part in found.group(2).split(',') if '=' in part)
    try:
        return check({'kind': found.group(1), 'args': args, 'weight': float(found.group(3))})
    except ValueError:
        return None
