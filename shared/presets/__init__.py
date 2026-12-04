"""Presets that write a project's ``policy.py`` and ``task.py`` (docs/DEMO_PLAN.md section 2).

A policy preset is a Python module in ``policies/`` declaring ``LABEL``, ``DESCRIPTION``, ``SLOTS``, ``PARAMETERS`` and
``render``; the file it writes starts with a marker holding what wrote it, its choices and the hash of the body:

    # 生成自预设「标准网络」（policies/mlp）
    # 动作缩放=0.25
    # 内容哈希：1a2b3c4d

Regenerating replaces the file only while the body still matches that hash; once it is edited the preset is shown but not
written over (``state`` says which). A file without the marker is the user's own and is never touched.

A task is one or more **conditions**, each a module in ``tasks/`` declaring ``LABEL``, ``DESCRIPTION``, ``SUBJECT`` (the
reading its subject must have: ``position``, ``orientation`` or ``joint``), ``CLASS`` (its block in shared/tasks.py),
``SLOTS``, ``PARAMETERS`` and ``REWARDS`` (its own reward terms, presets/rewards.py). task.py is plain Python,
``Task = compose(...)``, read and written by task_code.py; files written before it (a ``# 生成自任务条件`` marker) are
read from their marker and rewritten in that form on the next edit.
"""
from hashlib import sha1
from importlib import import_module
from pathlib import Path
import re

from . import rewards

ROOT = Path(__file__).resolve().parents[2]
KINDS = ('task', 'policy')
FOLDERS = {'task': 'tasks', 'policy': 'policies'}
FILES = {'task': 'task.py', 'policy': 'policy.py'}
MARKER = '# 生成自预设'
TASK_MARKER = '# 生成自任务条件'
HASH = '# 内容哈希：'
# How the conditions count: 达成 (true at some point, then for HOLD seconds) or 全程 (true all along: becoming false
# fails the episode; true for HOLD seconds succeeds).
MODES = {'reach': '达成', 'keep': '全程'}
# What the whole task takes besides its conditions. Only how long is for a person to decide; the reward's scale and
# the failure thresholds (a robot tipping over, an object dropping off its support, each only where such a subject is)
# are constants in task.py, edited there.
TASK_PARAMETERS = ({'name': 'hold', 'label': '时长', 'unit': 's', 'default': 0.5, 'min': 0.0, 'max': 60.0},
                   {'name': 'speed', 'label': '存活', 'unit': '/s', 'default': 10.0, 'min': -200.0, 'max': 200.0,
                    'internal': True},
                   {'name': 'fall', 'label': '倾倒角度', 'unit': 'rad', 'default': 0.5, 'min': 0.1, 'max': 1.5,
                    'internal': True},
                   {'name': 'floor', 'label': '失败高度', 'unit': 'm', 'default': -0.05, 'min': -1.0, 'max': 0.5,
                    'internal': True},
                   {'name': 'away', 'label': '离开距离', 'unit': 'm', 'default': 0.0, 'min': 0.0, 'max': 100.0,
                    'internal': True})


def _modules(kind):
    if kind not in KINDS:
        raise ValueError(f'未知的预设类型 {kind}（可选 {", ".join(KINDS)}）')
    folder = Path(__file__).parent / FOLDERS[kind]
    return [import_module(f'{__name__}.{FOLDERS[kind]}.{path.stem}') for path in sorted(folder.glob('*.py'))
            if not path.name.startswith('_')]


def _slots(module):
    declared = module.SLOTS
    return (declared,) if isinstance(declared, dict) else tuple(declared)


def catalog(kind):
    """What the interface offers: each preset's name, label, description and what it needs chosen."""
    return [{'name': module.__name__.rsplit('.', 1)[-1], 'label': module.LABEL, 'description': module.DESCRIPTION,
             'slots': [dict(slot) for slot in _slots(module)],
             'parameters': [dict(parameter) for parameter in getattr(module, 'PARAMETERS', ())],
             'subject': getattr(module, 'SUBJECT', ''), 'model': getattr(module, 'MODEL', '')}
            for module in _modules(kind)]


def subject_of(slots):
    """``{'kind', 'native', 'index'}`` of a task preset's subject slot: ``entity:robot`` (the entity's own reading),
    ``frame:tcp`` (a coordinate-measuring frame's measured point) or ``joint:robot:FL_calf_joint`` (a joint by name;
    ``index`` is its name)."""
    value = str((slots or {}).get('subject') or '')
    kind, _, rest = value.partition(':')
    native, _, index = rest.partition(':')
    if kind in ('entity', 'frame') and native:
        return {'kind': kind, 'native': native, 'index': None}
    if kind == 'point' and native and index:  # a frame the robot carries (point:arm:tcp)
        return {'kind': 'point', 'native': native, 'index': index}
    if kind == 'joint' and native and index:
        return {'kind': 'joint', 'native': native, 'index': index}
    raise ValueError(f'任务的主体须写成 entity:<实体名>、frame:<坐标测量器>、point:<机器人>:<坐标系> 或 '
                     f'joint:<机器人>:<关节名>，收到 {value!r}')


def preset(kind, name):
    for module in _modules(kind):
        if module.__name__.rsplit('.', 1)[-1] == name:
            return module
    raise ValueError(f'{kind} 预设没有 {name!r}（可选 {[item["name"] for item in catalog(kind)]}）')


def check(kind, name, slots=None, parameters=None):
    """``(slots, parameters)`` filled in and validated against what the preset declares."""
    module = preset(kind, name)
    chosen = {}
    for slot in _slots(module):
        value = (slots or {}).get(slot['name']) or slot.get('default')
        if not value:
            raise ValueError(f'预设「{module.LABEL}」需要先选择{slot["label"]}（{slot["help"]}）')
        chosen[slot['name']] = str(value)
    numbers = {}
    for parameter in getattr(module, 'PARAMETERS', ()):
        raw = (parameters or {}).get(parameter['name'], parameter.get('default'))
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f'{module.LABEL}：{parameter["label"]}须为数值，收到 {raw!r}') from None
        low, high = parameter.get('min'), parameter.get('max')
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f'{module.LABEL}：{parameter["label"]}须在 {low}–{high} 之间，收到 {value}')
        numbers[parameter['name']] = value
    return chosen, numbers


def render(kind, name, slots=None, parameters=None, context=None):
    """The file's text: the marker, then whatever the preset writes. ``context`` is what the scene says that a person
    does not choose (for a policy: the driven robots, their joint counts and nominal poses), passed to presets that
    take it."""
    import inspect
    module = preset(kind, name)
    chosen, numbers = check(kind, name, slots, parameters)
    takes = 'context' in inspect.signature(module.render).parameters
    body = module.render(chosen, numbers, context=context or {}) if takes else module.render(chosen, numbers)
    if not body.endswith('\n'):
        body += '\n'
    chosen_text = ' '.join(f'{slot["label"]}={chosen[slot["name"]]}' for slot in _slots(module))
    numbers_text = '，'.join(f'{parameter["label"]}={numbers[parameter["name"]]:g}'
                            for parameter in getattr(module, 'PARAMETERS', ()))
    header = [f'{MARKER}「{module.LABEL}」（{FOLDERS[kind]}/{name}）',
              '# ' + '；'.join(text for text in (chosen_text, numbers_text) if text),
              f'# 内容哈希：{body_hash(body)}']
    return '\n'.join(header) + '\n' + body


def _header_end(lines):
    """Index of the hash line closing a generated file's marker, or None for a file without one."""
    if not lines or not (lines[0].startswith(MARKER) or lines[0].startswith(TASK_MARKER)):
        return None
    for index, line in enumerate(lines[:64]):
        if line.startswith(HASH):
            return index
        if not line.startswith('#'):
            return None
    return None


def body_hash(body):
    return sha1(body.encode('utf-8')).hexdigest()[:8]


def state(path):
    """A preset-written file: ``'generated'`` (still as generated), ``'edited'`` (written by a preset, then changed by
    hand) or ``'handwritten'`` (no marker: the user's own file). task.py: task_code.read's state."""
    path = Path(path)
    if path.name == FILES['task']:
        from .task_code import read
        return read(path)['state']
    return legacy_state(path)


def legacy_state(path):
    """state() of a file with a marker and a hash (policy.py; task.py written before task_code); ``'stub'`` for a
    new project's policy.py whose every function still only raises NotImplementedError (nothing to lose)."""
    path = Path(path)
    if not path.is_file():
        return 'missing'
    lines = path.read_text().splitlines(keepends=True)
    end = _header_end(lines)
    if end is None:
        return 'stub' if _only_stubs(''.join(lines)) else 'handwritten'
    match = lines[end].strip().rpartition('：')[2]
    return 'generated' if match == body_hash(''.join(lines[end + 1:])) else 'edited'


def describe(path):
    """What a preset-written file says about itself: ``{'kind', 'name', 'label', 'slots', 'parameters', 'state'}``
    read from its marker, or ``None`` for a file without one (the user's own, or missing)."""
    path = Path(path)
    if path.name == FILES['task']:
        from .task_code import read
        return read(path)
    current = state(path)
    lines = path.read_text().splitlines() if current in ('generated', 'edited') else []
    if len(lines) < 3:
        return None
    title = lines[0]
    found = re.search(r'（(\w+)/(\w+)）', title)
    label = title[title.find('「') + 1:title.rfind('」')] if '「' in title else ''
    if not found:
        return None
    folder, name = found.group(1), found.group(2)
    kind = next((key for key, value in FOLDERS.items() if value == folder), folder.rstrip('s'))
    described = {'kind': kind, 'name': name, 'label': label, 'slots': {}, 'parameters': {}, 'state': current}
    try:
        module = preset(kind, name)
    except ValueError:  # a preset that was removed since: the marker still says what wrote it
        return described
    slot_labels = {slot['label']: slot['name'] for slot in _slots(module)}
    parameter_labels = {parameter['label']: parameter['name'] for parameter in getattr(module, 'PARAMETERS', ())}
    for part in re.split(r'[；，\s]+', lines[1].lstrip('# ').strip()):
        key, _, value = part.partition('=')
        key, value = key.strip(), value.strip()
        if key in slot_labels:
            described['slots'][slot_labels[key]] = value
        elif key in parameter_labels:
            try:
                described['parameters'][parameter_labels[key]] = float(value)
            except ValueError:
                pass
    return described


def strip(path):
    """Remove a preset's marker from a file, keeping its body: the file becomes the user's own (no preset claims it)."""
    path = Path(path)
    if state(path) not in ('generated', 'edited'):
        return False
    lines = path.read_text().splitlines(keepends=True)
    temporary = path.with_name(f'.{path.name}.preset')
    temporary.write_text(''.join(lines[_header_end(lines) + 1:]))
    temporary.replace(path)
    return True


def _only_stubs(text):
    """True when every function in ``text`` only documents itself and raises NotImplementedError."""
    import ast
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def raises(function):
        steps = [node for node in function.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                 and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == '__init__')]
        return len(steps) == 1 and isinstance(steps[0], ast.Raise) and 'NotImplementedError' in ast.unparse(steps[0])
    return bool(functions) and all(raises(function) for function in functions
                                   if function.name != '__init__')


def apply(project, kind, name, slots=None, parameters=None, force=False, context=None):
    """Write the preset's file into ``project``; a hand-edited file is kept unless ``force``.

    Returns ``{'path', 'state', 'written', 'label'}``: ``state`` is what the file *was* before writing."""
    project = Path(project)
    target = project / FILES[kind]
    before = state(target)
    text = render(kind, name, slots, parameters, context)
    if before == 'edited' and not force:
        return {'path': str(target), 'state': before, 'written': False, 'label': preset(kind, name).LABEL,
                'reason': '文件已手动修改，未覆盖；先备份或删除，再勾选覆盖'}
    if before == 'handwritten' and not force:
        return {'path': str(target), 'state': before, 'written': False, 'label': preset(kind, name).LABEL,
                'reason': '文件不是预设生成的，未覆盖；先备份或删除，再勾选覆盖'}
    if before in ('handwritten', 'edited', 'stub'):
        target.with_name(target.name + '.bak').write_text(target.read_text())
    temporary = target.with_name(f'.{target.name}.preset')
    temporary.write_text(text)
    temporary.replace(target)
    return {'path': str(target), 'state': before, 'written': True, 'label': preset(kind, name).LABEL}


# ----------------------------------------------------------------------------------------------- tasks of conditions
def _numbers(label, declared, given):
    numbers = {}
    for parameter in declared:
        raw = (given or {}).get(parameter['name'], parameter.get('default'))
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f'{label}：{parameter["label"]}须为数值，收到 {raw!r}') from None
        low, high = parameter.get('min'), parameter.get('max')
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f'{label}：{parameter["label"]}须在 {low}–{high} 之间，收到 {value}')
        numbers[parameter['name']] = value
    return numbers


def check_condition(condition):
    """One condition ``{'name', 'slots', 'parameters'}`` filled in and validated: ``(module, slots, numbers)``."""
    module = preset('task', condition.get('name'))
    slots = {}
    for slot in _slots(module):
        value = (condition.get('slots') or {}).get(slot['name']) or slot.get('default')
        if not value:
            raise ValueError(f'「{module.LABEL}」需要先选择{slot["label"]}')
        slots[slot['name']] = str(value)
    subject_of(slots)
    return module, slots, _numbers(module.LABEL, module.PARAMETERS, condition.get('parameters'))


# How one condition joins the next: both hold (且), either holds (或), or the next after this one has held (然后, a
# sequence: the conditions after it count once those before it held). 且 binds before 或; 然后 splits the stages.
LINKS = {'and': '且', 'or': '或', 'then': '然后'}


def _arg(value, slots, values):
    return slots[value] if value in slots else values[value]


def default_rewards(conditions):
    """The reward terms the conditions bring (each an ordinary catalog entry, rewards.KINDS; shared/tasks.py's
    ``Condition.rewards``): ``[{'kind', 'args', 'weight'}]`` in condition order, without repeats."""
    terms, seen = [], set()
    for condition in conditions:
        module, slots, values = check_condition(condition)
        for kind, args in module.REWARDS:
            args = {name: _arg(source, slots, values) for name, source in args.items()}
            term = rewards.check({'kind': kind, 'args': {name: _target(kind, name, value) for name, value in args.items()},
                                  **rewards.start(kind)})
            key = rewards.encode({**term, 'weight': 0})
            if key not in seen:
                seen.add(key)
                terms.append(term)
    return terms


def _target(kind, name, value):
    """A reward argument as the card keys it: a ``target`` is a name (``entity:robot`` -> ``robot``)."""
    what = {arg: kind_ for arg, _, kind_ in rewards.KINDS[kind]['args']}[name]
    return str(value).partition(':')[2] if what == 'target' and str(value).startswith('entity:') else value


def task_reward(conditions, parameters=None, contexts=None, reward=None):
    """The reward card: ``{'terms': [{'kind', 'args', 'weight', 'label'}], 'failure': {'value', 'reasons'} or None}``:
    the explicit terms of ``reward['terms']`` (else the conditions' own) and the penalty when the task can fail."""
    from .task_code import DEFAULTS, failures_for
    reward, parameters = dict(reward or {}), dict(parameters or {})
    contexts = list(contexts or [{}] * len(conditions))
    names = dict(reward.get('names') or {})
    explicit = reward.get('terms')
    terms = [rewards.check(term) for term in explicit] if explicit is not None else default_rewards(conditions)
    failures = failures_for(conditions, contexts, parameters)
    mode = parameters.get('mode') or 'reach'
    reasons = [f'{str(item["thing"]).partition(":")[2]} {"倾倒" if item["kind"] == "tipped" else "掉落"}'
               for item in failures] + (['条件不成立'] if mode == 'keep' else [])
    return {'terms': [{**term, 'label': rewards.label(term, names)} for term in terms],
            'failure': {'value': float(reward.get('failure', DEFAULTS['failure'])), 'reasons': reasons}
            if reasons else None,
            'success': {'value': float(reward.get('success', DEFAULTS['success']))} if mode == 'reach' else None}


def describe_task(lines):
    """``{'kind': 'task', 'conditions': [{'name', 'label', 'slots', 'parameters'}], 'parameters'}`` from the marker of a
    task.py written before task_code."""
    described = {'kind': 'task', 'conditions': [], 'parameters': {}}
    # Earlier markers named them differently (保持时间, 达到 / 保持): still read the same way.
    task_labels = {item['label']: item['name'] for item in TASK_PARAMETERS} | {'保持时间': 'hold', '奖励速率': 'speed'}
    modes = {label: name for name, label in MODES.items()} | {'达到': 'reach', '保持': 'keep'}

    def pairs(text):
        for part in re.split(r'[；，\s]+', text.strip()):
            key, _, value = part.partition('=')
            if key:
                yield key.strip(), value.strip()
    for line in lines[1:]:
        if line.startswith(HASH):
            break
        text = line.lstrip('# ')
        if text.startswith('整体：'):
            for key, value in pairs(text.partition('：')[2]):
                if key == '方式':
                    described['parameters']['mode'] = modes.get(value, 'reach')
                elif key in task_labels:
                    with_number = re.match(r'-?[\d.]+', value)
                    if with_number:
                        described['parameters'][task_labels[key]] = float(with_number.group())
            continue
        if text.startswith('连接：'):
            names = {label: name for name, label in LINKS.items()}
            described['parameters']['links'] = [names.get(part.strip(), 'and')
                                                 for part in re.split(r'[，,]', text.partition('：')[2]) if part.strip()]
            continue
        if text.startswith('奖励：'):
            reward = described.setdefault('reward', {})
            for part in text.partition('：')[2].split('；'):
                part = part.strip()
                if part.startswith('failure='):
                    try:
                        reward['failure'] = -float(part.partition('=')[2])  # the old marker's penalty
                    except ValueError:
                        pass
                elif part and part != '默认':
                    term = rewards.decode(part)
                    if term is not None:  # the old marker wrote costs (and approach as the speed away)
                        term['weight'] *= 1 if term['kind'] == 'approach' else -1
                        reward.setdefault('terms', []).append(term)
            continue
        found = re.match(r'条件 (.+?)（(\w+)）：(.*)', text)
        if not found:
            continue
        label, name, rest = found.groups()
        condition = {'name': name, 'label': label, 'slots': {}, 'parameters': {}}
        try:
            module = preset('task', name)
        except ValueError:
            described['conditions'].append(condition)
            continue
        slot_labels = {slot['label']: slot['name'] for slot in _slots(module)}
        number_labels = {item['label']: item['name'] for item in module.PARAMETERS}
        for key, value in pairs(rest):
            if key in slot_labels:
                condition['slots'][slot_labels[key]] = value
            elif key in number_labels:
                try:
                    condition['parameters'][number_labels[key]] = float(value)
                except ValueError:
                    pass
        described['conditions'].append(condition)
    return described


def apply_task(project, conditions, parameters=None, contexts=None, force=False, reward=None):
    """Write the card's task into ``project``/task.py (task_code.write). ``{'path', 'state', 'written'}``."""
    from .task_code import write
    return write(Path(project) / FILES['task'], conditions, parameters, contexts, reward, force=force)
