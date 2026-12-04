"""task.py as the task card reads and writes it: one statement of plain Python, ``Task = compose(...)`` of
shared/tasks.py, parsed with ``ast`` (nothing imported or run). A person edits the same statement; the card shows what
it says and, on its next edit, rewrites only that statement (and the ``from shared.tasks import`` line), keeping the
rest of the file. A task.py the card cannot read that way (an ``evaluate`` of its own, an argument it does not know) is
shown read-only.

What the card works with (``read``'s ``conditions`` / ``parameters`` / ``reward``):

- a condition ``{'name': <presets/tasks module>, 'slots': {'subject': key, ...}, 'parameters': {...}}``; a subject key
  is ``entity:<name>``, ``frame:<name>`` or ``joint:<robot>:<joint name>``, other slots name an abstract entity;
- ``parameters``: ``mode`` (``reach`` / ``keep``), ``hold``, ``links`` (between consecutive conditions: ``and``,
  ``or``, ``then``), and the less often changed ``speed`` (``alive``: points every second), ``fall``, ``floor``;
- ``reward``: ``terms`` (presets/rewards.py entries, signed weights; absent: the conditions' own), ``success`` and
  ``failure`` (signed points paid once). The older ``rewards=`` (costs), ``penalty``, ``bonus`` and ``speed`` are read
  and converted to these.
"""
import ast
from pathlib import Path

from . import rewards

MODULE = 'shared.tasks'
HEADER = '"""任务：任务卡读写下面的 Task = compose(...)，也可以直接改它。"""\n'
DEFAULTS = {'hold': 0.5, 'speed': 10.0, 'failure': -5.0, 'success': 100.0, 'fall': 0.5, 'floor': -0.05, 'away': 0.0}
THING_KINDS = {'subject', 'thing', 'oriented', 'moving', 'spinning', 'contact', 'robot', 'joint'}  # entity:<name> keys; others are names


class Unreadable(ValueError):
    """task.py is not in the form the card reads."""


def _condition_modules():
    from . import _modules
    return {module.CLASS: module for module in _modules('task')}


# ---------------------------------------------------------------------------------------------------------- writing
def thing(key):
    """Python for a key: ``entity:robot`` -> ``'robot'``, ``frame:tcp`` -> ``Frame('tcp')``, ``joint:arm:j3`` ->
    ``Joint('arm', 'j3')``, an abstract entity's name -> ``'destination'``."""
    kind, _, rest = str(key).partition(':')
    if kind == 'entity':
        return repr(rest)
    if kind == 'frame':
        return f'Frame({rest!r})'
    if kind == 'joint':
        robot, _, joint = rest.partition(':')
        return f'Joint({robot!r}, {joint!r})'
    if kind == 'point':  # a frame a robot carries: 'arm.tcp'
        robot, _, frame = rest.partition(':')
        return repr(f'{robot}.{frame}')
    return repr(str(key))


def _number(value):
    return f'{float(value) + 0.0:g}'  # + 0.0: -0 reads as 0


def _call(name, args, keywords=()):
    return f'{name}({", ".join([*args, *(f"{key}={value}" for key, value in keywords)])})'


def condition_code(condition):
    from . import check_condition
    module, slots, values = check_condition(condition)
    return _call(module.CLASS, [thing(slots[slot['name']]) for slot in module.SLOTS],
                 [(item['name'], _number(values[item['name']])) for item in module.PARAMETERS])


def term_code(term, role='policy'):
    term = rewards.check(term)
    spec = rewards.KINDS[term['kind']]
    args = [_number(term['args'][name]) if what == 'number' else thing(term['args'][name])
            for name, _, what in spec['args']]
    if term['kind'] == 'action' and role != 'policy':
        args = [repr(role)]
    call = _call(spec['class'], args)
    if term.get('half') is not None:
        call = f'Closeness({call}, half={_number(term["half"])})'
    return f'{_number(term["weight"])} * {call}'


def goal_code(conditions, links, indent='    '):
    """The goal as Python: ``&`` within a group, ``|`` between groups (``&`` binds first), ``Then(...)`` across
    stages."""
    codes = [condition_code(condition) for condition in conditions]
    stages, current = [], [[codes[0]]]
    for code, link in zip(codes[1:], links):
        if link == 'then':
            stages.append(current)
            current = [[code]]
        elif link == 'or':
            current.append([code])
        else:
            current[-1].append(code)
    stages.append(current)

    def stage_code(stage, pad):  # inside compose(...)'s parentheses a long goal can break before & and |
        text = ' | '.join(' & '.join(group) for group in stage)
        if len(text) + len(pad) <= 100:
            return text
        return f'\n{pad}| '.join(f'\n{pad}& '.join(group) for group in stage)
    if len(stages) == 1:
        return stage_code(stages[0], indent)
    inner = indent + '    '
    return 'Then(\n' + ''.join(f'{inner}{stage_code(stage, inner)},\n' for stage in stages) + f'{indent})'


def failures_for(conditions, contexts, parameters):
    """The failures the subjects bring: a robot tipping over (``Tipped``), an object dropping off its support
    (``Dropped``); once per subject."""
    from . import check_condition, subject_of
    found, seen = [], set()
    for condition, context in zip(conditions, contexts):
        _, slots, _ = check_condition(condition)
        who = subject_of(slots)
        category = (context or {}).get('category')
        if category == 'robot' and (context or {}).get('fixed'):
            continue  # a robot fixed to its base does not tip over
        if category == 'robot' and (who['native'], 'tipped') not in seen:
            seen.add((who['native'], 'tipped'))
            found.append({'kind': 'tipped', 'thing': f'entity:{who["native"]}'})
        elif category == 'object' and who['kind'] in ('entity', 'frame') and (slots['subject'], 'dropped') not in seen:
            seen.add((slots['subject'], 'dropped'))
            found.append({'kind': 'dropped', 'thing': slots['subject']})
    return found


def _failure_code(failure, parameters):
    if failure['kind'] == 'tipped':
        extra = [] if parameters.get('fall', DEFAULTS['fall']) == DEFAULTS['fall'] else [('above', _number(parameters['fall']))]
        return _call('Tipped', [thing(failure['thing'])], extra)
    extra = [] if parameters.get('floor', DEFAULTS['floor']) == DEFAULTS['floor'] else [('below', _number(parameters['floor']))]
    if parameters.get('away'):
        extra.append(('away', _number(parameters['away'])))
    return _call('Dropped', [thing(failure['thing'])], extra)


def statement(conditions, parameters=None, contexts=None, reward=None):
    """``Task = compose(...)`` for the card's choices."""
    from . import LINKS
    if not conditions:
        raise ValueError('任务至少要有一个条件')
    parameters, reward = dict(parameters or {}), dict(reward or {})
    mode = parameters.get('mode') or 'reach'
    if mode not in ('reach', 'keep'):
        raise ValueError(f'任务方式须为 reach 或 keep，收到 {mode!r}')
    links = list(parameters.get('links') or [])[:len(conditions) - 1]
    links += ['and'] * (len(conditions) - 1 - len(links))
    if any(link not in LINKS for link in links):
        raise ValueError(f'条件之间的连接须为 {"、".join(LINKS.values())}，收到 {links}')
    if mode == 'keep' and 'then' in links:
        raise ValueError('全程方式下条件没有先后：“然后”只用于达成')
    failures = failures_for(conditions, contexts or [{}] * len(conditions), parameters)
    lines = [f'    {goal_code(conditions, links)},', f'    mode={mode!r},',
             f'    hold={_number(parameters.get("hold", DEFAULTS["hold"]))},']
    if reward.get('terms') is not None:
        terms = [term_code(term, reward.get('role') or 'policy') for term in reward['terms']]
        one = f'    terms=[{", ".join(terms)}],'
        lines.append(one if len(one) <= 110 else '    terms=[\n' + ''.join(f'        {term},\n' for term in terms) + '    ],')
    if failures:
        lines.append(f'    failures=[{", ".join(_failure_code(item, parameters) for item in failures)}],')
    if failures or mode == 'keep':
        lines.append(f'    on_failure={_number(reward.get("failure", DEFAULTS["failure"]))},')
    if mode == 'reach' and float(reward.get('success', DEFAULTS['success'])) != DEFAULTS['success']:
        lines.append(f'    on_success={_number(reward["success"])},')
    if float(parameters.get('speed', DEFAULTS['speed'])) != DEFAULTS['speed']:
        lines.append(f'    alive={_number(parameters["speed"])},')
    return 'Task = compose(\n' + '\n'.join(lines) + '\n)\n'


def _imports(code, keep=()):
    names = sorted({node.id for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Name)} & _exported() | set(keep))
    line = f'from {MODULE} import {", ".join(names)}\n'
    if len(line) <= 120:
        return line
    return f'from {MODULE} import (\n' + ''.join(f'    {name},\n' for name in names) + ')\n'


def _exported():
    return {'compose', 'Then', 'Frame', 'Joint', 'Tipped', 'Dropped', 'Closeness', *(module.CLASS for module in _condition_modules().values()),
            *(spec['class'] for spec in rewards.KINDS.values())}


def write(path, conditions, parameters=None, contexts=None, reward=None, force=False):
    """Write the card's task into task.py: only its ``Task = compose(...)`` statement and import line when the card
    reads the file, the whole file when there is none (or an old generated one); a read-only file only with ``force``
    (kept as task.py.bak). ``{'path', 'state', 'written'}``, ``state`` as before writing."""
    path = Path(path)
    found = read(path)
    code = statement(conditions, parameters, contexts, reward)
    if found['state'] == 'readonly' and not force:
        return {'path': str(path), 'state': 'readonly', 'written': False, 'reason': 'task.py 是任务卡认不出的写法，未覆盖'}
    if found['state'] == 'card':
        text = path.read_text()
        lines = text.splitlines(keepends=True)
        tree = ast.parse(text)
        spans = [(found['span'][0], found['span'][1], code)]
        importing = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == MODULE]
        outside = ''.join(line for index, line in enumerate(lines, 1)
                          if not found['span'][0] <= index <= found['span'][1]
                          and not any(node.lineno <= index <= node.end_lineno for node in importing))
        used = {node.id for node in ast.walk(ast.parse(outside)) if isinstance(node, ast.Name)} & _exported()
        spans += [(node.lineno, node.end_lineno, '') for node in importing[1:]]
        spans.append((importing[0].lineno, importing[0].end_lineno, _imports(code, used)))
        for start, end, replacement in sorted(spans, reverse=True):
            lines[start - 1:end] = [replacement]
        text = ''.join(lines)
    else:
        if found['state'] == 'readonly':
            path.with_name(path.name + '.bak').write_text(path.read_text())
        text = HEADER + _imports(code) + '\n' + code
    temporary = path.with_name(f'.{path.name}.card')
    temporary.write_text(text)
    temporary.replace(path)
    return {'path': str(path), 'state': found['state'], 'written': True}


# ---------------------------------------------------------------------------------------------------------- reading
def _value(node, what='name'):
    """A literal, or a thing: ``'robot'`` (``entity:robot`` for a subject-like ``what``), ``Frame('tcp')``,
    ``Joint('arm', 'j3')``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, (int, float)):
        return -float(node.operand.value)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if what in THING_KINDS and '.' in node.value:
            robot, _, frame = node.value.partition('.')
            return f'point:{robot}:{frame}'
        return f'entity:{node.value}' if what in THING_KINDS else node.value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords \
            and all(isinstance(arg, ast.Constant) and isinstance(arg.value, str) for arg in node.args):
        args = [arg.value for arg in node.args]
        if node.func.id == 'Frame' and len(args) == 1:
            return f'frame:{args[0]}'
        if node.func.id == 'Joint' and len(args) == 2:
            return f'joint:{args[0]}:{args[1]}'
    raise Unreadable(f'认不出 {ast.unparse(node)}')


def _arguments(node, names):
    """Positional and keyword arguments of a call, by ``names`` (in order)."""
    if len(node.args) > len(names):
        raise Unreadable(f'{ast.unparse(node)} 的参数太多')
    given = dict(zip(names, node.args))
    for keyword in node.keywords:
        if keyword.arg not in names or keyword.arg in given:
            raise Unreadable(f'{ast.unparse(node)} 的参数 {keyword.arg} 认不出')
        given[keyword.arg] = keyword.value
    return given


def _condition(node):
    modules = _condition_modules()
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in modules):
        raise Unreadable(f'认不出条件 {ast.unparse(node)}')
    module = modules[node.func.id]
    slots = [slot['name'] for slot in module.SLOTS]
    given = _arguments(node, slots + [item['name'] for item in module.PARAMETERS])
    kinds = {slot['name']: slot['kind'] for slot in module.SLOTS}
    return {'name': module.__name__.rsplit('.', 1)[-1], 'label': module.LABEL,
            'slots': {name: _value(value, kinds[name]) for name, value in given.items() if name in kinds},
            'parameters': {name: _value(value) for name, value in given.items() if name not in kinds}}


def _stage(node):
    """``a & b | c`` -> conditions and the links between them; a grouping ``&`` / ``|`` cannot say is unreadable."""
    def ors(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return ors(node.left) + ors(node.right)
        return [ands(node)]

    def ands(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            return ands(node.left) + ands(node.right)
        return [_condition(node)]
    conditions, links = [], []
    for group in ors(node):
        if conditions:
            links.append('or')
        links += ['and'] * (len(group) - 1)
        conditions += group
    return conditions, links


def _term(node, sign=1.0):
    """A ``weight * Term(...)`` of ``terms`` (``sign`` -1: of the older ``rewards``, costs) as a signed card term."""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
        raise Unreadable(f'奖励项须写成 权重 * 项：{ast.unparse(node)}')
    weight, call = (node.left, node.right) if isinstance(node.right, ast.Call) else (node.right, node.left)
    half = None
    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'Closeness':
        given = _arguments(call, ['term', 'half'])
        if 'term' not in given or 'half' not in given:
            raise Unreadable(f'Closeness 须写成 Closeness(项, half=数值)：{ast.unparse(node)}')
        call, half = given['term'], _value(given['half'])
    by_class = {spec['class']: kind for kind, spec in rewards.KINDS.items()} | {'Approach': 'approach'}
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in by_class):
        raise Unreadable(f'认不出奖励项 {ast.unparse(node)}')
    kind = by_class[call.func.id]
    spec = rewards.KINDS[kind]
    if kind == 'action':  # its layer is the trained one
        args = {}
    else:
        given = _arguments(call, [name for name, _, _ in spec['args']])
        whats = {name: what for name, _, what in spec['args']}
        args = {name: _value(value, whats[name]) for name, value in given.items()}
    try:
        if call.func.id == 'Approach':  # speed away: the opposite of Towards
            sign = -sign
        return rewards.check({'kind': kind, 'args': args, 'weight': sign * _value(weight), 'half': half})
    except (TypeError, ValueError) as error:
        raise Unreadable(str(error)) from None


def _failure(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('Tipped', 'Dropped'):
        tipped = node.func.id == 'Tipped'
        given = _arguments(node, ['robot', 'above'] if tipped else ['thing', 'below', 'away'])
        found = {'kind': 'tipped' if tipped else 'dropped',
                 'thing': _value(given['robot' if tipped else 'thing'], 'thing')}
        for key in ('above', 'below', 'away'):
            if key in given:
                found[key] = _value(given[key])
        return found
    raise Unreadable(f'认不出失败条件 {ast.unparse(node)}')


def _compose(call):
    """The card's view of a ``compose(...)`` call."""
    if not call.args or len(call.args) > 1:
        raise Unreadable('compose 只有一个目标')
    goal = call.args[0]
    if isinstance(goal, ast.Call) and isinstance(goal.func, ast.Name) and goal.func.id == 'Then':
        if goal.keywords or len(goal.args) < 2:
            raise Unreadable('Then 至少两段')
        conditions, links = [], []
        for stage in goal.args:
            found, joined = _stage(stage)
            if conditions:
                links.append('then')
            conditions += found
            links += joined
    else:
        conditions, links = _stage(goal)
    parameters, reward = {'links': links, 'mode': 'reach'}, {}
    for keyword in call.keywords:
        name, value = keyword.arg, keyword.value
        if name == 'mode':
            if not (isinstance(value, ast.Constant) and value.value in ('reach', 'keep')):
                raise Unreadable("mode 须为 'reach' 或 'keep'")
            parameters['mode'] = value.value
        elif name in ('hold', 'speed', 'alive'):
            parameters['speed' if name == 'alive' else name] = _value(value)
        elif name in ('penalty', 'on_failure'):
            reward['failure'] = _value(value) * (-1 if name == 'penalty' else 1)
        elif name in ('bonus', 'on_success'):
            reward['success'] = _value(value)
        elif name in ('terms', 'rewards'):
            if not isinstance(value, ast.List):
                raise Unreadable(f'{name} 须为列表')
            reward['terms'] = reward.get('terms', []) + [_term(item, -1.0 if name == 'rewards' else 1.0)
                                                         for item in value.elts]
        elif name == 'failures':
            if not isinstance(value, (ast.List, ast.Tuple)):
                raise Unreadable('failures 须为列表')
            failures = [_failure(item) for item in value.elts]
            for item in failures:
                if 'above' in item:
                    parameters['fall'] = item['above']
                if 'below' in item:
                    parameters['floor'] = item['below']
                if 'away' in item:
                    parameters['away'] = item['away']
            reward['failures'] = failures
        else:
            raise Unreadable(f'compose 的参数 {name} 认不出')
    return conditions, parameters, reward


def summary(tree):
    """What a task.py the card cannot read says at a glance: the scene things it reads (``obs.<name>``) and the
    shared functions it uses."""
    reads = sorted({node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name) and node.value.id == 'obs'} - {'simulation'})
    uses = sorted({alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                   and node.module in ('shared.predicates', MODULE) for alias in node.names})
    return {'reads': reads, 'uses': uses}


def _empty_stub(tree):
    """True for a module that only documents, imports and defines ``evaluate`` returning ``{}`` (what a new project
    starts with): nothing in it for the card to lose."""
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
            and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef) or body[0].name != 'evaluate':
        return False
    steps = [node for node in body[0].body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    return (len(steps) == 1 and isinstance(steps[0], ast.Return) and isinstance(steps[0].value, ast.Dict)
            and not steps[0].value.keys)


def read(path):
    """``{'kind': 'task', 'state', ...}``: ``card`` (``Task = compose(...)`` read into ``conditions``, ``parameters``,
    ``reward`` and its line ``span``), ``legacy`` (an old generated file, read from its marker), ``empty`` (a new
    project's stub: an ``evaluate`` that returns ``{}``, the card's to write over), ``readonly`` (anything else;
    ``reason`` and a ``summary``) or ``missing``."""
    path = Path(path)
    if not path.is_file():
        return {'kind': 'task', 'state': 'missing'}
    text = path.read_text()
    from . import TASK_MARKER, describe_task, legacy_state
    if text.startswith(TASK_MARKER):
        if legacy_state(path) == 'generated':
            return {**describe_task(text.splitlines()), 'state': 'legacy'}
        return {'kind': 'task', 'state': 'readonly', 'reason': '生成后被手改过', 'summary': summary(ast.parse(text))}
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        return {'kind': 'task', 'state': 'readonly', 'reason': f'语法错误：第 {error.lineno} 行', 'summary': {}}
    if _empty_stub(tree):
        return {'kind': 'task', 'state': 'empty'}
    try:
        assigned = [node for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'Task' for target in node.targets)]
        defined = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                   and node.name in ('Task', 'evaluate')]
        imported = any(isinstance(node, ast.ImportFrom) and node.module == MODULE
                       and any(alias.name == 'compose' and not alias.asname for alias in node.names) for node in tree.body)
        if len(assigned) != 1 or defined or not imported:
            raise Unreadable('不是 Task = compose(...) 的写法')
        node = assigned[0]
        call = node.value
        if len(node.targets) != 1 or not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                                          and call.func.id == 'compose'):
            raise Unreadable('不是 Task = compose(...) 的写法')
        conditions, parameters, reward = _compose(call)
    except Unreadable as error:
        return {'kind': 'task', 'state': 'readonly', 'reason': str(error), 'summary': summary(tree)}
    return {'kind': 'task', 'state': 'card', 'conditions': conditions, 'parameters': parameters, 'reward': reward,
            'span': (node.lineno, node.end_lineno)}
