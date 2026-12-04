"""A trained policy to take away: its weights and the code that calls it, as one zip.

The zip runs on its own (only torch needed): the project's model code from the run's snapshot, the few shared
modules it imports, the weights of the trained layer (the adapter's ``model.`` part; PPO's ``log_std`` is left out)
and ``run_policy.py``, which builds the model, loads the weights and turns named tensors into one action.
"""
import io
import json
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# What the generated observation types and the standard network import, nothing that starts a simulator.
SHARED = ('shared/__init__.py', 'shared/policy.py', 'shared/assembly/objects.py', 'shared/assembly/robot.py',
          'shared/assembly/abstract.py', 'shared/assembly/information.py')

RUNNER = '''"""{project} 第 {step} 轮的策略：建模型、载权重、由观察算出一步动作。只需要 torch。

    python run_policy.py            # 用全零观察试算一步

自己调用：model = load(); action, targets = act(model, values)
values 是 {{名称: Tensor[B, ...]}}，名称与形状见 interface.json 的 inputs（单位、坐标系见 {package}/observation.py）。
"""
import inspect
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from {package} import {module} as project  # noqa: E402
from {package}.observation import {obs_type}  # noqa: E402

INTERFACE = json.loads((HERE / 'interface.json').read_text())


class Config(dict):
    """train.yaml 的 actor.model，像训练时一样既能取键也能取属性。"""
    __getattr__ = dict.__getitem__


def zeros(batch=1, device='cpu'):
    """全零观察（朝向取单位四元数 wxyz = 1, 0, 0, 0）。"""
    values = {{}}
    for name, shape in INTERFACE['inputs'].items():
        value = torch.zeros(batch, *shape, device=device)
        if name.endswith('orientation') and shape == [4]:
            value[:, 0] = 1
        values[name] = value
    return values


def load(device='cpu'):
    build = getattr(project, '{model}')
    offered = {{'config': Config(INTERFACE['config']), 'actions': INTERFACE['actions'], **INTERFACE['parameters']}}
    wanted = inspect.signature(build).parameters
    model = build(**{{key: value for key, value in offered.items() if key in wanted}}).to(device)
    with torch.no_grad():
        model({obs_type}(zeros(1, device)))  # 惰性层按输入定形，之后才能载入权重
    model.load_state_dict(torch.load(HERE / 'weights.pt', map_location=device))
    return model.eval()


def act(model, values):
    """返回 (动作 [B, {actions}], 解码后的关节目标 {{机器人: [B, 关节数]}})。"""
    obs = {obs_type}(values)
    with torch.no_grad():
        action = model(obs)
        if isinstance(action, tuple):
            action = action[0]
        decode = getattr(project, 'decode_action', None)
        return action, (decode(action, obs) if decode else None)


if __name__ == '__main__':
    model = load()
    action, targets = act(model, zeros())
    print('动作', tuple(action.shape), action[0, :6].tolist())
    for robot, target in (targets or {{}}).items():
        names = INTERFACE['joints'].get(robot, [])
        print(robot, dict(zip(names, (round(float(v), 3) for v in target[0]))) if names else target[0].tolist())
'''

README = '''# {project} · 第 {step} 轮策略

- `weights.pt`：被训练层 `{layer}` 的模型权重（`{model}` 的 state dict）。
- `{package}/`：训练时快照里的模型代码（policy.py）与观察类型（observation.py）。
- `interface.json`：输入名称与形状、动作个数、各机器人关节顺序、决策步长 {step_dt} s、模型配置。
- `run_policy.py`：载入并试算一步：`python run_policy.py`（需要 torch）。

每 {step_dt} s 调用一次 `act(model, values)`。输入是策略在仿真里读到的同一组量（同单位、同坐标系，
朝向为 wxyz 四元数）；输入里有 `{layer}.output` 时，它是这一层上一步的动作，复位后第一步为 0。
解码出的是各机器人关节的目标位置，交给机器人的位置控制器。{extra}
'''


def _snapshot(job):
    from tools import training_jobs
    snapshot = job.get('snapshot') or training_jobs._trained(job)[0]
    if not snapshot:
        raise ValueError('这次运行没有快照')
    manifest = json.loads((Path(snapshot) / 'manifest.json').read_text())
    return Path(snapshot) / 'source' / manifest['package'], manifest


def bundle(job_id, step):
    """``(file name, zip bytes)`` of one checkpoint of a job."""
    import torch
    from tools import training_jobs
    from shared.assembly.layers import type_name
    job = training_jobs._load(job_id)
    source, manifest = _snapshot(job)
    weights_file = training_jobs._checkpoint_of(job, step)
    interface = json.loads((source / '.cache' / 'scene_interface.json').read_text())['interface']
    scene = yaml.safe_load((source / 'scene.yaml').read_text()) or {}
    train = yaml.safe_load((source / 'train.yaml').read_text()) or {}
    control = interface['control']
    layer = control['train']
    layers = (scene.get('policy') or {}).get('layers') or {}
    reference = (layers.get(layer) or {}).get('model') or '.policy:Policy'
    module, _, model = reference.lstrip('.').partition(':')
    package = manifest['project']
    state = torch.load(weights_file, map_location='cpu', weights_only=False)
    weights = {key[len('model.'):]: value for key, value in state.items() if key.startswith('model.')}
    actions = next(item['dimension'] for item in control['components'] if item['name'] == layer)
    parameters = {key: value for key, value in ((layers.get(layer) or {}).get('parameters') or {}).items()
                  if key != 'weights'}
    inputs = {name: item['shape'] for name, item in interface['observations'].items()}
    joints = {name: item.get('resolved_joint_names') or [] for name, item in (control.get('output') or {}).items()}
    info = {'project': package, 'step': int(step), 'layer': layer, 'model': f'{module}:{model}',
            'inputs': inputs, 'actions': actions, 'joints': joints, 'step_dt': interface.get('step_dt'),
            'config': ((train.get('actor') or {}).get('model') or {}), 'parameters': parameters}
    others = [item['name'] for item in control['components'] if item['name'] != layer]
    extra = (f'\n\n另有不训练的层 {"、".join(others)}：它们的代码在 {package}/ 里，权重（若有）不在本包，'
             '需按 scene.yaml 自己接上。') if others else ''
    name = f'{package}_step{int(step)}'
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as archive:
        put = lambda path, text: archive.writestr(f'{name}/{path}', text)
        for path in sorted(source.glob('*.py')):
            if path.name not in ('__init__.py', 'task.py'):
                put(f'{package}/{path.name}', path.read_text())
        put(f'{package}/__init__.py', '')
        put(f'{package}/scene.yaml', (source / 'scene.yaml').read_text())
        for path in SHARED:
            put(path, (ROOT / path).read_text())
        put('shared/assembly/__init__.py', '')
        buffer = io.BytesIO()
        torch.save(weights, buffer)
        archive.writestr(f'{name}/weights.pt', buffer.getvalue())
        put('interface.json', json.dumps(info, ensure_ascii=False, indent=1))
        put('run_policy.py', RUNNER.format(project=package, step=int(step), package=package, module=module,
                                            model=model, obs_type=type_name(layer) + 'Obs', actions=actions))
        put('README.md', README.format(project=package, step=int(step), layer=layer, model=model, package=package,
                                       step_dt=interface.get('step_dt'), extra=extra))
    return f'{name}.zip', data.getvalue()

