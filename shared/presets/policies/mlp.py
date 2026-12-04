"""预设：MLP 策略（全部输入展平后接多层感知机）。"""
import re

LABEL = '标准网络'
MODEL = 'Policy'  # the class it writes, which a layer's `model` must name
DESCRIPTION = ('数值输入拼接、相机图像各自先过卷积编码器，再接隐藏层输出动作（shared.policy.ObsNet）；'
               '输入改了不用改代码。动作是每台受控机器人相对名义姿态的增量；夹爪只开或合。')
SLOTS = ()  # the driven robots come from the scene (context), nothing to choose
PARAMETERS = ({'name': 'scale', 'label': '动作缩放', 'unit': '', 'default': 0.25, 'min': 0.001, 'max': 5.0},)


GRIP_NAME = re.compile(r'finger|gripper|claw|jaw', re.I)


def gripper_columns(joints):
    """A robot's grippers among its driven ``joints`` (``[{'name', 'type', 'limits', 'leaf', 'parent', 'leader'}]`` in
    NOMINAL order): ``[[(column, name, first, second)], ...]``, one list per gripper. A joint is a gripper's when it is a
    short-travel sliding joint at the end of a branch (a finger), is named like one, or leads others through couplings
    (a gripper driven at one joint). Those on one parent link are one gripper, one or two joints: more (the fingers of a
    dexterous hand) stay continuous. ``second`` is where an action above 0 goes: for a sliding finger the end farther
    from 0 (open; mirrored fingers open both ways), for a turning joint its upper limit."""
    groups = {}
    for column, joint in enumerate(joints):
        limits = joint.get('limits')
        if not limits or not (joint.get('type') == 'prismatic' and joint.get('leaf') and limits[1] - limits[0] <= 0.1
                              or GRIP_NAME.search(joint['name']) or joint.get('leader')):
            continue
        ends = sorted(map(float, limits), key=abs) if joint.get('type') == 'prismatic' else sorted(map(float, limits))
        groups.setdefault(joint.get('parent'), []).append((column, joint['name'], *ends))
    return [group for group in groups.values() if len(group) <= 2]


def render(slots, parameters, context=None) -> str:
    """``context['robots']``: ``[(name, mode, nominal)]`` of every robot the policy drives, ``nominal`` its joints'
    default positions in joint_position order (zeros for velocity or effort control). ``context['grippers']``:
    ``{robot: [[(column, name, first, second)], ...]}`` -- its grippers, only opened or closed (``gripper_columns``)."""
    robots = (context or {}).get('robots') or []
    grippers = {name: rows for name, rows in ((context or {}).get('grippers') or {}).items() if rows}
    obs = (context or {}).get('obs_type') or 'PolicyObs'  # the trained layer's generated type
    if not robots:
        raise ValueError('场景里没有受策略控制的机器人：先添加机器人，或把它的控制方式从“不控制”改回来')
    body = robots[0][0] if len(robots) == 1 else None  # one robot: the scene as it sees it
    table = '\n'.join(f"    '{name}': ({', '.join(f'{value:.4g}' for value in nominal)}{',' if len(nominal) == 1 else ''}),"
                      f'  # {len(nominal)} 个关节，{_MODES.get(mode, mode)}'
                      for name, mode, nominal in robots)
    gripper_table = '\n'.join(
        f"    '{name}': [{', '.join('{' + ', '.join(f'{column}: ({first:.4g}, {second:.4g})' for column, _, first, second in group) + '}' for group in groups)}],"
        f"  # {'；'.join('、'.join(joint for _, joint, _, _ in group) for group in groups)}" for name, groups in grippers.items())
    gripper_table = f'{{\n{gripper_table}\n}}' if gripper_table else '{}'
    return f'''"""标准网络（由预设生成）：数值输入拼接、相机图像先过卷积编码器，再接隐藏层，输出每台受控机器人相对名义姿态的增量。

输入由 scene.yaml 该层的 inputs 决定，改输入不用改这个文件；隐藏层在 train.yaml 的 actor.model.hidden_dims。
"""
import torch
from torch import nn

from shared.policy import ObsNet

from .observation import Action, {obs}, Targets

SCALE = {parameters["scale"]:g}  # 网络输出 1 单位时关节目标动多少（rad 或 m）
# 每台受控机器人的名义姿态（按 joint_position 的顺序）：动作是相对它的增量。生成时取自资产的默认关节位置，
# 真机部署用同一组数；机器人或关节变了，重新选一次预设即可。
NOMINAL = {{
{table}
}}
# 夹爪只开或合：机器人名 -> [每个夹爪 {{关节在 NOMINAL 里的位置: (一端, 另一端)}}]。一个夹爪几个关节的输出取平均，大于 0
# 到“另一端”，否则到“一端”（滑动的手指另一端是张开）。按 SCALE 连续控制时，探索噪声会让手指每一步在全开和全合之间
# 乱跳，抓住了也拿不稳。生成时按关节判断（末端短行程的滑动关节、名字含 finger / gripper，或被别的关节联动跟随的驱动
# 关节），同一连杆上一到两个算一个夹爪；要连续控制就删掉对应的一项。
GRIPPER = {gripper_table}
# 网络以它为参照：别的东西的位置、所有速度和方向换到它的坐标系，它自己的朝向换成它感到的重力方向（ObsNet body）；
# 走向目标的机器人不必先学坐标变换。改成 None 则按场景坐标原样输入。
BODY = {body!r}


class Policy(nn.Module):
    def __init__(self, config, actions):
        super().__init__()
        self.net = ObsNet({obs}, config.hidden_dims, actions, body=BODY)
        self.value_head = ObsNet({obs}, config.hidden_dims, 1, body=BODY)  # PPO 的价值网络，读同样的输入（含图像）

    def forward(self, obs: {obs}) -> Action:
        return self.net(obs)

    def value(self, obs: {obs}):
        return self.value_head(obs)


def decode_action(action: Action, obs: {obs}) -> Targets:
    """动作按 NOMINAL 的顺序切给每台机器人：目标 = 名义姿态 + SCALE × 动作（夹爪见 GRIPPER）。第一次决策前动作为 0，
    机器人保持名义姿态。"""
    targets, start = {{}}, 0
    for name, nominal in NOMINAL.items():
        part = action[:, start:start + len(nominal)]
        target = action.new_tensor(nominal) + SCALE * part
        for grip in GRIPPER.get(name, ()):
            columns = list(grip)
            second = part[:, columns].mean(-1, keepdim=True) > 0
            target[:, columns] = torch.where(second, action.new_tensor([grip[c][1] for c in columns]),
                                             action.new_tensor([grip[c][0] for c in columns]))
        targets[name] = target
        start += len(nominal)
    return targets
'''


_MODES = {'joint_position': '位置控制', 'joint_velocity': '速度控制（名义为 0）', 'joint_effort': '力矩控制（名义为 0）'}
