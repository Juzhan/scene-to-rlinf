"""条件：靠近某点（主体到目标的距离小于阈值；目标是点、方向抽象体或另一个实体）。"""
LABEL = '靠近某点'
DESCRIPTION = '主体与目标的距离小于抵达距离。目标可以是点、方向抽象体（它所在的位置），或另一个机器人、物体（跟随它）。'
SUBJECT = 'position'
CLASS = 'Near'  # shared/tasks.py
SLOTS = ({'name': 'subject', 'label': '主体', 'help': '实体或坐标测量器', 'kind': 'subject'},
         {'name': 'target', 'label': '目标', 'help': '点、方向抽象体，或要跟随的机器人、物体', 'kind': 'point', 'create': 'point',
          'default': 'destination'})
PARAMETERS = ({'name': 'within', 'label': '抵达距离', 'unit': 'm', 'default': 0.25, 'min': 0.01, 'max': 2.0},)
# Its own reward terms (presets/rewards.py), arguments named by slot or parameter.
REWARDS = (('distance', {'from': 'subject', 'to': 'target'}),)
