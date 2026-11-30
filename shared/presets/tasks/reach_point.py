"""条件：靠近某点（主体到点抽象体的距离小于阈值）。"""
LABEL = '靠近某点'
DESCRIPTION = '主体与点抽象体的距离小于抵达距离。'
SUBJECT = 'position'
CLASS = 'Near'  # shared/tasks.py
SLOTS = ({'name': 'subject', 'label': '主体', 'help': '实体或坐标测量器', 'kind': 'subject'},
         {'name': 'target', 'label': '目标点', 'help': '点抽象体', 'kind': 'point', 'create': 'point',
          'default': 'destination'})
PARAMETERS = ({'name': 'within', 'label': '抵达距离', 'unit': 'm', 'default': 0.25, 'min': 0.01, 'max': 2.0},)
# Its own reward terms (presets/rewards.py), arguments named by slot or parameter.
REWARDS = (('distance', {'from': 'subject', 'to': 'target'}),)
