"""条件：关节角度（机器人的一个关节转到目标角度）。"""
LABEL = '关节角度'
DESCRIPTION = '机器人一个关节的角度与目标值之差小于容差。'
SUBJECT = 'joint'
CLASS = 'JointAt'
SLOTS = ({'name': 'subject', 'label': '主体', 'help': '机器人的一个关节', 'kind': 'subject'},)
PARAMETERS = ({'name': 'angle', 'label': '目标角度', 'unit': 'rad', 'default': 0.8, 'min': -3.14159, 'max': 3.14159},
              {'name': 'within', 'label': '容差', 'unit': 'rad', 'default': 0.1, 'min': 0.01, 'max': 1.0})
REWARDS = (('joint_error', {'joint': 'subject', 'angle': 'angle'}),)
