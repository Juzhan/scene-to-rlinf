"""条件：朝向对齐（主体的上方轴对准竖直方向或一个方向抽象体）。"""
LABEL = '朝向对齐'
DESCRIPTION = '主体的上方轴（本体 +Z）与目标方向的夹角小于容差；目标默认竖直向上。'
SUBJECT = 'orientation'
CLASS = 'Aligned'
SLOTS = ({'name': 'subject', 'label': '主体', 'help': '有朝向的实体', 'kind': 'subject'},
         {'name': 'axis', 'label': '方向', 'help': '竖直向上，或方向抽象体（它的 +X 轴）', 'kind': 'direction',
          'create': 'direction', 'default': 'up'})
PARAMETERS = ({'name': 'within', 'label': '角度容差', 'unit': 'rad', 'default': 0.3, 'min': 0.02, 'max': 1.5},)
REWARDS = (('angle', {'of': 'subject', 'axis': 'axis'}),)
