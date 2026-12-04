"""条件：面朝方向（主体的前方轴在水平面上对准一个方向抽象体）。"""
LABEL = '面朝方向'
DESCRIPTION = '主体的前方（本体 +X）在水平面上与方向抽象体的夹角小于容差：机器人转向某个朝向，不管身体的俯仰和侧倾。'
SUBJECT = 'orientation'
CLASS = 'Facing'  # shared/tasks.py
SLOTS = ({'name': 'subject', 'label': '主体', 'help': '有朝向的实体', 'kind': 'subject'},
         {'name': 'axis', 'label': '方向', 'help': '方向抽象体（它的 +X 轴）', 'kind': 'heading', 'create': 'direction',
          'default': 'heading'})
PARAMETERS = ({'name': 'within', 'label': '角度容差', 'unit': 'rad', 'default': 0.3, 'min': 0.02, 'max': 1.5},)
REWARDS = (('heading', {'of': 'subject', 'axis': 'axis'}),)
