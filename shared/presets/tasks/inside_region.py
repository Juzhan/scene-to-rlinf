"""条件：在区域内（主体在矩形/长方体抽象体里）。"""
LABEL = '在区域内'
DESCRIPTION = "主体在矩形或长方体抽象体里；在外面时按到区域的距离引导，在里面时略向中心引导。"
SUBJECT = 'position'
CLASS = 'Inside'
SLOTS = ({'name': 'subject', 'label': '主体', 'help': '实体或坐标测量器', 'kind': 'subject'},
         {'name': 'region', 'label': '区域', 'help': '矩形或长方体抽象体', 'kind': 'region', 'create': 'box',
          'default': 'place_area'})
PARAMETERS = ()
REWARDS = (('outside', {'from': 'subject', 'region': 'region'}), ('centre', {'from': 'subject', 'region': 'region'}))
