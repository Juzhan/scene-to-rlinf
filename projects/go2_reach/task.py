"""任务：任务卡读写下面的 Task = compose(...)，也可以直接改它。"""
from shared.tasks import Aligned, Angle, Distance, Frame, Near, Tipped, compose

Task = compose(
    Near(Frame('head'), 'destination', within=0.2) & Aligned('robot', 'up', within=0.3),
    mode='reach',
    hold=0.2,
    terms=[-4 * Distance(Frame('head'), 'destination'), -10 * Angle('robot', 'up')],
    failures=[Tipped('robot')],
    penalty=5,
)
