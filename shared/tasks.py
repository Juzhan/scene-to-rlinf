"""Building blocks of a task.py: a task written as one statement of plain Python, which the editor's task card reads
and writes (``shared/presets/task_code.py``) and a person can edit directly:

    from shared.tasks import Dropped, Inside, OffCentre, Outside, compose

    Task = compose(
        Inside('ball', 'blade_zone'),
        mode='keep', hold=9,
        rewards=[20 * Outside('ball', 'blade_zone'), 5 * OffCentre('ball', 'blade_zone')],
        failures=[Dropped('ball')],
    )

Things: a name is ``obs.<name>`` (an entity, or an abstract point / region / direction); ``'arm.tcp'`` a frame the
robot carries (its asset's tcp, obs.arm.tcp: position and orientation); ``Frame('tcp')`` is a coordinate-measuring
frame's first measured point; ``Joint('arm', 'joint3')`` one joint of a robot.

Conditions say what should hold: ``Near``, ``Inside``, ``Aligned``, ``JointAt``. ``a & b`` (且) needs both, ``a | b``
(或) either (``&`` binds first); ``Then(a, b)`` (然后) is a sequence: ``b`` counts once ``a`` has held, and each stage
reached pays ``stage_bonus`` per second. ``mode='reach'`` (达成) succeeds once the goal has held for ``hold`` seconds,
``mode='keep'`` (全程) also fails as soon as it stops holding.

The reward per second is ``alive`` plus each ``weight * term`` of ``terms``: the sign of a weight says whether it
adds or takes away (``-5 * OffCentre('ball', 'zone')`` costs 5 a second per metre off centre). A term is either the
amount itself or ``Closeness(term, half)``: 1 at zero, halving every ``half`` of it. Without ``terms`` each condition
brings its own. Success pays ``on_success`` once, ending by ``failures`` pays ``on_failure`` once (both signed too).
``rewards`` (costs, subtracted), ``speed``, ``bonus`` and ``penalty`` are the older spelling, still read.
"""
import torch

from shared import predicates
from shared.assembly.abstract import rotate
from shared.assembly.task_memory import TaskMemory

STAGE_BONUS = 10.0


# ------------------------------------------------------------------------------------------------------------ things
class Frame:
    """A coordinate-measuring frame: its first measured point, [B, 3]."""

    def __init__(self, name):
        self.name = name

    def __call__(self, obs):
        return getattr(obs, self.name).frame_positions[:, 0]


class Joint:
    """One joint of a robot by name (``joint_position`` order is ASSET.json's joint_order)."""

    def __init__(self, robot, name):
        self.robot, self.name, self._index = robot, name, None

    def __call__(self, obs):
        node = getattr(obs, self.robot)
        if self._index is None:
            self._index = predicates._joint(node, self.name)
        return node.joint_position[:, self._index]


def _node(thing, obs):
    if callable(thing):
        return thing(obs)
    node = obs
    for part in thing.split('.'):  # 'arm.tcp': a frame of the robot
        node = getattr(node, part)
    return node


def _height(thing, obs):
    node = _node(thing, obs)
    return (node if isinstance(node, torch.Tensor) else node.position)[:, 2]


def _angle(thing, axis, obs):
    """Angle [B] between the thing's up axis (body +Z) and ``axis``: ``'up'`` or an abstract direction's name."""
    node = _node(thing, obs)
    if axis == 'up':
        return predicates.tilt(node)
    q = node.orientation
    up = rotate(q, q.new_tensor((0., 0., 1.)).expand(q.shape[0], 3))
    return torch.acos((up * getattr(obs, axis).direction).sum(-1).clamp(-1, 1))


def _heading(thing, axis, obs):
    """Angle [B] in the horizontal plane between the thing's forward axis (body +X) and an abstract direction's
    (its +X): where a walking robot faces, whatever its pitch and roll."""
    q = _node(thing, obs).orientation
    forward = rotate(q, q.new_tensor((1., 0., 0.)).expand(q.shape[0], 3))
    target = getattr(obs, axis).direction
    turn = torch.atan2(forward[:, 1], forward[:, 0]) - torch.atan2(target[:, 1], target[:, 0])
    return torch.atan2(torch.sin(turn), torch.cos(turn)).abs()


# -------------------------------------------------------------------------------------------------------- conditions
class Condition:
    metric = ''

    def __and__(self, other):
        return All(self, other)

    def __or__(self, other):
        return Any(self, other)

    def leaves(self):
        return [self]

    def holds(self, obs):
        return self.measure(obs) < self.within

    def measure(self, obs):
        raise NotImplementedError

    def rewards(self):
        return []


def _close(kind, term):
    """A condition's own reward: points a second for being close (the reward card's catalog numbers,
    shared/presets/rewards.py ``close`` and ``half``)."""
    from shared.presets.rewards import KINDS
    return KINDS[kind]['close'] * Closeness(term, KINDS[kind]['half'])


class All(Condition):
    def __init__(self, *parts):
        self.parts = parts

    def leaves(self):
        return [leaf for part in self.parts for leaf in part.leaves()]

    def holds(self, obs):
        return torch.stack([part.holds(obs) for part in self.parts]).all(0)


class Any(All):
    def holds(self, obs):
        return torch.stack([part.holds(obs) for part in self.parts]).any(0)


class Near(Condition):
    """靠近某点: the thing within ``within`` m of the target."""
    metric = 'distance_m'

    def __init__(self, thing, target, within=0.25):
        self.thing, self.target, self.within = thing, target, within

    def measure(self, obs):
        return predicates.distance(_node(self.thing, obs), _node(self.target, obs))

    def rewards(self):
        return [_close('distance', Distance(self.thing, self.target))]


class Inside(Condition):
    """在区域内: the thing's centre in an abstract rectangle or box."""
    metric = 'outside_m'

    def __init__(self, thing, region):
        self.thing, self.region = thing, region

    def holds(self, obs):
        return predicates.inside(_node(self.thing, obs), getattr(obs, self.region))

    def measure(self, obs):
        return predicates.inside_gap(_node(self.thing, obs), getattr(obs, self.region))

    def rewards(self):
        return [_close('outside', Outside(self.thing, self.region)), _close('centre', OffCentre(self.thing, self.region))]


class Aligned(Condition):
    """朝向对齐: the thing's up axis within ``within`` rad of ``axis`` (vertical, or an abstract direction)."""
    metric = 'angle_rad'

    def __init__(self, thing, axis='up', within=0.3):
        self.thing, self.axis, self.within = thing, axis, within

    def measure(self, obs):
        return _angle(self.thing, self.axis, obs)

    def rewards(self):
        return [_close('angle', Angle(self.thing, self.axis))]


class Facing(Condition):
    """面朝方向: the thing's forward axis (body +X) within ``within`` rad of an abstract direction, measured flat."""
    metric = 'heading_rad'

    def __init__(self, thing, axis, within=0.3):
        self.thing, self.axis, self.within = thing, axis, within

    def measure(self, obs):
        return _heading(self.thing, self.axis, obs)

    def rewards(self):
        return [_close('heading', Heading(self.thing, self.axis))]


class JointAt(Condition):
    """关节角度: a joint within ``within`` of ``angle`` (rad, or m for a sliding joint)."""
    metric = 'angle_error_rad'

    def __init__(self, joint, angle, within=0.1):
        self.joint, self.angle, self.within = joint, angle, within

    def measure(self, obs):
        return (self.joint(obs) - self.angle).abs()

    def rewards(self):
        return [_close('joint_error', JointError(self.joint, self.angle))]


class Then:
    """然后: stages in order; each counts once the ones before it have held."""

    def __init__(self, *stages):
        if len(stages) < 2:
            raise ValueError('Then needs two stages or more')
        self.stages = stages


# ---------------------------------------------------------------------------------------------------- reward terms
class Term:
    """Something measured, per environment [B]; ``weight * term`` is points per second per unit of it."""

    def __rmul__(self, weight):
        return Weighted(float(weight), self)

    __mul__ = __rmul__


class Weighted:
    def __init__(self, weight, term):
        self.weight, self.term = weight, term

    def __call__(self, obs):
        return self.weight * self.term(obs)


class Closeness(Term):
    """1 when ``term`` is zero, halving every ``half`` of it: ``weight * Closeness`` is ``weight`` a second there and
    fades with distance (a positive weight draws towards it, a negative one keeps away)."""

    def __init__(self, term, half):
        self.term, self.half = term, float(half)

    def __call__(self, obs):
        return torch.exp2(-self.term(obs) / self.half)


class Distance(Term):
    def __init__(self, thing, target):
        self.thing, self.target = thing, target

    def __call__(self, obs):
        return predicates.distance(_node(self.thing, obs), _node(self.target, obs))


class Outside(Term):
    def __init__(self, thing, region):
        self.thing, self.region = thing, region

    def __call__(self, obs):
        return predicates.inside_gap(_node(self.thing, obs), getattr(obs, self.region))


class OffCentre(Outside):
    def __call__(self, obs):
        return predicates.distance(_node(self.thing, obs), getattr(obs, self.region))


class Angle(Term):
    def __init__(self, thing, axis='up'):
        self.thing, self.axis = thing, axis

    def __call__(self, obs):
        return _angle(self.thing, self.axis, obs)


class Heading(Term):
    def __init__(self, thing, axis):
        self.thing, self.axis = thing, axis

    def __call__(self, obs):
        return _heading(self.thing, self.axis, obs)


class JointError(Term):
    def __init__(self, joint, angle):
        self.joint, self.angle = joint, angle

    def __call__(self, obs):
        return (self.joint(obs) - self.angle).abs()


class ActionChange(Term):
    """Squared change of a policy layer's action since the previous step."""

    def __init__(self, layer='policy'):
        self.layer = layer

    def __call__(self, obs):
        layer = getattr(obs, self.layer)
        return ((layer.output - layer.previous_output) ** 2).sum(-1)


class JointSpeed(Term):
    def __init__(self, robot):
        self.robot = robot

    def __call__(self, obs):
        return (getattr(obs, self.robot).joint_velocity ** 2).sum(-1)


class Posture(JointSpeed):
    """Squared offset of the joints from the robot's default (initial) positions."""

    def __call__(self, obs):
        robot = getattr(obs, self.robot)
        return ((robot.joint_position - robot.default_joint_position) ** 2).sum(-1)


class Effort(JointSpeed):
    def __call__(self, obs):
        return (getattr(obs, self.robot).joint_effort ** 2).sum(-1)


class Bounce(Term):
    """How fast the body moves up or down (m/s): a trot that does not hop."""

    def __init__(self, thing):
        self.thing = thing

    def __call__(self, obs):
        return getattr(obs, self.thing).linear_velocity[:, 2].abs()


class Wobble(Term):
    """How fast the body rolls and pitches (rad/s, about its own forward and side axes): a steady body."""

    def __init__(self, thing):
        self.thing = thing

    def __call__(self, obs):
        body = getattr(obs, self.thing)
        inverse = body.orientation * body.orientation.new_tensor([1., -1., -1., -1.])
        return rotate(inverse, body.angular_velocity)[:, :2].norm(dim=-1)


class BodyHeight(Term):
    """How far the body is from ``height`` m above the ground (environment z): standing tall, not crouching."""

    def __init__(self, thing, height):
        self.thing, self.height = thing, float(height)

    def __call__(self, obs):
        return (_node(self.thing, obs).position[:, 2] - self.height).abs()


class Lifted(Term):
    """1 while the thing is more than ``above`` m above the ground (environment z), else 0: a fixed reward for having
    picked it up, paid from the first centimetres (a goal high above pays little for them)."""

    def __init__(self, thing, above):
        self.thing, self.above = thing, float(above)

    def __call__(self, obs):
        return (_height(self.thing, obs) > self.above).float()


class Held(Term):
    """1 while the thing is inside ``region`` (an abstract box that follows the hand, such as one mounted at the
    fingertips) and more than ``above`` m above the ground, else 0: picked up and in the hand. Unlike ``Lifted``,
    a thing knocked or flung into the air does not earn it."""

    def __init__(self, thing, region, above):
        self.thing, self.region, self.above = thing, region, float(above)

    def __call__(self, obs):
        node = _node(self.thing, obs)
        return (predicates.inside(node, getattr(obs, self.region)) & (_height(self.thing, obs) > self.above)).float()


class AirTime(Term):
    """Steps of the feet a contact sensor ``feet`` touches with (its mount body matching every foot): each foot that
    lands pays the seconds it was in the air less ``threshold`` (short shuffling steps cost, long strides pay), while
    ``robot`` moves faster than 0.1 m/s, so standing still at the goal is not pushed to step. The task's memory keeps
    each foot's time in the air, cleared when an episode begins."""
    memory = None

    def __init__(self, feet, robot, threshold=0.5):
        self.feet, self.robot, self.threshold = feet, robot, float(threshold)

    def __call__(self, obs):
        force = getattr(obs, self.feet).contact_force  # [B, feet, 3]
        dt = obs.simulation.step_dt[:, :1]
        touching = force.norm(dim=-1) > 1.0
        memory = self.memory if self.memory is not None else TaskMemory()
        air = memory.state(f'air_time/{id(self)}', dt, touching.shape)
        before = memory.state(f'touching/{id(self)}', dt, touching.shape)
        landed = touching & (before < .5)
        paid = ((air + dt - self.threshold) * landed).sum(-1)
        air.copy_(torch.where(touching, torch.zeros_like(air), air + dt))
        before.copy_(touching.to(before.dtype))
        moving = getattr(obs, self.robot).linear_velocity[:, :2].norm(dim=-1) > .1
        return paid * moving


class Speed(Term):
    def __init__(self, thing):
        self.thing = thing

    def __call__(self, obs):
        return getattr(obs, self.thing).linear_velocity.norm(dim=-1)


class Towards(Term):
    """Speed towards a target, along the line joining them: negative when moving away. Unlike a distance it says which
    way to go every step -- what a robot that has to walk there needs."""

    def __init__(self, thing, target):
        self.thing, self.target = thing, target

    def __call__(self, obs):
        thing, target = _node(self.thing, obs), _node(self.target, obs)
        to_target = (target if isinstance(target, torch.Tensor) else target.position) - thing.position
        direction = to_target / to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return (thing.linear_velocity * direction).sum(-1)


class Approach(Term):
    """Speed away from a target (``-Towards``): the older cost form, still read."""

    def __init__(self, thing, target):
        self.thing, self.target = thing, target

    def __call__(self, obs):
        thing, target = _node(self.thing, obs), _node(self.target, obs)
        to_target = (target if isinstance(target, torch.Tensor) else target.position) - thing.position
        direction = to_target / to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return -(thing.linear_velocity * direction).sum(-1)


# -------------------------------------------------------------------------------------------------------- failures
class Tipped:
    """A robot's body tilted more than ``above`` rad."""

    def __init__(self, robot, above=0.5):
        self.robot, self.above = robot, above
        self.metric = f'tipped_{robot}'

    def __call__(self, obs):
        return predicates.tilt(getattr(obs, self.robot)) > self.above


class Dropped:
    """A thing lower than ``below`` m (fell off its support), or, with ``away``, more than that many metres from
    its environment's origin horizontally (knocked or flung out of the work area: the episode ends instead of the
    flight paying the rewards it passes through)."""

    def __init__(self, thing, below=-0.05, away=None):
        self.thing, self.below, self.away = thing, below, away
        self.metric = f'dropped_{getattr(thing, "name", thing)}'

    def __call__(self, obs):
        dropped = _height(self.thing, obs) < self.below
        if self.away:
            node = _node(self.thing, obs)
            position = node if isinstance(node, torch.Tensor) else node.position
            dropped = dropped | (position[:, :2].norm(dim=-1) > self.away)
        return dropped


# ---------------------------------------------------------------------------------------------------------- compose
def _reward_name(term):
    """A term's name in the logs, as the reward catalog calls its kind: ``distance``, closeness (
    halving every 0.25: ``distance_h0.25``), ``action``; ``term`` for something the catalog has not."""
    from shared.presets.rewards import KINDS
    while isinstance(term, Weighted):
        term = term.term
    half = None
    if isinstance(term, Closeness):
        term, half = term.term, term.half
    kinds = {spec['class']: kind for kind, spec in KINDS.items()}
    kind = kinds.get(type(term).__name__, 'approach' if isinstance(term, Approach) else 'term')
    return kind if half is None else f'{kind}_h{half:g}'


def _reward_names(terms):
    """Names of ``terms``, numbered where the same name comes twice."""
    names = [_reward_name(term) for term in terms]
    return [name if names.count(name) == 1 else f'{name}_{names[:index + 1].count(name)}'
            for index, name in enumerate(names)]


def compose(goal, *, mode='reach', hold=0.5, terms=None, failures=(), alive=None, on_success=None, on_failure=None,
            rewards=None, penalty=5.0, bonus=100.0, speed=10.0, stage_bonus=STAGE_BONUS):
    """The Task class of a goal (a condition, conditions joined by ``&`` / ``|``, or ``Then`` of those).

    ``on_success`` is paid once on success (``mode='reach'``). Success ends the episode, and every second pays
    ``alive``, so with a positive ``alive`` the success payment has to be more than what staying on would still pay
    (``alive`` × the seconds left): otherwise finishing loses reward and the policy learns to hover next to the goal.
    ``rewards`` / ``speed`` / ``bonus`` / ``penalty`` are the older spelling: ``rewards`` are costs (subtracted),
    ``penalty`` is ``-on_failure``."""
    alive = speed if alive is None else alive
    on_success = bonus if on_success is None else on_success
    on_failure = -penalty if on_failure is None else on_failure
    if mode not in ('reach', 'keep'):
        raise ValueError(f"mode must be 'reach' or 'keep', got {mode!r}")
    stages = list(goal.stages) if isinstance(goal, Then) else [goal]
    if mode == 'keep' and len(stages) > 1:
        raise ValueError("mode='keep' has no order: Then is for mode='reach'")
    leaves = [leaf for stage in stages for leaf in stage.leaves()]
    if terms is None and rewards is None:
        terms = [term for leaf in leaves for term in leaf.rewards()]
    terms = list(terms or []) + [Weighted(-1.0, term) for term in rewards or []]
    failures = list(failures)
    names = [leaf.metric + (f'_{index}' if len(leaves) > 1 else '') for index, leaf in enumerate(leaves, 1)]
    paid = _reward_names(terms)

    class Task:
        goal_stages, reward_terms, failure_terms = stages, terms, failures

        def __init__(self):
            self.memory = TaskMemory()
            for term in terms:  # terms that remember (AirTime) keep it in the task's memory, reset with episodes
                while isinstance(term, (Weighted, Closeness)):
                    term = term.term
                if hasattr(term, 'memory'):
                    term.memory = self.memory

        def evaluate(self, obs):
            dt = obs.simulation.step_dt[:, 0]
            metrics = {name: leaf.measure(obs) for name, leaf in zip(names, leaves)}
            reward = torch.full_like(dt, float(alive))
            if len(stages) == 1:
                done = stages[0].holds(obs)
            else:
                holds = torch.stack([stage.holds(obs) for stage in stages], 1)
                stage = self.memory.stage('stage', holds, dt)
                done = (stage == len(stages) - 1) & holds[:, -1]
                reward = reward + stage_bonus * stage
                metrics['stage'] = stage.float()
            held = self.memory.hold('done', done, dt)
            # Each term's points so far this episode (rate × step length summed), logged at the episode's end as
            # env/task/reward/<name>: which terms the return is made of.
            if alive:
                metrics['reward/alive'] = self.memory.total('reward/alive', alive * dt)
            for name, term in zip(paid, terms):
                rate = term(obs)
                reward = reward + rate
                metrics['reward/' + name] = self.memory.total('reward/' + name, rate * dt)
            failed = torch.zeros_like(done)
            for failure in failures:
                metrics[failure.metric] = failure(obs)
                failed = failed | metrics[failure.metric]
            if mode == 'keep':
                failed = failed | ~done
            # once: the reward is multiplied by step_dt, so divide it back out (a step length of 0 shows up now
            # and then right after a reset in some backends; it must not turn the reward into -inf)
            reward = reward + on_failure * failed / dt.clamp(min=1e-6)
            metrics['reward/failure'] = self.memory.total('reward/failure', on_failure * failed.to(dt.dtype))
            # The goal must hold now as well: with hold=0 (touching is enough) held >= hold alone is always true.
            succeeded = done & (held >= hold) & ~failed
            if mode == 'reach':
                reward = reward + on_success * succeeded / dt.clamp(min=1e-6)
                metrics['reward/success'] = self.memory.total('reward/success', on_success * succeeded.to(dt.dtype))
            metrics['held_s'] = held
            return {'reward': reward, 'success': succeeded, 'failure': failed, 'metrics': metrics}

    return Task
