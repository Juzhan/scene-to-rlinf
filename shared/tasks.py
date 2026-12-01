"""Building blocks of a task.py: a task written as one statement of plain Python, which the editor's task card reads
and writes (``shared/presets/task_code.py``) and a person can edit directly:

    from shared.tasks import Dropped, Inside, OffCentre, Outside, compose

    Task = compose(
        Inside('ball', 'blade_zone'),
        mode='keep', hold=9,
        rewards=[20 * Outside('ball', 'blade_zone'), 5 * OffCentre('ball', 'blade_zone')],
        failures=[Dropped('ball')],
    )

Things: a name is ``obs.<name>`` (an entity, or an abstract point / region / direction); ``Frame('tcp')`` is a
coordinate-measuring frame's first measured point; ``Joint('arm', 'joint3')`` one joint of a robot.

Conditions say what should hold: ``Near``, ``Inside``, ``Aligned``, ``JointAt``. ``a & b`` (且) needs both, ``a | b``
(或) either (``&`` binds first); ``Then(a, b)`` (然后) is a sequence: ``b`` counts once ``a`` has held, and each stage
reached pays ``stage_bonus`` per second. ``mode='reach'`` (达成) succeeds once the goal has held for ``hold`` seconds,
``mode='keep'`` (全程) also fails as soon as it stops holding.

The reward per second is ``speed`` less each ``weight * term`` (a term measures something to bring to zero); without
``rewards`` each condition brings its own terms. ``failures`` end the episode and cost ``penalty`` once.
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
    return thing(obs) if callable(thing) else getattr(obs, thing)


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
        return [4.0 * Distance(self.thing, self.target)]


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
        return [20.0 * Outside(self.thing, self.region), 5.0 * OffCentre(self.thing, self.region)]


class Aligned(Condition):
    """朝向对齐: the thing's up axis within ``within`` rad of ``axis`` (vertical, or an abstract direction)."""
    metric = 'angle_rad'

    def __init__(self, thing, axis='up', within=0.3):
        self.thing, self.axis, self.within = thing, axis, within

    def measure(self, obs):
        return _angle(self.thing, self.axis, obs)

    def rewards(self):
        return [10.0 * Angle(self.thing, self.axis)]


class JointAt(Condition):
    """关节角度: a joint within ``within`` of ``angle`` (rad, or m for a sliding joint)."""
    metric = 'angle_error_rad'

    def __init__(self, joint, angle, within=0.1):
        self.joint, self.angle, self.within = joint, angle, within

    def measure(self, obs):
        return (self.joint(obs) - self.angle).abs()

    def rewards(self):
        return [10.0 * JointError(self.joint, self.angle)]


class Then:
    """然后: stages in order; each counts once the ones before it have held."""

    def __init__(self, *stages):
        if len(stages) < 2:
            raise ValueError('Then needs two stages or more')
        self.stages = stages


# ---------------------------------------------------------------------------------------------------- reward terms
class Term:
    """Something to bring to zero, per environment [B]; ``weight * term`` is points per second per unit of it."""

    def __rmul__(self, weight):
        return Weighted(float(weight), self)

    __mul__ = __rmul__


class Weighted:
    def __init__(self, weight, term):
        self.weight, self.term = weight, term

    def __call__(self, obs):
        return self.weight * self.term(obs)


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


class Speed(Term):
    def __init__(self, thing):
        self.thing = thing

    def __call__(self, obs):
        return getattr(obs, self.thing).linear_velocity.norm(dim=-1)


class Approach(Term):
    """Speed towards a target, along the line joining them: negative when moving away. Unlike a distance penalty a
    constant, this says which way to go every step -- what a robot that has to walk there needs."""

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
    """A thing lower than ``below`` m (fell off its support)."""

    def __init__(self, thing, below=-0.05):
        self.thing, self.below = thing, below
        self.metric = f'dropped_{getattr(thing, "name", thing)}'

    def __call__(self, obs):
        return _height(self.thing, obs) < self.below


# ---------------------------------------------------------------------------------------------------------- compose
def compose(goal, *, mode='reach', hold=0.5, rewards=None, failures=(), penalty=5.0, bonus=100.0, speed=10.0,
            stage_bonus=STAGE_BONUS):
    """The Task class of a goal (a condition, conditions joined by ``&`` / ``|``, or ``Then`` of those).

    ``bonus`` is paid once on success (``mode='reach'``). Success ends the episode, and every second alive pays
    ``speed``, so the bonus has to be more than what staying on would still pay (``speed`` × the seconds left):
    otherwise finishing loses reward and the policy learns to hover next to the goal instead."""
    if mode not in ('reach', 'keep'):
        raise ValueError(f"mode must be 'reach' or 'keep', got {mode!r}")
    stages = list(goal.stages) if isinstance(goal, Then) else [goal]
    if mode == 'keep' and len(stages) > 1:
        raise ValueError("mode='keep' has no order: Then is for mode='reach'")
    leaves = [leaf for stage in stages for leaf in stage.leaves()]
    terms = list(rewards) if rewards is not None else [term for leaf in leaves for term in leaf.rewards()]
    failures = list(failures)
    names = [leaf.metric + (f'_{index}' if len(leaves) > 1 else '') for index, leaf in enumerate(leaves, 1)]

    class Task:
        goal_stages, reward_terms, failure_terms = stages, terms, failures

        def __init__(self):
            self.memory = TaskMemory()

        def evaluate(self, obs):
            dt = obs.simulation.step_dt[:, 0]
            metrics = {name: leaf.measure(obs) for name, leaf in zip(names, leaves)}
            reward = torch.full_like(dt, speed)
            if len(stages) == 1:
                done = stages[0].holds(obs)
            else:
                holds = torch.stack([stage.holds(obs) for stage in stages], 1)
                stage = self.memory.stage('stage', holds, dt)
                done = (stage == len(stages) - 1) & holds[:, -1]
                reward = reward + stage_bonus * stage
                metrics['stage'] = stage.float()
            held = self.memory.hold('done', done, dt)
            for term in terms:
                reward = reward - term(obs)
            failed = torch.zeros_like(done)
            for failure in failures:
                metrics[failure.metric] = failure(obs)
                failed = failed | metrics[failure.metric]
            if mode == 'keep':
                failed = failed | ~done
            # once: the reward is multiplied by step_dt, so divide it back out (a step length of 0 shows up now
            # and then right after a reset in some backends; it must not turn the reward into -inf)
            reward = reward - penalty * failed / dt.clamp(min=1e-6)
            # The goal must hold now as well: with hold=0 (touching is enough) held >= hold alone is always true.
            succeeded = done & (held >= hold) & ~failed
            if mode == 'reach':
                reward = reward + bonus * succeeded / dt.clamp(min=1e-6)
            metrics['held_s'] = held
            return {'reward': reward, 'success': succeeded, 'failure': failed, 'metrics': metrics}

    return Task
