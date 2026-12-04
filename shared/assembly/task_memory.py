"""Optional episode-local accumulators for Python tasks; reset by the native adapter."""
import torch


class TaskMemory:
    def __init__(self):
        self._values = {}

    def _get(self, name, value, shape=None):
        shape = value.shape if shape is None else shape
        if name not in self._values:
            self._values[name] = torch.zeros(shape, device=value.device, dtype=value.dtype)
        result = self._values[name]
        if tuple(result.shape) != tuple(shape):
            raise ValueError(f'Task memory shape changed for {name}')
        return result

    def hold(self, name, condition, dt):
        elapsed = self._get(name, dt)
        elapsed.copy_(torch.where(condition, elapsed + dt, 0))
        return elapsed.clone()

    def mean(self, name, value, window=None):
        count = self._get(name + '/count', value, (value.shape[0],))
        if window is None:
            total = self._get(name + '/sum', value)
            total.add_(value)
            count.add_(1)
            return total / count.reshape(-1, *([1] * (value.ndim - 1)))
        history = self._get(name + '/history', value, (value.shape[0], window, *value.shape[1:]))
        rows = torch.arange(value.shape[0], device=value.device)
        history[rows, count.long() % window] = value
        count.add_(1)
        return history.sum(dim=1) / count.clamp(max=window).reshape(-1, *([1] * (value.ndim - 1)))

    def rate(self, name, value, dt):
        """Change of value per second since the previous call; inf on the first call after a reset."""
        previous = self._get(name + '/previous', value)
        seen = self._get(name + '/seen', value, (value.shape[0],))
        shape = (-1, *([1] * (value.ndim - 1)))
        result = torch.where(seen.reshape(shape) > 0, (value - previous) / dt.reshape(shape), torch.inf)
        previous.copy_(value)
        seen.fill_(1)
        return result

    def state(self, name, like, shape=None):
        """A tensor of ``like``'s dtype and device (``shape``, default ``like``'s), zero when an episode begins, that
        the caller updates in place: what a term remembers between steps."""
        return self._get(name, like, shape)

    def total(self, name, value):
        """Running sum [B] of ``value`` since the episode began (this step included)."""
        result = self._get(name, value)
        result.add_(value)
        return result.clone()

    def stage(self, name, holds, dt):
        """Index [B] (long) of the first stage of a sequence not reached yet: ``holds`` [B, S] says which stages hold
        now; the index moves to the next stage once the current one holds, never back, until a reset. It stays at the
        last stage (S - 1) once there."""
        current = self._get(name, dt)
        index = current.long().clamp(max=holds.shape[1] - 1)
        rows = torch.arange(holds.shape[0], device=holds.device)
        current.add_((holds[rows, index] & (index < holds.shape[1] - 1)).to(current.dtype))
        return current.long()

    def reset(self, env_ids=None):
        for value in self._values.values():
            value[slice(None) if env_ids is None else env_ids] = 0
