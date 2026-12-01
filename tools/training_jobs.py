"""Training jobs the editor starts: one project's check -> train -> evaluate -> record, run in the background.

A job is a folder ``outputs/jobs/<id>/``: ``job.json`` (what it runs and where it is), one log per phase and the driver's
own log. The driver is ``python tools/training_jobs.py run <id>``, started in its own session, so the editor can close
and reopen and find it again (``jobs``, ``detail``), and stop it (``stop``: the whole process group). Every phase is the
same ``run.py`` command a person would type; nothing here trains or simulates. Without the editor::

    python tools/training_jobs.py start piper_pick
    python tools/training_jobs.py list

Phases: ``check`` (static, fails fast), ``train`` (its run folder comes from the "Frozen project" line), ``evaluate``
(the run's last checkpoint, on the run's frozen snapshot) and ``record`` (a short video of that policy). A failed
evaluate or record leaves the training result: the job is ``done`` with that phase marked failed. ``test`` evaluates
and records one checkpoint of a run (by default the last it saved, also of a stopped run); ``tensorboard`` serves every run
of the project for comparison (one server per runs folder, reused).
"""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'outputs' / 'jobs'
PHASES = ('check', 'train', 'evaluate', 'record')
PHASE_LABELS = {'check': '检查', 'train': '训练', 'evaluate': '评估', 'record': '录像'}
RECORD_STEPS = 300
RUNNING = ('queued', 'running', 'stopping')
_REEXEC_MARKER = 'RLINF_GROUP_INTERPRETER'  # shared/assembly/runtimes.py: set in a re-executed run.py
_ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')


# ---------------------------------------------------------------------------------------------------------- records
def _path(job_id):
    if not re.fullmatch(r'[\w.-]+', str(job_id or '')):
        raise KeyError(f'没有训练任务 {job_id}')
    return JOBS / job_id / 'job.json'


def _load(job_id):
    path = _path(job_id)
    if not path.is_file():
        raise KeyError(f'没有训练任务 {job_id}')
    return json.loads(path.read_text())


def _save(job):
    path = _path(job['id'])
    temporary = path.with_name('.job.json.tmp')
    temporary.write_text(json.dumps(job, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, path)


def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie (exited, not yet reaped by the editor that started it) is not running
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1][0] != 'Z'
    except (OSError, IndexError):
        return True


def _settled(job):
    """The record, with a driver that died without saying so (killed, the machine restarted) marked failed."""
    if job['status'] in RUNNING and not _alive(job.get('pid')):
        job['status'] = 'stopped' if job['status'] == 'stopping' else 'failed'
        job['error'] = job.get('error') or '训练进程已退出'
        job['ended'] = job.get('ended') or time.time()
        for phase in job['phases'].values():
            if phase['status'] == 'running':
                phase['status'] = job['status']
        _save(job)
    for test in job.get('tests', {}).values():
        if test['status'] in ('running', 'stopping') and not _alive(test.get('pid')):
            test.update(status='stopped' if test['status'] == 'stopping' else 'failed', phase=None,
                        ended=test.get('ended') or time.time(), error=test.get('error') or '测试进程已退出')
            _save(job)
    return job


def jobs(project=None):
    """Every job (newest first), or a project's."""
    if not JOBS.is_dir():
        return []
    found = []
    for folder in JOBS.iterdir():
        try:
            job = _settled(_load(folder.name))
        except (KeyError, ValueError, OSError):
            continue
        if project is None or job['project'] == project:
            found.append(job)
    return sorted(found, key=lambda job: job['created'], reverse=True)


def command(job, phase, checkpoint=None):
    """The run.py command of a phase, as a person would type it (``run.sh`` picks the interpreter the same way);
    evaluate and record use ``checkpoint`` (default: the training's last)."""
    project = job['project']
    if phase == 'check':
        return ['bash', 'run.sh', 'check', project]
    if phase == 'train':
        return ['bash', 'run.sh', 'train', project]
    snapshot, checkpoint = job.get('snapshot'), checkpoint or job.get('checkpoint')
    if not snapshot or not checkpoint:
        raise ValueError(f'{PHASE_LABELS[phase]}需要训练产生的快照和检查点')
    if phase == 'evaluate':
        return ['bash', 'run.sh', 'evaluate', project, '--snapshot', snapshot, f'runner.ckpt_path={checkpoint}']
    return ['bash', 'run.sh', 'record', project, '--snapshot', snapshot, '--actions', 'policy',
            '--checkpoint', checkpoint, '--steps', str(RECORD_STEPS)]


# ------------------------------------------------------------------------------------------------------------ start
def start(project, phases=PHASES):
    """Start a job for ``project`` (a folder of projects/) in the background; returns its record. One job per project
    runs at a time."""
    if not (ROOT / 'projects' / project / 'train.yaml').is_file():
        raise ValueError(f'projects/{project} 没有 train.yaml，不能训练')
    busy = _busy(project)
    if busy:
        raise ValueError(f'{project} 有训练或测试在进行（{busy}）；等它结束或先停止')
    phases = [phase for phase in PHASES if phase in phases]
    created = time.time()
    job_id = f'{datetime.fromtimestamp(created).strftime("%Y%m%d_%H%M%S")}_{project}'
    folder = JOBS / job_id
    folder.mkdir(parents=True)
    job = {'id': job_id, 'project': project, 'created': created, 'started': None, 'ended': None,
           'status': 'queued', 'phase': None, 'error': None, 'pid': None,
           'phases': {phase: {'status': 'pending', 'started': None, 'ended': None, 'exit_code': None}
                      for phase in phases},
           'run': None, 'snapshot': None, 'checkpoint': None, 'evaluation': None, 'video': None, 'progress': None,
           'tests': {}}
    job['status'] = 'running'
    _save(job)
    _spawn(job)
    return job


def _busy(project):
    for other in jobs(project):
        if other['status'] in RUNNING or any(test['status'] == 'running' for test in other.get('tests', {}).values()):
            return other['id']
    return None


def checkpoints(job):
    """``[{step, size, full}]`` the run kept: ``full`` can resume training, the rest are the policy weights only
    (``runner.keep_old_weights``); every one can be tested."""
    run = job.get('run') or (str(Path(_trained(job)[0]).parent) if _trained(job)[0] else None)
    found = []
    for folder in Path(run).glob('*/checkpoints/global_step_*') if run else ():
        if (folder / 'actor' / 'model_state_dict' / 'full_weights.pt').is_file():
            size = sum(item.stat().st_size for item in folder.rglob('*') if item.is_file())
            found.append({'step': int(folder.name.rpartition('_')[2]), 'size': size,
                          'full': (folder / 'actor' / 'dcp_checkpoint').is_dir()})
    return sorted(found, key=lambda item: item['step'])


def _checkpoint_of(job, step):
    found = [folder for folder in Path(job['run']).glob(f'*/checkpoints/global_step_{int(step)}')
             if (folder / 'actor' / 'model_state_dict' / 'full_weights.pt').is_file()]
    if not found:
        raise ValueError(f'第 {step} 轮没有存下的权重')
    return str(found[0] / 'actor' / 'model_state_dict' / 'full_weights.pt')


def test(job_id, step=None):
    """Evaluate and record one checkpoint of a run (default: the last it saved, also when the training was stopped
    part way), in the background; the result is the run's ``tests[step]``."""
    job = _settled(_load(job_id))
    busy = _busy(job['project'])
    if busy:
        raise ValueError(f'{job["project"]} 有训练或测试在进行（{busy}）；等它结束或先停止')
    job['snapshot'], job['checkpoint'] = _trained(job)
    if not job['checkpoint']:
        raise ValueError('这次运行没有存下检查点，不能测试')
    job['run'] = str(Path(job['snapshot']).parent)
    step = int(step) if step is not None else _step_of(job['checkpoint'])
    _checkpoint_of(job, step)
    job.setdefault('tests', {})[str(step)] = {'step': step, 'status': 'running', 'phase': None, 'pid': None,
                                             'started': time.time(), 'ended': None, 'error': None,
                                             'evaluation': None, 'video': None}
    _save(job)
    with open(JOBS / job['id'] / 'driver.log', 'ab') as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run-test', job['id'], str(step)],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    job['tests'][str(step)]['pid'] = process.pid
    _save(job)
    return job


def _step_of(checkpoint):
    return int(re.search(r'global_step_(\d+)', checkpoint).group(1))


def _spawn(job):
    with open(JOBS / job['id'] / 'driver.log', 'ab') as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run', job['id']], cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    job['pid'] = process.pid
    _save(job)


def stop(job_id):
    """Stop a running job: its whole process group (the phase's run.py and what it started)."""
    job = _settled(_load(job_id))
    testing = [test for test in job.get('tests', {}).values() if test['status'] == 'running']
    if job['status'] not in RUNNING and not testing:
        return job
    if job['status'] in RUNNING:
        job['status'] = 'stopping'
    for test in testing:
        test['status'] = 'stopping'
    _save(job)
    for pid in [job['pid']] * (job['status'] == 'stopping') + [test['pid'] for test in testing]:
        _kill_group(pid)
    return _settled(_load(job_id))


def _kill_group(pid):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError, TypeError):
            return
        for _ in range(50):
            if not _alive(pid):
                return
            time.sleep(.1)


# ------------------------------------------------------------------------------------------------------- the driver
def _phase_log(job_id, phase):
    return JOBS / job_id / f'{phase}.log'


def _latest_checkpoint(run):
    best = None
    for folder in Path(run).glob('*/checkpoints/global_step_*'):
        weights = folder / 'actor' / 'model_state_dict' / 'full_weights.pt'
        step = int(folder.name.rpartition('_')[2])
        if weights.is_file() and (best is None or step > best[0]):
            best = (step, weights)
    return str(best[1]) if best else None


def _trained(job):
    """``(snapshot, checkpoint)`` the training left, also for a run stopped part way (its train log names the run;
    the last checkpoint saved before the stop is tested)."""
    snapshot = job.get('snapshot')
    if not snapshot:
        log = _phase_log(job['id'], 'train')
        frozen = re.search(r'Frozen project: (\S+)', _ANSI.sub('', log.read_text(errors='replace'))) \
            if log.is_file() else None
        snapshot = frozen.group(1) if frozen else None
    return snapshot, (_latest_checkpoint(Path(snapshot).parent) if snapshot else None)


EVAL_LINE = re.compile(r"'eval/([\w/]+)': (?:array\()?(-?[\d.]+(?:e-?\d+)?)")


def _evaluation(text):
    """``{name: value}`` of the evaluation the log printed last (``eval/success_once``, ``eval/task/...``)."""
    found = {}
    for line in text.splitlines():
        if "'eval/" in line:
            found = {name: float(value) for name, value in EVAL_LINE.findall(line)}
    return found or None


def _execute(arguments, log_path):
    """Run one command into its log; ``(exit code, the log's text)``."""
    with open(log_path, 'ab') as log:
        log.write(('$ ' + ' '.join(arguments) + '\n').encode())
        log.flush()
        # Nothing here opens a window. With DISPLAY set, record draws through a desktop GL window, which gives blank
        # frames when nobody is looking at it; without it the visualizer renders offscreen (EGL).
        # Nor does it inherit run.py's re-exec marker (an editor started by run.py has it): the command picks its
        # interpreter afresh, as typed by hand.
        environment = {key: value for key, value in os.environ.items() if key not in ('DISPLAY', _REEXEC_MARKER)}
        code = subprocess.call(arguments, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               env=environment)
    return code, _ANSI.sub('', log_path.read_text(errors='replace'))


def _video(text):
    ready = re.findall(r'Preview ready: .*output=(\S+)', text)
    video = Path(ready[-1]) / 'preview.mp4' if ready else None
    return str(video) if video and video.is_file() else None


def _run_phase(job, phase):
    log_path = _phase_log(job['id'], phase)
    entry = job['phases'][phase]
    entry.update(status='running', started=time.time())
    job['phase'] = job['last_phase'] = phase
    _save(job)
    code, text = _execute(command(job, phase), log_path)
    job = _load(job['id'])
    entry = job['phases'][phase]
    entry.update(exit_code=code, ended=time.time(), status='done' if code == 0 else 'failed')
    if phase == 'train':
        job['snapshot'], job['checkpoint'] = _trained(job)
        if job['snapshot']:
            job['run'] = str(Path(job['snapshot']).parent)
            if job['checkpoint'] is None and code == 0:
                entry['status'] = 'failed'
                job['error'] = '训练结束但没有检查点'
    elif phase == 'evaluate':
        job['evaluation'] = _evaluation(text)
    elif phase == 'record':
        job['video'] = _video(text)
    if phase in ('evaluate', 'record') and job.get('checkpoint'):  # the last checkpoint's test is this one
        step = _step_of(job['checkpoint'])
        test = job.setdefault('tests', {}).setdefault(str(step), {
            'step': step, 'status': 'done', 'phase': None, 'pid': None, 'started': entry['started'], 'ended': None,
            'error': None, 'evaluation': None, 'video': None})
        test.update(evaluation=job['evaluation'], video=job['video'], ended=entry['ended'])
    _save(job)
    return job, entry['status'] == 'done'


def drive_test(job_id, step):
    """The process of ``test``: evaluate, then record, the run's checkpoint of ``step``."""
    job = _load(job_id)
    key = str(int(step))
    checkpoint = _checkpoint_of(job, step)
    for phase in ('evaluate', 'record'):
        job = _load(job_id)
        job['tests'][key].update(phase=phase, pid=os.getpid())
        _save(job)
        code, text = _execute(command(job, phase, checkpoint), _test_log(job_id, key, phase))
        job = _load(job_id)
        test = job['tests'][key]
        if phase == 'evaluate':
            test['evaluation'] = _evaluation(text)
            if code or not test['evaluation']:
                test['error'] = f'评估失败（退出码 {code}）'
        else:
            test['video'] = _video(text)
            if code or not test['video']:
                test['error'] = test['error'] or f'录像失败（退出码 {code}）'
        _save(job)
    test.update(status='failed' if test['error'] and not test['evaluation'] else 'done', phase=None, ended=time.time())
    if checkpoint == job.get('checkpoint'):
        job['evaluation'], job['video'] = test['evaluation'] or job.get('evaluation'), test['video'] or job.get('video')
    _save(job)
    return 0 if test['status'] == 'done' else 1


def _test_log(job_id, step, phase):
    return JOBS / job_id / f'test_{step}_{phase}.log'


def drive(job_id):
    """The job's process: its phases in order. check and train stop the job when they fail; evaluate and record only
    mark themselves."""
    job = _load(job_id)
    job.update(status='running', started=job.get('started') or time.time(), ended=None, error=None, pid=os.getpid())
    _save(job)
    for phase in [phase for phase in PHASES if job['phases'].get(phase, {}).get('status') == 'pending']:
        if phase in ('evaluate', 'record') and not job.get('checkpoint'):
            job['phases'][phase]['status'] = 'skipped'
            _save(job)
            continue
        job, ok = _run_phase(job, phase)
        if not ok and phase in ('check', 'train'):
            job.update(status='failed', ended=time.time(),
                       error=job.get('error') or f'{PHASE_LABELS[phase]}失败（退出码 {job["phases"][phase]["exit_code"]}）')
            for later in PHASES[PHASES.index(phase) + 1:]:
                if later in job['phases']:
                    job['phases'][later]['status'] = 'skipped'
            _save(job)
            return 1
    job.update(status='done', ended=time.time(), phase=None)
    _save(job)
    return 0


# ------------------------------------------------------------------------------------------------- what the page reads
TRAIN_STEP = re.compile(r'Global Step:\s*(\d+)\s*/\s*(\d+)')


def _tail(path, lines=60):
    if not path.is_file():
        return ''
    with open(path, 'rb') as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 64_000))
        text = _ANSI.sub('', handle.read().decode(errors='replace'))
    kept = [line.rstrip() for line in text.replace('\r', '\n').splitlines()
            if line.strip() and not set(line.strip()) <= set('│─╭╮╰╯├┤ ')]
    return '\n'.join(kept[-lines:])


def _progress(job):
    log = _phase_log(job['id'], 'train')
    if not log.is_file():
        return None
    with open(log, 'rb') as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 32_000))
        found = TRAIN_STEP.findall(handle.read().decode(errors='replace'))
    if not found:
        return None
    step, total = map(int, found[-1])
    return {'step': step, 'total': total}


# The groups of the curves card. 概览 is the episode outcome; the rest are every scalar the run logged, by prefix.
CURVE_GROUPS = (('overview', '概览'), ('task', '任务'), ('train', '训练'), ('rollout', '采样'), ('time', '耗时'))
OVERVIEW = (('env/success_once', '成功率'), ('env/return', '回报'), ('env/fail_once', '失败率'),
            ('env/episode_len', '回合长度'), ('env/reward', '每步奖励'))
LABELS = dict(OVERVIEW) | {
    'train/actor/policy_loss': '策略损失', 'train/critic/value_loss': '价值损失', 'train/actor/entropy': '熵',
    'train/actor/approx_kl': 'KL 散度', 'train/actor/clip_fraction': '裁剪比例', 'train/actor/grad_norm': '梯度范数',
    'train/actor/lr': '学习率', 'train/critic/explained_variance': '价值解释方差', 'train/actor/total_loss': '总损失',
    'rollout/rewards': '采样奖励', 'rollout/returns_mean': '回报均值', 'rollout/advantages_mean': '优势均值',
    'env/num_trajectories': '回合数', 'time/step': '每轮耗时', 'time/generate_rollouts': '采样耗时',
    'time/actor_training': '更新耗时'}
_EVENTS = {}


def _group_of(tag):
    if tag in dict(OVERVIEW):
        return 'overview'
    if tag.startswith('env/task/'):
        return 'task'
    if tag == 'env/num_trajectories' or tag.startswith('rollout/'):
        return 'rollout'
    head = tag.partition('/')[0]
    return head if head in ('train', 'time') else None


def _scalars(run):
    """The run's TensorBoard records, kept loaded: reloading reads only what was written since."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    folder = str(Path(run) / 'tensorboard')
    if folder not in _EVENTS:
        _EVENTS[folder] = EventAccumulator(folder, size_guidance={'scalars': 0})
    _EVENTS[folder].Reload()
    return _EVENTS[folder]


def curves(job, group='overview', limit=300):
    """``{groups: [[key, label, count]], group, items: [{tag, label, points: [[step, value]]}]}`` of the run's
    TensorBoard scalars in one group (read in place; ``limit`` points per curve, the last one always kept)."""
    run = job.get('run')
    events = _scalars(run) if run and (Path(run) / 'tensorboard').is_dir() else None
    tags = events.Tags().get('scalars', []) if events else []
    grouped = {key: [] for key, _ in CURVE_GROUPS}
    for tag in tags:
        if _group_of(tag):
            grouped[_group_of(tag)].append(tag)
    grouped['overview'] = [tag for tag, _ in OVERVIEW if tag in grouped['overview']]
    for key in ('task', 'train', 'rollout', 'time'):
        grouped[key].sort(key=lambda tag: (tag not in LABELS, tag))
    group = group if group in grouped else 'overview'
    items = []
    for tag in grouped[group]:
        points = [(event.step, event.value) for event in events.Scalars(tag)]
        stride = max(1, -(-len(points) // limit))
        kept = points[::stride]
        if points and kept[-1] != points[-1]:
            kept.append(points[-1])
        label = LABELS.get(tag) or tag.split('/', 1)[1].replace('task/', '', 1)
        items.append({'tag': tag, 'label': label, 'points': [[step, round(value, 6)] for step, value in kept]})
    return {'groups': [[key, label, len(grouped[key])] for key, label in CURVE_GROUPS if grouped[key]],
            'group': group, 'items': items}


def detail(job_id, log_lines=60, group='overview'):
    """A job with what the page shows: training progress, one group of curves and the current (or last) phase's log
    tail."""
    job = _settled(_load(job_id))
    if not job.get('run') and _trained(job)[0]:  # still training: the run folder is named in its log already
        job['run'] = str(Path(_trained(job)[0]).parent)
    running = next((test for test in job.get('tests', {}).values() if test['status'] in ('running', 'stopping')), None)
    if running:
        log_phase = running.get('phase') or 'evaluate'
        return {**job, 'progress': _progress(job), 'curves': curves(job, group), 'checkpoints': checkpoints(job),
                'log_phase': log_phase, 'log_label': f'第 {running["step"]} 轮 · {PHASE_LABELS[log_phase]}',
                'log': _tail(_test_log(job_id, running['step'], log_phase), log_lines), 'commands': {}}
    phase = job.get('phase') or job.get('last_phase') or next((name for name in reversed(PHASES) if name in job['phases']
                                      and job['phases'][name]['status'] not in ('pending', 'skipped')), 'check')
    return {**job, 'progress': _progress(job), 'curves': curves(job, group), 'log_phase': phase,
            'log': _tail(_phase_log(job_id, phase), log_lines),
            'commands': {name: ' '.join(command(job, name)) for name in job['phases']
                         if name in ('check', 'train') or (job.get('snapshot') and job.get('checkpoint'))},
            'checkpoints': checkpoints(job)}


def video(job_id, step=None):
    """The job's recorded video file, or that of its test of checkpoint ``step`` (bytes are served by the editor)."""
    job = _load(job_id)
    found = job.get('video') if step in (None, '') else (job.get('tests', {}).get(str(step)) or {}).get('video')
    path = Path(found or '')
    if not found or not path.is_file() or JOBS.parent not in path.resolve().parents:
        raise KeyError('这个任务没有录像')
    return path


def tensorboard(job_id, host='127.0.0.1'):
    """TensorBoard on every run of the job's project (one server per runs folder, reused while it lives); returns
    its port. ``host`` is where the editor listens, so a browser that reaches the editor reaches this too."""
    job = _load(job_id)
    if not job.get('run'):
        job['snapshot'], _ = _trained(job)
        if not job['snapshot']:
            raise ValueError('这次运行还没有训练记录')
        job['run'] = str(Path(job['snapshot']).parent)
    logdir = str(Path(job['run']).parent)
    state_path = JOBS / 'tensorboard.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    known = state.get(logdir)
    if known and _alive(known['pid']) and _listening(known['port']):
        return {'port': known['port'], 'run': Path(job['run']).name}
    import importlib.util
    if importlib.util.find_spec('tensorboard') is None:
        raise ValueError('这个环境没有安装 tensorboard（train 组）')
    import socket
    with socket.socket() as probe:
        probe.bind(('', 0))
        port = probe.getsockname()[1]
    bind = ['--bind_all'] if host in ('0.0.0.0', '::', '') else ['--host', host]
    JOBS.mkdir(parents=True, exist_ok=True)
    with open(JOBS / 'tensorboard.log', 'ab') as log:
        process = subprocess.Popen([sys.executable, '-m', 'tensorboard.main', '--logdir', logdir, '--port', str(port),
                                    *bind, '--reload_interval', '15'], cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(150):
        if _listening(port):
            break
        if process.poll() is not None:
            raise ValueError(f'TensorBoard 没有启动（见 {JOBS / "tensorboard.log"}）')
        time.sleep(.1)
    state[logdir] = {'pid': process.pid, 'port': port}
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    return {'port': port, 'run': Path(job['run']).name}


def _listening(port):
    import socket
    with socket.socket() as probe:
        probe.settimeout(.2)
        return probe.connect_ex(('127.0.0.1', port)) == 0


def main(arguments=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('start', 'run', 'run-test', 'stop', 'list', 'test', 'tensorboard'))
    parser.add_argument('target', nargs='?')
    parser.add_argument('step', nargs='?', help='test / run-test: the checkpoint (training step); default the last')
    args = parser.parse_args(arguments)
    if args.action == 'run':
        return drive(args.target)
    if args.action == 'run-test':
        return drive_test(args.target, args.step)
    if args.action == 'start':
        print(json.dumps(start(args.target), indent=2, ensure_ascii=False))
    elif args.action == 'test':
        print(json.dumps(test(args.target, args.step), indent=2, ensure_ascii=False))
    elif args.action == 'tensorboard':
        print(json.dumps(tensorboard(args.target), indent=2, ensure_ascii=False))
    elif args.action == 'stop':
        print(json.dumps(stop(args.target), indent=2, ensure_ascii=False))
    else:
        for job in jobs(args.target):
            print(f'{job["id"]}  {job["status"]:<8} {job.get("phase") or ""}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
