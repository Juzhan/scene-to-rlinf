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
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import servers as _servers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'outputs' / 'jobs'
PHASES = ('check', 'train', 'evaluate', 'record')
PHASE_LABELS = {'check': '检查', 'train': '训练', 'evaluate': '评估', 'record': '录像'}
RECORD_STEPS = 300
RUNNING = ('queued', 'running', 'stopping')
JOB_LABELS = {'queued': '排队中', 'running': '训练中', 'stopping': '停止中', 'done': '完成', 'failed': '失败', 'stopped': '已停止'}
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


def _test_progress(test):
    """How far a checkpoint's test has come: a later start (重新测试) first, then its status, phase and results."""
    status = {'running': 0, 'stopping': 1}.get(test.get('status'), 2)
    phase = {'evaluate': 1, 'record': 2}.get(test.get('phase'), 0)
    return (test.get('started') or 0, status, phase, bool(test.get('evaluation')), bool(test.get('video')))


def _save(job):
    """Write the record. A run's driver and a test of one of its checkpoints (边训练边测试) each save their own copy:
    under a lock, the tests on disk are merged in, each checkpoint's furthest along kept, so neither undoes the other."""
    import fcntl
    path = _path(job['id'])
    with open(path.with_name('.lock'), 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            disk = json.loads(path.read_text()).get('tests') or {}
        except (OSError, ValueError):
            disk = {}
        tests = dict(job.get('tests') or {})
        for step, theirs in disk.items():
            if step not in tests or _test_progress(theirs) > _test_progress(tests[step]):
                tests[step] = theirs
        if tests:
            job['tests'] = tests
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
    """Every job (newest first), or a project's (with its runs started from the terminal, ``adopt``)."""
    if project is not None:
        adopt(project)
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


def adopt(project, settle=120.0):
    """Training runs of ``project`` started from the terminal (``run.py train``; they have no job): recorded as jobs
    too, so the training page lists them and can test and download them. ``done`` when the last checkpoint is the
    recipe's last epoch, else ``stopped``. A run whose files changed in the last ``settle`` seconds may still be
    training: it is left for a later call."""
    runs = ROOT / 'outputs' / project / 'runs'
    if not runs.is_dir():
        return
    known = set()
    for folder in JOBS.iterdir() if JOBS.is_dir() else ():
        try:
            job = _load(folder.name)
        except (KeyError, ValueError, OSError):
            continue
        if job.get('project') == project:
            for path in (job.get('run'), job.get('snapshot') and str(Path(job['snapshot']).parent)):
                if path:
                    known.add(str(Path(path).resolve()))
    for run in sorted(runs.iterdir()):
        snapshot = run / 'snapshot'
        if not snapshot.is_dir() or str(run.resolve()) in known:
            continue
        checkpoint = _latest_checkpoint(run)
        if not checkpoint:
            continue
        newest = max((path.stat().st_mtime for path in run.rglob('*') if path.is_file()), default=0.0)
        if time.time() - newest < settle:
            continue
        try:
            from omegaconf import OmegaConf
            epochs = OmegaConf.select(OmegaConf.load(snapshot / 'train.yaml'), 'runner.max_epochs')
        except Exception:  # noqa: BLE001 - a snapshot without a readable recipe: done if it has weights at all
            epochs = None
        status = 'done' if epochs is None or _step_of(checkpoint) >= int(epochs) else 'stopped'
        created = snapshot.stat().st_mtime
        job_id = f'{datetime.fromtimestamp(created).strftime("%Y%m%d_%H%M%S")}_{project}_{run.name[-6:]}'
        if _path(job_id).is_file():
            continue
        _path(job_id).parent.mkdir(parents=True, exist_ok=True)
        _save({'id': job_id, 'project': project, 'server': None, 'created': created, 'started': created,
               'ended': newest, 'status': status, 'phase': None, 'error': None, 'pid': None, 'origin': 'terminal',
               'phases': {'train': {'status': status, 'started': created, 'ended': newest, 'exit_code': 0}},
               'run': str(run), 'snapshot': str(snapshot), 'checkpoint': checkpoint, 'evaluation': None, 'video': None,
               'progress': None, 'tests': {}, 'camera': None})


def command(job, phase, checkpoint=None, episodes=None):
    """The run.py command of a phase, as a person would type it (``run.sh`` picks the interpreter the same way);
    evaluate and record use ``checkpoint`` (default: the training's last). A record of ``episodes`` (a quick test)
    runs until that many episodes have ended, at most their full length."""
    project = job['project']
    source = ['--source', job['source']] if job.get('source') else []
    if phase == 'check':
        return ['bash', 'run.sh', 'check', project, *source]
    if phase == 'train':
        start = job.get('init') or {}
        if not start.get('checkpoint'):
            return ['bash', 'run.sh', 'train', project, *source]
        weights = start['checkpoint']
        entry = _server(job)
        if entry:
            weights = _servers.remote_path(entry, weights)
        # Initialized from those weights, the project as it is now (task and rewards may have changed; the policy's
        # inputs and actions may not: run.py checks them against that run's snapshot). Optimizer and epochs start anew.
        return ['bash', 'run.sh', 'train', project, *source, '--allow-scene-change', f'++actor.model.initial_checkpoint={weights}']
    snapshot, checkpoint = job.get('snapshot'), checkpoint or job.get('checkpoint')
    if not snapshot or not checkpoint:
        raise ValueError(f'{PHASE_LABELS[phase]}需要训练产生的快照和检查点')
    entry = _server(job)
    if entry:  # the records are copies of the server's: the command names the server's own files
        snapshot, checkpoint = _servers.remote_path(entry, snapshot), _servers.remote_path(entry, checkpoint)
    if phase == 'evaluate':
        return ['bash', 'run.sh', 'evaluate', project, '--snapshot', snapshot, f'runner.ckpt_path={checkpoint}']
    view = job.get('camera') or {}
    camera = [*('--camera-eye', *(f'{float(value):.3f}' for value in view['eye'])),
              *('--camera-target', *(f'{float(value):.3f}' for value in view['target']))] if view.get('eye') else []
    if episodes:
        steps = episodes * (_episode_steps(job) or RECORD_STEPS) + 1
        # One environment needs no GPU for its physics: on the CPU it leaves a training run beside it its GPU (only the
        # picture is drawn there, ~1 GB). Isaac Lab 3's Newton runs there; mjlab is not checked on the CPU yet.
        device = ['env.train.init_params.device=cpu'] if _backend(job) == 'isaaclab3' else []
        # A look at an older run: the shared code may have changed since it trained (the result says so); its policy
        # interface is still checked against the snapshot.
        return ['bash', 'run.sh', 'record', project, '--snapshot', snapshot, '--actions', 'policy',
                '--checkpoint', checkpoint, '--episodes', str(episodes), '--steps', str(steps), '--allow-shared-change',
                *camera, *device]
    return ['bash', 'run.sh', 'record', project, '--snapshot', snapshot, '--actions', 'policy',
            '--checkpoint', checkpoint, '--steps', str(RECORD_STEPS), *camera]


def _backend(job):
    """The simulator backend the run's recipe names (env.train.init_params.backend), isaaclab3 when it names none."""
    try:
        import yaml
        recipe = yaml.safe_load((Path(job['snapshot']) / 'train.yaml').read_text()) or {}
        return recipe['env']['train']['init_params'].get('backend') or 'isaaclab3'
    except (OSError, KeyError, TypeError, AttributeError):
        return 'isaaclab3'


def _episode_steps(job):
    """The longest an episode of the run's recipe lasts (env.train.max_episode_steps of its snapshot), or None."""
    try:
        import yaml
        recipe = yaml.safe_load((Path(job['snapshot']) / 'train.yaml').read_text()) or {}
        return int(recipe['env']['train']['max_episode_steps'])
    except (OSError, KeyError, TypeError, ValueError):
        return None


QUICK_STEPS = 600  # a quick test watches two episodes when they are this short, one when longer


def _failure(text):
    """The error a failed command ended with, said shortly: its last ``SomethingError: message`` line."""
    found = re.findall(r'^\w*(?:Error|Exception): (.+)$', text, re.M)
    if not found:
        return None
    said = found[-1].strip()
    return '测试失败：' + (said if len(said) <= 240 else said[:240] + '…')


def _quick_result(text, job=None):
    """A quick test's outcome from the record's report: ``{episodes: [{end, return, steps}], success_once, fail_once,
    return, episode_len, num_trajectories, quick}`` in the evaluation's terms, or None."""
    found = re.findall(r'^Report: (\S+)', text, re.M)
    try:
        report = json.loads(Path(_here(job, found[-1])).read_text()) if found else {}
    except (OSError, ValueError):
        report = {}
    episodes = report.get('episodes')
    if not episodes:
        return None
    count = len(episodes)
    mean = lambda values: sum(values) / count
    changed = [Path(path).name for path in (report.get('project') or {}).get('shared_changes') or []]
    return {'episodes': episodes, 'num_trajectories': count, 'quick': True, 'shared_changed': changed,
            'success_once': mean([item['end'] == 'success' for item in episodes]),
            'fail_once': mean([item['end'] == 'failure' for item in episodes]),
            'return': mean([item['return'] for item in episodes]), 'episode_len': mean([item['steps'] for item in episodes])}


# ------------------------------------------------------------------------------------------------------------ start
def start(project, phases=PHASES, server=None, camera=None, init=None):
    """Start a job for ``project`` (a folder of projects/) in the background, here or on registered ``server``;
    returns its record. One job per project runs at a time. ``camera`` ``{'eye', 'target'}``: the viewpoint the
    videos are recorded from (the editor's view when it was started; default: the backend's own). ``init``
    ``{'job', 'step'}``: start from the weights a run of this project saved at that epoch (not a resume: the
    optimizer, the learning-rate schedule and the epoch count start anew)."""
    if not isinstance(project, str) or not project.isidentifier():
        raise ValueError('项目名必须是 Python 标识符')
    from tools.editor_files import project_lock
    with project_lock(ROOT / 'projects' / project, ROOT / 'outputs' / 'editor'):
        if not (ROOT / 'projects' / project / 'train.yaml').is_file():
            raise ValueError(f'projects/{project} 没有 train.yaml，不能训练')
        if server:
            _servers.server(server)
        busy = _busy(project)
        if busy:
            raise ValueError(f'{project} 有训练或测试在进行（{busy}）；等它结束或先停止')
        phases = [phase for phase in PHASES if phase in phases]
        if init:
            source = _load(init['job'])
            if source['project'] != project:
                raise ValueError('只能从这个项目自己的存档接着训练')
            if (source.get('server') or None) != (server or None):
                raise ValueError(f'那次训练的存档在{source.get("server") or "本机"}：接着训练要在同一台机器上')
            init = {'job': source['id'], 'step': int(init['step']), 'checkpoint': _checkpoint_of(source, init['step'])}
        created = time.time()
        import uuid
        job_id = f'{datetime.fromtimestamp(created).strftime("%Y%m%d_%H%M%S")}_{project}_{uuid.uuid4().hex[:6]}'
        folder = JOBS / job_id
        folder.mkdir(parents=True)
        job = {'id': job_id, 'project': project, 'server': server or None, 'created': created, 'started': None, 'ended': None,
               'status': 'queued', 'phase': None, 'error': None, 'pid': None,
               'phases': {phase: {'status': 'pending', 'started': None, 'ended': None, 'exit_code': None}
                          for phase in phases},
               'run': None, 'snapshot': None, 'checkpoint': None, 'evaluation': None, 'video': None, 'progress': None,
               'tests': {}, 'camera': camera if camera and camera.get('eye') and camera.get('target') else None,
               'envs': recipe_envs(project),
               'init': init or None}
        # Local submissions freeze source before the worker starts. Remote synchronization remains
        # the existing server adapter's responsibility until it can carry a frozen submission too.
        job['source'], job['source_commit'] = None, None
        if not server:
            from tools.editor_files import GitHistory, source_files, read_text
            from tools.editor_checks import freeze_source
            root = ROOT / 'projects' / project
            contents = {name: read_text(root / name) for name in source_files(root)}
            revision = GitHistory(root, ROOT / 'outputs' / 'editor').record(contents, '提交训练')
            job['source'] = str(freeze_source(root, folder / 'source' / ('_submission_' + uuid.uuid4().hex), contents, revision))
            job['source_commit'] = revision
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
            # a server's run copies only the weights here; whether resuming is possible there is not known here
            full = None if job.get('server') else (folder / 'actor' / 'dcp_checkpoint').is_dir()
            found.append({'step': int(folder.name.rpartition('_')[2]), 'size': size, 'full': full})
    return sorted(found, key=lambda item: item['step'])


def _checkpoint_of(job, step):
    run = job.get('run') or (str(Path(_trained(job)[0]).parent) if _trained(job)[0] else None)
    if not run:
        raise ValueError(f'第 {step} 轮没有存下的权重')
    found = [folder for folder in Path(run).glob(f'*/checkpoints/global_step_{int(step)}')
             if (folder / 'actor' / 'model_state_dict' / 'full_weights.pt').is_file()]
    if not found:
        raise ValueError(f'第 {step} 轮没有存下的权重')
    return str(found[0] / 'actor' / 'model_state_dict' / 'full_weights.pt')


def test(job_id, step=None):
    """Evaluate and record one checkpoint of a run (default: the last it saved, also when the training was stopped
    part way), in the background; the result is the run's ``tests[step]``."""
    job = _settled(_load(job_id))
    busy = _busy(job['project'])
    training = job['status'] in RUNNING and job.get('phase') == 'train'
    if busy and not (busy == job_id and training and not _testing(job['project'])):
        raise ValueError(f'{job["project"]} 有训练或测试在进行（{busy}）；等它结束或先停止')
    snapshot, checkpoint = _trained(job)
    if not checkpoint:
        raise ValueError('这次运行没有存下检查点，不能测试')
    if training:  # a second simulation beside the training: only when the GPU has room for it
        _room_for_test(job, snapshot)
    else:  # the run's own result is its last checkpoint; while it trains that is not decided yet
        job['snapshot'], job['checkpoint'] = snapshot, checkpoint
    job['snapshot'] = job.get('snapshot') or snapshot
    job['run'] = str(Path(snapshot).parent)
    step = int(step) if step is not None else _step_of(checkpoint)
    _checkpoint_of(job, step)
    before = (job.get('tests') or {}).get(str(step)) or {}
    # a full evaluation of this checkpoint (the run's evaluate phase) stays; a quick test only adds its look
    full = before.get('evaluation') if not (before.get('evaluation') or {}).get('quick') else None
    job.setdefault('tests', {})[str(step)] = {'step': step, 'status': 'running', 'phase': None, 'pid': None,
                                             'started': time.time(), 'ended': None, 'error': None,
                                             'evaluation': full, 'video': None, 'quick': None}
    _save(job)
    with open(JOBS / job['id'] / 'driver.log', 'ab') as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run-test', job['id'], str(step)],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env={**os.environ, JOB_TAG: f'{job["id"]}/test/{step}'})
    job['tests'][str(step)]['pid'] = process.pid
    _save(job)
    return job


def _testing(project):
    """The run of ``project`` with a test going on, or None."""
    return next((other['id'] for other in jobs(project)
                 if any(test['status'] in ('running', 'stopping') for test in other.get('tests', {}).values())), None)


QUICK_TEST_MB = 1536  # a quick test on the CPU (isaaclab3) still draws its picture on the GPU: ~1.1 GB measured


def _room_for_test(job, snapshot):
    """Raise when a quick test would not fit beside the training in GPU memory: ~1.5 GB when its physics runs on the
    CPU (isaaclab3), else what every run of the project takes regardless of its environments (memory_need's fixed
    part), against the GPU with most room."""
    if _server(job):
        return
    if _backend({**job, 'snapshot': snapshot}) == 'isaaclab3':
        needed = QUICK_TEST_MB
    else:
        need = memory_need(job['project'], job.get('envs') or 1)
        needed = need['base_mb'] if need else None
    free = max((gpu['free_mb'] for gpu in gpu_status()), default=None)
    if needed and free is not None and needed > free * .92:
        raise ValueError(f'显存不够边训练边测试：空闲 {free / 1024:.1f} GB，测试约需 {needed / 1024:.1f} GB；'
                         '等训练结束再测，或关掉占用显卡的程序')


def _step_of(checkpoint):
    return int(re.search(r'global_step_(\d+)', checkpoint).group(1))


def _spawn(job):
    with open(JOBS / job['id'] / 'driver.log', 'ab') as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run', job['id']], cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env={**os.environ, JOB_TAG: job['id']})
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
    if _server(job):
        _remote_kill(job)
    for pid, tag in [(job['pid'], job['id'])] * (job['status'] == 'stopping') + \
            [(test['pid'], f'{job["id"]}/test/{test["step"]}') for test in testing]:
        _kill_group(pid, tag)
    return _settled(_load(job_id))


def _remote_kill(job):
    """End what the job runs on its server: each command there leads its own process group, its id in a pid file."""
    folder = f'outputs/jobs/{job["id"]}'
    # the groups are read once: a command's wrapper removes its pid file as soon as the leader exits, while workers
    # it started (Ray's) may still be there for the second, harder signal
    script = (f'groups=$(cat {folder}/*.pid 2>/dev/null); for g in $groups; do kill -TERM -- -$g 2>/dev/null; done; '
              'for i in $(seq 50); do alive=; for g in $groups; do kill -0 -- -$g 2>/dev/null && alive=1; done; '
              '[ -z "$alive" ] && break; sleep .1; done; '
              'for g in $groups; do kill -KILL -- -$g 2>/dev/null; done; '
              f'rm -f {folder}/*.pid; true')
    try:
        _servers.run(_servers.ssh(_server(job), script), timeout=30)
    except Exception:  # unreachable: the local side still stops; the record says so
        pass


def _group_alive(pgid):
    """Whether any process of the group is left (not only its leader: Ray's workers outlive the run.py that led it)."""
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError, TypeError):
        return False
    return True


# Every process a job starts carries this variable (its value the job, or ``<job>/test/<step>`` for a test): Ray's
# workers leave the process group the job leads (a stopped run left a training actor holding 1 GB of GPU memory,
# reparented to systemd), the environment they inherit does not.
JOB_TAG = 'RLINF_JOB'


def _tagged(tag):
    """The processes whose environment says they belong to ``tag`` (exactly), from /proc; [] where there is none."""
    marker, found = f'{JOB_TAG}={tag}'.encode() + b'\0', []
    for entry in Path('/proc').glob('[0-9]*'):
        try:
            if int(entry.name) != os.getpid() and marker in (entry / 'environ').read_bytes():
                found.append(int(entry.name))
        except (OSError, ValueError):
            continue
    return found


def _kill_group(pid, tag=None):
    """End the whole process group, then whatever still carries the job's tag: SIGTERM, then SIGKILL after 5 s."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError, TypeError):
            os.killpg(pid, sig)
        for straggler in _tagged(tag) if tag else ():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(straggler, sig)
        for _ in range(50):
            if not _group_alive(pid) and not (tag and _tagged(tag)):
                return
            time.sleep(.1)


# --------------------------------------------------------------------------------------------- GPUs and memory
def gpu_status():
    """This machine's GPUs as they are now: ``[{index, name, total_mb, used_mb, free_mb, apps: [{pid, mb, name,
    job}]}]`` -- what takes their memory, named (a run of this workspace by its project). [] without nvidia-smi."""
    def query(what):
        try:
            out = subprocess.run(['nvidia-smi', f'--query-{what}', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        return [[cell.strip() for cell in line.split(',')] for line in out.strip().splitlines() if line.strip()]
    gpus = query('gpu=index,uuid,name,memory.total,memory.used')
    apps = query('compute-apps=pid,gpu_uuid,used_memory')
    running = {}
    for folder in JOBS.iterdir() if JOBS.is_dir() else ():
        try:
            job = _load(folder.name)
        except (KeyError, ValueError, OSError):
            continue
        if job.get('status') in RUNNING and job.get('pid'):
            running[int(job['pid'])] = job['project']
    found = []
    for row in gpus:
        try:
            index, uuid, name, total, used = int(row[0]), row[1], row[2], int(row[3]), int(row[4])
        except (ValueError, IndexError):
            continue
        listed = []
        for pid, owner, memory in (app for app in apps if len(app) == 3):
            if owner != uuid or not pid.isdigit() or not memory.isdigit():
                continue
            project = running.get(_pgrp(int(pid)))
            listed.append({'pid': int(pid), 'mb': int(memory), 'name': _process_name(int(pid)),
                           'job': project})
        found.append({'index': index, 'name': name.replace('NVIDIA ', '').replace('GeForce ', ''), 'total_mb': total,
                      'used_mb': used, 'free_mb': max(0, total - used),
                      'apps': sorted(listed, key=lambda app: -app['mb'])})
    return found


def _pgrp(pid):
    try:
        return int((Path('/proc') / str(pid) / 'stat').read_text().rpartition(')')[2].split()[2])
    except (OSError, IndexError, ValueError):
        return None


def _process_name(pid):
    """A process as a person knows it: its script (with its folder when the name says little), or the program."""
    try:
        words = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    except OSError:
        return str(pid)
    words = [word.decode(errors='replace') for word in words if word]
    if not words:
        return str(pid)
    if words[0].startswith('ray::'):
        return 'Ray ' + words[0][5:].split('.')[0]
    script = next((word for word in words[1:] if word.endswith('.py')), None)
    if script:
        path = Path(script)
        return f'{path.parent.name}/{path.name}' if path.name in ('serve.py', 'server.py', 'main.py', 'app.py') else path.name
    return Path(words[0]).name


def recipe_envs(project):
    """The project's ``env.train.total_num_envs`` (train.yaml), or None."""
    try:
        import yaml
        recipe = yaml.safe_load((ROOT / 'projects' / project / 'train.yaml').read_text()) or {}
        return int(recipe['env']['train']['total_num_envs'])
    except (OSError, KeyError, TypeError, ValueError):
        return None


# How a run's memory splits between what every run takes (CUDA contexts of its workers, the physics model, the
# terrain) and what grows with the environments, when a project has been measured at one count of environments only.
# Measured on my_scene_5 (Go2 + arm, 40 m terrain): 4958 MiB at 64 environments, 5682 at 1024.
FIXED_SHARE = .85


def memory_need(project, envs):
    """The GPU memory a training run of ``project`` at ``envs`` environments takes, from what its earlier runs took
    at most: ``{mb, base_mb, per_env_mb, from: {envs, peak_mb, created}, fitted}`` or None before the first run. Two
    runs at different counts give the line through them (``fitted``); one is split by FIXED_SHARE."""
    measured = {}
    for job in jobs(project):  # newest first: the latest run at each count
        if job.get('gpu_peak_mb') and job.get('envs') and job['envs'] not in measured:
            measured[job['envs']] = job
    if not measured or not envs:
        return None
    latest = max(measured.values(), key=lambda job: job['created'])
    counts = sorted(measured)
    if len(counts) >= 2:
        low, high = measured[counts[0]], measured[counts[-1]]
        per = max(0.0, (high['gpu_peak_mb'] - low['gpu_peak_mb']) / (high['envs'] - low['envs']))
        base = max(0.0, low['gpu_peak_mb'] - per * low['envs'])
    else:
        base = FIXED_SHARE * latest['gpu_peak_mb']
        per = (latest['gpu_peak_mb'] - base) / latest['envs']
    return {'mb': round(base + per * envs), 'base_mb': round(base), 'per_env_mb': round(per, 3),
            'from': {'envs': latest['envs'], 'peak_mb': latest['gpu_peak_mb'], 'created': latest['created']},
            'fitted': len(counts) >= 2}


def fitting_envs(need, free_mb, multiple=1, margin=.92):
    """The most environments (a multiple of ``multiple``) whose run fits ``free_mb`` (with some room), or None when
    even ``multiple`` do not: then the fixed part alone is too much."""
    if not need or not need['per_env_mb']:
        return None
    count = int((free_mb * margin - need['base_mb']) / need['per_env_mb']) // multiple * multiple
    return count if count >= multiple else None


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


def _here(job, path):
    """A path a command printed, as the path here (on a server it is the copy in this workspace)."""
    entry = _server(job) if job else None
    return _servers.local_path(entry, path) if entry else path


def _trained(job):
    """``(snapshot, checkpoint)`` the training left, also for a run stopped part way (its train log names the run;
    the last checkpoint saved before the stop is tested)."""
    snapshot = job.get('snapshot')
    if not snapshot:
        log = _phase_log(job['id'], 'train')
        frozen = re.search(r'Frozen project: (\S+)', _ANSI.sub('', log.read_text(errors='replace'))) \
            if log.is_file() else None
        snapshot = _here(job, frozen.group(1)) if frozen else None
    return snapshot, (_latest_checkpoint(Path(snapshot).parent) if snapshot else None)


EVAL_LINE = re.compile(r"'eval/([\w/]+)': (?:array\()?(-?[\d.]+(?:e-?\d+)?)")


def _evaluation(text):
    """``{name: value}`` of the evaluation the log printed last (``eval/success_once``, ``eval/task/...``)."""
    found = {}
    for line in text.splitlines():
        if "'eval/" in line:
            found = {name: float(value) for name, value in EVAL_LINE.findall(line)}
    return found or None


def _server(job):
    return _servers.server(job['server']) if job.get('server') else None


def _remote(job, arguments, key):
    """``arguments`` as run on the job's server: in its workspace, leading its own process group (pid file
    ``outputs/jobs/<id>/<key>.pid`` there, for ``stop``), without a display or run.py's re-exec marker."""
    folder = f'outputs/jobs/{job["id"]}'
    inner = f'echo $$ > {folder}/{key}.pid; exec env -u DISPLAY -u {_REEXEC_MARKER} {shlex.join(arguments)}'
    return _servers.ssh(_server(job), f'mkdir -p {folder} && setsid --wait bash -c {shlex.quote(inner)}; '
                                      f'code=$?; rm -f {folder}/{key}.pid; exit $code')


def push(job, log):
    """Copy the project folder to the server (what is saved here is what trains there)."""
    entry, project = _server(job), job['project']
    arguments = _servers.rsync(entry, f'{ROOT / "projects" / project}/', f':projects/{project}/', '--delete',
                               '--exclude=__pycache__/', '--exclude=.*.editing', '--exclude=.*.save')
    log.write(('$ ' + shlex.join(arguments) + '\n').encode())
    log.flush()
    made = subprocess.call(_servers.ssh(entry, f'mkdir -p projects/{shlex.quote(project)}'), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
    return made or subprocess.call(arguments, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def pull(job):
    """Copy the run's records from the server (curves, snapshot, results, videos and every checkpoint's policy
    weights; not the optimizer state, which only resuming there needs)."""
    entry, run = _server(job), job.get('run')
    if not entry or not run:
        return
    relative = Path(run).relative_to(ROOT).as_posix()
    Path(run).mkdir(parents=True, exist_ok=True)
    subprocess.call(_servers.rsync(entry, f':{relative}/', f'{run}/', '--exclude=dcp_checkpoint/'),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _execute(arguments, log_path, job=None, key=None):
    """Run one command into its log (on the job's server if it has one); ``(exit code, the log's text, reason)``:
    ``reason`` says why it was ended early (a FATAL error in its log), else None."""
    if job is not None and _server(job):
        arguments = _remote(job, arguments, key)
    with open(log_path, 'ab') as log:
        log.write(('$ ' + ' '.join(arguments) + '\n').encode())
        log.flush()
        # Nothing here opens a window. With DISPLAY set, record draws through a desktop GL window, which gives blank
        # frames when nobody is looking at it; without it the visualizer renders offscreen (EGL).
        # Nor does it inherit run.py's re-exec marker (an editor started by run.py has it): the command picks its
        # interpreter afresh, as typed by hand.
        environment = {key: value for key, value in os.environ.items() if key not in ('DISPLAY', _REEXEC_MARKER)}
        process = subprocess.Popen(arguments, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment)
        # a training run here: how much GPU memory it takes at most (gpu_status per sample), for memory_need
        usage = {'peak': 0} if key == 'train' and not (job is not None and _server(job)) else None
        code, reason = _watch(process, log_path, job, usage=usage)
    if usage is not None and job is not None and usage['peak']:
        job['gpu_peak_mb'] = usage['peak']
    return code, _ANSI.sub('', log_path.read_text(errors='replace')), reason


# Errors after which a run never goes on: a Ray worker that hits one dies in a thread and the rest wait for it
# forever. Seen in the log, the run is ended at once and the job says why.
FATAL = ((re.compile(r'CUDA error: out of memory|CUDA out of memory|OutOfMemoryError|cudaErrorMemoryAllocation'),
          '显存不足（CUDA out of memory）：减少并行环境数（训练设置），或先关掉占用显卡的其他程序'),)


def _watch(process, log_path, job=None, every=3.0, usage=None):
    """Wait for ``process``: ``(exit code, None)``, or if its log shows a FATAL error, end it (and what it started)
    and return ``(-1, reason)``."""
    offset = log_path.stat().st_size if log_path.is_file() else 0
    while True:
        try:
            return process.wait(timeout=every), None
        except subprocess.TimeoutExpired:
            pass
        if usage is not None:
            mine = set(_group_members(os.getpgrp()))
            usage['peak'] = max(usage['peak'], sum(app['mb'] for gpu in gpu_status() for app in gpu['apps']
                                                   if app['pid'] in mine))
        with open(log_path, 'rb') as handle:
            handle.seek(max(0, offset - 200))  # a little overlap: a message split across two reads
            text = handle.read().decode(errors='replace')
            offset = handle.tell()
        reason = next((said for pattern, said in FATAL if pattern.search(text)), None)
        if reason is None:
            continue
        if job is not None and _server(job):
            _remote_kill(job)
        _end_others()
        process.wait()
        return -1, reason


def _group_members(group):
    """Processes of a process group still running (an ended child not reaped yet is gone)."""
    found = []
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / 'stat').read_text().rpartition(')')[2].split()
            except OSError:
                continue
            if int(fields[2]) == group and fields[0] != 'Z':
                found.append(int(entry.name))
    return found


def _end_others():
    """End every other process of this driver's group (the phase's run.py, Ray's workers), not the driver itself."""
    group, me, tag = os.getpgrp(), os.getpid(), os.environ.get(JOB_TAG)

    def members():  # and the job's workers that left the group (Ray's), by the tag they inherited
        return [pid for pid in {*_group_members(group), *(_tagged(tag) if tag else ())} if pid != me]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in members():
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        for _ in range(50):
            if not members():
                return
            time.sleep(.1)


def _video(text, job=None):
    ready = re.findall(r'Preview ready: .*output=(\S+)', text)
    folder = _here(job, ready[-1]) if ready else None
    video = Path(folder) / 'preview.mp4' if folder else None
    return str(video) if video and video.is_file() else None


def _run_phase(job, phase):
    log_path = _phase_log(job['id'], phase)
    entry = job['phases'][phase]
    entry.update(status='running', started=time.time())
    job['phase'] = job['last_phase'] = phase
    _save(job)
    if phase == 'check' and _server(job):
        with open(log_path, 'ab') as log:
            pushed = push(job, log)
        if pushed:
            entry.update(exit_code=pushed, ended=time.time(), status='failed')
            job['error'] = f'没能把项目复制到服务器 {job["server"]}（rsync 退出码 {pushed}）'
            _save(job)
            return job, False
    syncing = _keep_pulling(job) if phase == 'train' and _server(job) else None
    measured = dict(job)
    code, text, reason = _execute(command(job, phase), log_path, measured, phase)
    if syncing:
        syncing.set()
    job = _load(job['id'])
    if reason:
        job['error'] = reason
    if measured.get('gpu_peak_mb'):
        job['gpu_peak_mb'] = measured['gpu_peak_mb']
    if _server(job) and phase != 'check':
        if not job.get('run') and _trained(job)[0]:
            job['run'] = str(Path(_trained(job)[0]).parent)
        pull(job)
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
        job['video'] = _video(text, job)
    if phase in ('evaluate', 'record') and job.get('checkpoint'):  # the last checkpoint's test is this one
        step = _step_of(job['checkpoint'])
        test = job.setdefault('tests', {}).setdefault(str(step), {
            'step': step, 'status': 'done', 'phase': None, 'pid': None, 'started': entry['started'], 'ended': None,
            'error': None, 'evaluation': None, 'video': None})
        test.update(evaluation=job['evaluation'], video=job['video'], ended=entry['ended'])
    _save(job)
    return job, entry['status'] == 'done'


def _keep_pulling(job, every=20):
    """While a server trains: copy its records here every ``every`` seconds, so curves and checkpoints show live."""
    done = threading.Event()

    def loop():
        while not done.wait(every):
            current = _load(job['id'])
            if not current.get('run') and _trained(current)[0]:
                current['run'] = str(Path(_trained(current)[0]).parent)
            pull(current)

    threading.Thread(target=loop, daemon=True).start()
    return done


def drive_test(job_id, step):
    """The process of ``test``: a quick look at the run's checkpoint of ``step`` -- one simulation, one environment,
    recorded until one episode (two when they are short) has ended, its outcome read from the record. The full
    evaluation (many environments) is the run's own evaluate phase."""
    job = _load(job_id)
    key = str(int(step))
    checkpoint = _checkpoint_of(job, step)
    for _ in range(60):  # a checkpoint the training is still writing: wait until it is left alone
        if time.time() - Path(checkpoint).stat().st_mtime > 5:
            break
        time.sleep(1)
    for phase in ('record',):
        job = _load(job_id)
        job['tests'][key].update(phase=phase, pid=os.getpid(), quick=True)
        _save(job)
        run_job = {**job, 'snapshot': job.get('snapshot') or _trained(job)[0]}
        episodes = 2 if (_episode_steps(run_job) or QUICK_STEPS) <= QUICK_STEPS else 1
        code, text, reason = _execute(command(run_job, phase, checkpoint, episodes=episodes),
                                      _test_log(job_id, key, phase), job, f'test_{key}_{phase}')
        job = _load(job_id)
        pull(job)
        test = job['tests'][key]
        if reason:
            test['error'] = reason
        if test['status'] == 'stopping':
            test.update(status='stopped', phase=None, ended=time.time())
            _save(job)
            return 1
        if phase == 'evaluate':
            test['evaluation'] = _evaluation(text)
            if code or not test['evaluation']:
                test['error'] = reason or f'评估失败（退出码 {code}）'
        else:
            test['video'] = _video(text, job)
            quick = _quick_result(text, job)
            # a checkpoint the run evaluated in full keeps that result; the quick look is kept beside it
            full = test.get('evaluation') if not (test.get('evaluation') or {}).get('quick') else None
            if full is None and checkpoint == job.get('checkpoint') and job.get('evaluation'):
                full = job['evaluation']
            test['evaluation'], test['quick'] = (full, quick) if full else (quick, None)
            if code or not test['video']:
                test['error'] = test['error'] or reason or _failure(text) or f'录像失败（退出码 {code}）'
        _save(job)
    test.update(status='failed' if test['error'] and not test['evaluation'] else 'done', phase=None, ended=time.time())
    if checkpoint == job.get('checkpoint'):  # the run's own result stays its full evaluation; the video is the newest
        job['video'] = test['video'] or job.get('video')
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
        if job['status'] == 'stopping':  # stop() ended the command (on a server it ends first, before this process)
            job['phases'][phase]['status'] = 'stopped'
            job.update(status='stopped', ended=time.time(), error=job.get('error') or '已停止')
            _save(job)
            return 1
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
CURVE_GROUPS = (('overview', '概览'), ('reward', '奖励'), ('task', '任务'), ('train', '训练'), ('rollout', '采样'), ('time', '耗时'))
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
    if tag.startswith('env/task/reward/'):
        return 'reward'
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


def _reward_label(tag):
    """``env/task/reward/distance_h0.25`` -> ``距离 · 0.25 m 减半``: one term's points per episode (shared/tasks.py
    ``_reward_name``; ``_2`` numbers a name that comes twice)."""
    if not tag.startswith('env/task/reward/'):
        return None
    from shared.presets.rewards import KINDS
    name = tag[len('env/task/reward/'):]
    own = {'alive': '存活', 'success': '成功', 'failure': '失败'}
    if name in own:
        return own[name]
    kind = next((key for key in sorted(KINDS, key=len, reverse=True) if name == key or name.startswith(key + '_')), None)
    if kind is None:
        return name
    half = re.search(r'_h([\d.e-]+)', name[len(kind):])
    count = re.search(r'_(\d+)$', name[len(kind):])
    unit = {'m': ' m', 'rad': ' rad'}.get(KINDS[kind]['unit'], '')
    return KINDS[kind]['label'] + (f' · {half.group(1)}{unit} 减半' if half else '') + (f' ({count.group(1)})' if count else '')


# The training log's per-epoch metric table (RLinf prints it as each epoch ends): its sections are the TensorBoard
# prefixes. TensorBoard's writer flushes its file only every two minutes, so until it does the log is what is known.
_SECTIONS = {'Time': 'time/', 'Environment': 'env/', 'Rollout': 'rollout/', 'Training/Actor': 'train/',
             'Training/Critic': 'train/'}
_ANSI_LOG = re.compile(r'\x1b\[[0-9;]*m')
_CELL = re.compile(r'([\w./-]+)=(-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)(?=\s*│|\s*$)')
_LOGGED = {}  # train log path -> {'offset', 'step', 'section', 'points': {tag: [(step, value)]}}


def _log_scalars(job):
    """``{tag: [(step, value)]}`` from the train log's metric tables, read on from where the last call stopped.
    A table of ``Global Step: n/N`` is step n - 1 in TensorBoard; a value the table cut short (``…``) is left out."""
    log = _phase_log(job['id'], 'train')
    if not log.is_file():
        return {}
    state = _LOGGED.setdefault(str(log), {'offset': 0, 'step': None, 'section': None, 'points': {}})
    size = log.stat().st_size
    if size < state['offset']:  # rewritten: start over
        state.update(offset=0, step=None, section=None, points={})
    with open(log, 'rb') as handle:
        handle.seek(state['offset'])
        data = handle.read()
    end = data.rfind(b'\n') + 1  # whole lines only; the rest waits for the next call
    state['offset'] += end
    for line in _ANSI_LOG.sub('', data[:end].decode(errors='replace')).splitlines():
        found = TRAIN_STEP.search(line)
        if found:
            state['step'], state['section'] = int(found.group(1)) - 1, None
            continue
        heading = re.match(r'[├╭]─+\s*([\w/]+)\s*─+[┤╮]', line)
        if heading:
            state['section'] = heading.group(1)
            continue
        if line.startswith('╰'):
            state['section'] = None
            continue
        prefix = _SECTIONS.get(state['section'])
        if prefix is None or state['step'] is None or not line.startswith('│'):
            continue
        for name, value in _CELL.findall(line):
            state['points'].setdefault(prefix + name, []).append((state['step'], float(value)))
    return state['points']


# A task that can succeed says so: Task = compose(...), or ``success`` in what evaluate returns. A tracking task (follow
# commands, only fail by falling) has no success: its success rate is 0 by design and its overview is the task's own
# metrics instead.
_SUCCEEDS = re.compile(r"""['"]success['"]\s*[:\]]|\bcompose\(|\bsuccess\s*=""")
_SUCCEEDS_SEEN = {}


def task_has_success(job):
    """Whether the task a job trains on can succeed (read from its snapshot's task.py, else the project's); True when
    there is no task.py to read."""
    files = []
    snapshot = job.get('snapshot') or (_trained(job)[0] if job.get('phases', {}).get('train') else None)
    if snapshot:
        try:
            package = json.loads((Path(snapshot) / 'manifest.json').read_text())['package']
            files.append(Path(snapshot) / 'source' / package / 'task.py')
        except (OSError, ValueError, KeyError):
            pass
    if job.get('project'):
        files.append(ROOT / 'projects' / job['project'] / 'task.py')
    for path in files:
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        if _SUCCEEDS_SEEN.get(str(path), (None,))[0] != stamp:
            _SUCCEEDS_SEEN[str(path)] = (stamp, bool(_SUCCEEDS.search(path.read_text(errors='replace'))))
        return _SUCCEEDS_SEEN[str(path)][1]
    return True


# A task metric's name in words: its last part is the unit (``_m``, ``_rad``, ``_m_s``, ``_rad_s``, ``_s``).
_METRIC_WORDS = (('ee_position_error', '末端位置误差'), ('ee_orientation_error', '末端朝向误差'),
                 ('lin_vel_xy_error', '线速度误差'), ('ang_vel_z_error', '转向角速度误差'), ('base_height', '机身高度'),
                 ('distance', '距离'), ('heading', '朝向差'), ('held', '保持时长'), ('angle_error', '角度误差'),
                 ('outside', '离区域'), ('angle', '夹角'))
_METRIC_UNITS = (('_rad_s', 'rad/s'), ('_m_s', 'm/s'), ('_rad', 'rad'), ('_m', 'm'), ('_s', 's'))


def _metric_label(tag):
    """``env/task/ee_position_error_m`` -> ``末端位置误差 (m)``; None for a name it does not know."""
    if not tag.startswith('env/task/') or tag.startswith('env/task/reward'):
        return None
    name = tag[len('env/task/'):]
    word = next((said for key, said in _METRIC_WORDS if name.startswith(key)), None)
    if word is None:
        return None
    rest = name[len(next(key for key, said in _METRIC_WORDS if name.startswith(key))):]
    unit = next((said for key, said in _METRIC_UNITS if rest.startswith(key)), None)
    count = re.search(r'_(\d+)$', rest)
    return word + (f' ({unit})' if unit else '') + (f' {count.group(1)}' if count else '')


def curves(job, group='overview', limit=300):
    """``{groups: [[key, label, count]], group, items: [{tag, label, points: [[step, value]]}]}`` of the run's
    scalars in one group: TensorBoard's (read in place), continued by the epochs the train log already shows and
    TensorBoard has not written yet (``limit`` points per curve, the last one always kept)."""
    run = job.get('run')
    events = _scalars(run) if run and (Path(run) / 'tensorboard').is_dir() else None
    written = {tag: [(event.step, event.value) for event in events.Scalars(tag)]
               for tag in (events.Tags().get('scalars', []) if events else [])}
    series = dict(written)
    if job.get('phases', {}).get('train'):
        for tag, points in _log_scalars(job).items():
            last = written[tag][-1][0] if written.get(tag) else -1
            newer = [point for point in points if point[0] > last]
            if newer:
                series[tag] = written.get(tag, []) + newer
    tags = list(series)
    grouped = {key: [] for key, _ in CURVE_GROUPS}
    for tag in tags:
        if _group_of(tag):
            grouped[_group_of(tag)].append(tag)
    grouped['overview'] = [tag for tag, _ in OVERVIEW if tag in grouped['overview']]
    if grouped['overview'] and not task_has_success(job):  # no success rate: how well it tracks, from its metrics
        own = [tag for tag in tags if tag.startswith('env/task/') and not tag.startswith(('env/task/reward', 'env/task/reward_'))]
        rank = lambda tag: (0 if 'position' in tag else 1 if 'lin_vel' in tag else 2, tag)
        errors = sorted((tag for tag in own if 'error' in tag), key=rank)[:2]
        grouped['overview'] = [tag for tag in ('env/return', 'env/fail_once') if tag in tags] + errors + \
            [tag for tag in ('env/episode_len', 'env/reward') if tag in tags]
    if not grouped['overview']:  # no episode has ended yet (short runs): the sampled reward says how it goes
        grouped['overview'] = [tag for tag in ('rollout/rewards', 'rollout/returns_mean') if tag in tags]
    for key in ('reward', 'task', 'train', 'rollout', 'time'):
        grouped[key].sort(key=lambda tag: (tag not in LABELS, tag))
    group = group if grouped.get(group) else next((key for key, _ in CURVE_GROUPS if grouped[key]), 'overview')
    # An episode's numbers (return, success, a task metric) are logged only in epochs where some episode ended, as
    # the mean of those episodes: one episode in one epoch, a thousand in another (environments that started together
    # time out together). Each point says how many episodes it is, so the page sizes and weighs it by that.
    episodes = dict(series.get('env/num_trajectories', ()))
    items = []
    for tag in grouped[group]:
        points = series[tag]
        stride = max(1, -(-len(points) // limit))
        kept = points[::stride]
        if points and kept[-1] != points[-1]:
            kept.append(points[-1])
        label = LABELS.get(tag) or _reward_label(tag) or _metric_label(tag) or tag.split('/', 1)[1].replace('task/', '', 1)
        item = {'tag': tag, 'label': label, 'points': [[step, round(value, 6)] for step, value in kept]}
        if tag.startswith('env/') and tag != 'env/num_trajectories' and episodes:
            item['episodes'] = [int(episodes.get(step) or 0) for step, _ in kept]
        items.append(item)
    return {'groups': [[key, label, len(grouped[key])] for key, label in CURVE_GROUPS if grouped[key]],
            'group': group, 'items': items}


def detail(job_id, log_lines=60, group='overview'):
    """A job with what the page shows: training progress, one group of curves and the current (or last) phase's log
    tail."""
    job = _settled(_load(job_id))
    job['has_success'] = task_has_success(job)
    found = [job.get('evaluation') or {}, *((test.get('evaluation') or {}) for test in job.get('tests', {}).values())]
    job['reward_labels'] = {key: _reward_label('env/' + key) or _metric_label('env/' + key) for result in found
                            for key in result if key.startswith('task/') and (_reward_label('env/' + key)
                                                                              or _metric_label('env/' + key))}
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
    # seconds the running phase's log has been silent: a run that hangs (a worker died) only stops writing
    log = _phase_log(job_id, phase)
    quiet = time.time() - log.stat().st_mtime if job['status'] in RUNNING and log.is_file() else None
    return {**job, 'progress': _progress(job), 'curves': curves(job, group), 'log_phase': phase, 'quiet': quiet,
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
    parser.add_argument('--server', help='start: a registered server (tools/servers.py) instead of this machine')
    args = parser.parse_args(arguments)
    if args.action == 'run':
        return drive(args.target)
    if args.action == 'run-test':
        return drive_test(args.target, args.step)
    if args.action == 'start':
        print(json.dumps(start(args.target, server=args.server), indent=2, ensure_ascii=False))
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
