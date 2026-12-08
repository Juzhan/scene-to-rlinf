"""The editor's training jobs: phases in order, the run, checkpoint, evaluation and video read from what run.py prints."""
import json
import os
import sys

import pytest
from pathlib import Path

from tools import training_jobs


def _script(text):
    return [sys.executable, '-c', text]


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(training_jobs, 'JOBS', tmp_path / 'outputs' / 'jobs')
    run = tmp_path / 'outputs' / 'demo' / 'runs' / 'r1'
    return run


def _job(project='demo'):
    job = {'id': 'j1', 'project': project, 'created': 1.0, 'started': None, 'ended': None, 'status': 'running',
           'phase': None, 'error': None, 'pid': None,
           'phases': {phase: {'status': 'pending', 'started': None, 'ended': None, 'exit_code': None}
                      for phase in training_jobs.PHASES},
           'run': None, 'snapshot': None, 'checkpoint': None, 'evaluation': None, 'video': None, 'progress': None}
    (training_jobs.JOBS / 'j1').mkdir(parents=True)
    training_jobs._save(job)
    return job


def test_a_job_runs_its_phases_and_reads_the_results(jobs, monkeypatch):
    run = jobs
    weights = run / 'demo' / 'checkpoints' / 'global_step_{}' / 'actor' / 'model_state_dict'
    video = run / 'previews' / 'p1'
    scripts = {
        'check': 'print("ok")',
        'train': (f'import pathlib\nfor step in (2, 4):\n    folder = pathlib.Path(r"{weights}".format(step))\n'
                  '    folder.mkdir(parents=True)\n    (folder / "full_weights.pt").write_bytes(b"w")\n'
                  f'print("Frozen project: {run / "snapshot"}")\nprint("Global Step: 4/4")'),
        'evaluate': "print(\"{'eval/success_once': array(0.75, dtype=float32), 'eval/task/reach_m': 0.02}\")",
        'record': (f'import pathlib\npathlib.Path(r"{video}").mkdir(parents=True)\n'
                   f'(pathlib.Path(r"{video}") / "preview.mp4").write_bytes(b"v")\n'
                   f'print("Preview ready: frames=10 output={video}")'),
    }
    monkeypatch.setattr(training_jobs, 'command', lambda job, phase, checkpoint=None: _script(scripts[phase]))
    _job()

    assert training_jobs.drive('j1') == 0
    job = training_jobs.detail('j1')
    assert job['status'] == 'done'
    assert [entry['status'] for entry in job['phases'].values()] == ['done'] * 4
    assert job['run'] == str(run)
    assert job['checkpoint'].endswith('global_step_4/actor/model_state_dict/full_weights.pt')
    assert job['evaluation'] == {'success_once': 0.75, 'task/reach_m': 0.02}
    assert training_jobs.video('j1') == video / 'preview.mp4'
    assert job['progress'] == {'step': 4, 'total': 4}
    assert job['tests']['4']['evaluation'] == job['evaluation'] and job['tests']['4']['video'] == str(video / 'preview.mp4')


def test_a_phase_picks_its_interpreter_afresh(jobs, monkeypatch):
    """An editor started by run.py carries its re-exec marker; a phase must not, or run.py stays on the wrong Python."""
    monkeypatch.setenv('RLINF_GROUP_INTERPRETER', '1')
    training_jobs.JOBS.parent.mkdir(parents=True)
    code, text, _ = training_jobs._execute(_script('import os; print(os.environ.get("RLINF_GROUP_INTERPRETER"))'),
                                        training_jobs.JOBS.parent / 'phase.log')
    assert code == 0 and text.strip().endswith('None')


def test_a_failed_check_skips_the_rest(jobs, monkeypatch):
    monkeypatch.setattr(training_jobs, 'command', lambda job, phase, checkpoint=None: _script('raise SystemExit(3)'))
    _job()

    assert training_jobs.drive('j1') == 1
    job = training_jobs.detail('j1')
    assert job['status'] == 'failed' and '检查失败' in job['error']
    assert [entry['status'] for entry in job['phases'].values()] == ['failed', 'skipped', 'skipped', 'skipped']
    with pytest.raises(KeyError):
        training_jobs.video('j1')



def test_any_checkpoint_a_run_kept_can_be_tested_also_of_a_stopped_run(jobs, monkeypatch):
    run = jobs
    for step, full in ((5, False), (10, True)):
        weights = run / 'demo' / 'checkpoints' / f'global_step_{step}' / 'actor' / 'model_state_dict'
        weights.mkdir(parents=True)
        (weights / 'full_weights.pt').write_bytes(b'w')
        if full:
            (weights.parent / 'dcp_checkpoint').mkdir()
    job = _job()
    job['status'] = 'stopped'
    job['phases']['check']['status'], job['phases']['train']['status'] = 'done', 'stopped'
    training_jobs._save(job)
    training_jobs._phase_log('j1', 'train').write_text(f'Frozen project: {run / "snapshot"}\n')
    used = []
    report = run / 'report.json'  # the record's: how its episodes ended
    report.write_text(json.dumps({'episodes': [{'end': 'success', 'return': 3.0, 'steps': 100},
                                               {'end': 'timeout', 'return': 1.0, 'steps': 300}]}))
    (run / 'snapshot').mkdir(parents=True, exist_ok=True)
    (run / 'snapshot' / 'train.yaml').write_text('env:\n  train:\n    max_episode_steps: 300\n')
    monkeypatch.setattr(training_jobs, 'command', lambda job, phase, checkpoint=None, episodes=None: used.append(
        (phase, checkpoint, episodes)) or _script(f"print('Report: {report}')"))
    with monkeypatch.context() as patched:  # the test's process: this one, so it counts as running
        patched.setattr(training_jobs.subprocess, 'Popen', lambda *args, **kwargs: type('P', (), {'pid': os.getpid()})())
        job = training_jobs.test('j1', 5)
        with pytest.raises(ValueError, match='有训练或测试在进行'):  # one thing at a time on the project
            training_jobs.test('j1', 10)
    assert [(item['step'], item['full']) for item in training_jobs.checkpoints(job)] == [(5, False), (10, True)]
    assert training_jobs.drive_test('j1', 5) == 0
    job = training_jobs.detail('j1')
    # a quick look: one record, one environment, two episodes as they are short
    assert [call for call in used if call[2]] == [  # (the page also lists the commands of the run's phases)
        ('record', str(run / 'demo/checkpoints/global_step_5/actor/model_state_dict/full_weights.pt'), 2)]
    result = job['tests']['5']['evaluation']
    assert (result['num_trajectories'], result['success_once'], result['fail_once'], result['return'], result['quick']) == \
        (2, .5, 0, 2.0, True) and job['tests']['5']['status'] == 'done'
    assert job['evaluation'] is None  # the last checkpoint's result is the run's own
    # a checkpoint evaluated in full keeps that result when tested again; the quick look goes beside it
    full = {'success_once': .9, 'num_trajectories': 65}
    stored = training_jobs._load('j1')
    stored['tests']['5'] = {**stored['tests']['5'], 'evaluation': full}
    training_jobs._save(stored)
    with monkeypatch.context() as patched:
        patched.setattr(training_jobs.subprocess, 'Popen', lambda *args, **kwargs: type('P', (), {'pid': os.getpid()})())
        training_jobs.test('j1', 5)
    assert training_jobs.drive_test('j1', 5) == 0
    again = training_jobs._load('j1')['tests']['5']
    assert again['evaluation'] == full and again['quick']['num_trajectories'] == 2
    with pytest.raises(ValueError, match='第 7 轮没有存下的权重'):
        training_jobs.test('j1', 7)


def test_the_curves_come_in_groups_of_what_the_run_logged(jobs):
    writer = pytest.importorskip('torch.utils.tensorboard').SummaryWriter(str(jobs / 'tensorboard'))
    for step in range(5):
        for tag in ('env/success_once', 'env/task/reach_m', 'train/actor/entropy', 'time/step'):
            writer.add_scalar(tag, step / 4, step)
    writer.close()
    job = {'run': str(jobs)}

    overview = training_jobs.curves(job)
    assert [group[0] for group in overview['groups']] == ['overview', 'task', 'train', 'time']
    assert [(item['label'], item['points'][-1]) for item in overview['items']] == [('成功率', [4, 1.0])]
    assert [item['label'] for item in training_jobs.curves(job, 'train')['items']] == ['熵']
    assert training_jobs.curves(job, 'nothing')['group'] == 'overview'


def test_before_an_episode_ends_the_overview_shows_the_sampled_reward(jobs):
    """A short run whose episodes have not ended has no return or success yet: 概览 shows the sampled reward."""
    writer = pytest.importorskip('torch.utils.tensorboard').SummaryWriter(str(jobs / 'tensorboard'))
    for step in range(3):
        writer.add_scalar('rollout/rewards', step, step)
        writer.add_scalar('time/step', 1, step)
    writer.close()
    overview = training_jobs.curves({'run': str(jobs)})
    assert overview['group'] == 'overview' and [item['label'] for item in overview['items']] == ['采样奖励']


def test_videos_are_recorded_from_the_view_the_training_was_started_with():
    job = {'project': 'demo', 'snapshot': 's', 'checkpoint': 'c', 'camera': {'eye': [1, 2, 3], 'target': [0, 0, .5]}}
    command = training_jobs.command(job, 'record')
    assert command[command.index('--camera-eye'):] == ['--camera-eye', '1.000', '2.000', '3.000',
                                                       '--camera-target', '0.000', '0.000', '0.500']
    assert '--camera-eye' not in training_jobs.command({**job, 'camera': None}, 'record')


def _terminal_run(root, epochs=4, step=4):
    run = root / 'outputs' / 'demo' / 'runs' / 'r1'
    source = run / 'snapshot' / 'source' / '_experiment_r1'
    (source / '.cache').mkdir(parents=True)
    (run / 'snapshot' / 'manifest.json').write_text('{"project": "demo", "package": "_experiment_r1"}')
    (run / 'snapshot' / 'train.yaml').write_text(f'runner:\n  max_epochs: {epochs}\n')
    weights = run / 'demo' / 'checkpoints' / f'global_step_{step}' / 'actor' / 'model_state_dict'
    weights.mkdir(parents=True)
    return run, source, weights / 'full_weights.pt'


def test_a_run_trained_from_the_terminal_is_listed_with_the_jobs(jobs, tmp_path, monkeypatch):
    monkeypatch.setattr(training_jobs, 'ROOT', tmp_path)
    run, _, weights = _terminal_run(tmp_path)
    weights.write_bytes(b'w')
    training_jobs.adopt('demo')
    assert training_jobs.jobs('demo') == []  # its files just changed: it may still be training
    training_jobs.adopt('demo', settle=0)
    training_jobs.adopt('demo', settle=0)  # once
    [job] = [training_jobs._load(path.name) for path in training_jobs.JOBS.iterdir()]
    assert (job['status'], job['origin'], job['run']) == ('done', 'terminal', str(run))
    assert [item['step'] for item in training_jobs.checkpoints(job)] == [4]


def test_a_checkpoint_downloads_as_weights_and_code_that_runs_alone(jobs, tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import io
    import subprocess
    import zipfile
    from tools import policy_export
    monkeypatch.setattr(training_jobs, 'ROOT', tmp_path)
    run, source, weights = _terminal_run(tmp_path)
    (source / 'policy.py').write_text(
        'from torch import nn\nfrom .observation import PolicyObs\n\n'
        'class Policy(nn.Module):\n    def __init__(self, config, actions):\n        super().__init__()\n'
        '        self.head = nn.LazyLinear(actions)\n        self.scale = config.scale\n\n'
        '    def forward(self, obs):\n        return self.head(obs.dog.joint_position) * self.scale\n\n'
        'def decode_action(action, obs):\n    return {"dog": action + 1}\n')
    (source / 'observation.py').write_text(
        'from torch import Tensor\nfrom shared.assembly.objects import ObjectView\n'
        'class PolicyObs_dog(ObjectView):\n    joint_position: Tensor\n'
        'class PolicyObs(ObjectView):\n    dog: PolicyObs_dog\n')
    (source / 'task.py').write_text('raise RuntimeError("not bundled")\n')
    (source / 'scene.yaml').write_text('policy:\n  layers:\n    policy:\n      model: .policy:Policy\n')
    (source / 'train.yaml').write_text('actor:\n  model:\n    scale: 2.0\n')
    (source / '.cache' / 'scene_interface.json').write_text(json.dumps({'interface': {
        'observations': {'dog.joint_position': {'shape': [3]}}, 'step_dt': 0.02,
        'control': {'train': 'policy', 'components': [{'name': 'policy', 'dimension': 2}],
                    'output': {'dog': {'resolved_joint_names': ['a', 'b']}}}}}))
    head = torch.nn.Linear(3, 2)
    torch.save({'model.head.weight': head.weight.data, 'model.head.bias': head.bias.data, 'log_std': torch.zeros(2)},
               weights)
    training_jobs.adopt('demo', settle=0)
    [job_id] = [path.name for path in training_jobs.JOBS.iterdir()]
    name, body = policy_export.bundle(job_id, 4)
    assert name == 'demo_step4.zip'
    zipfile.ZipFile(io.BytesIO(body)).extractall(tmp_path / 'out')
    folder = tmp_path / 'out' / 'demo_step4'
    assert not (folder / 'demo' / 'task.py').exists()
    script = ('import torch, run_policy as r\nm = r.load()\nv = {"dog.joint_position": torch.ones(1, 3)}\n'
              'a, t = r.act(m, v)\nimport json; print(json.dumps([a.tolist(), t["dog"].tolist()]))')
    out = subprocess.run([sys.executable, '-I', '-c', f'import sys; sys.path.insert(0, {str(folder)!r}); ' + script],
                         capture_output=True, text=True, cwd=folder, check=True).stdout
    action, target = json.loads(out)
    expected = head(torch.ones(1, 3)).detach() * 2  # the trained layer's weights, the recipe's config, then decode
    assert torch.allclose(torch.tensor(action), expected, atol=1e-5)
    assert torch.allclose(torch.tensor(target), expected + 1, atol=1e-5)


def test_a_run_can_start_from_the_weights_another_saved(jobs, tmp_path, monkeypatch):
    """接着训练: the project as it is now, its trained layer initialized from that epoch; scene and task may differ."""
    monkeypatch.setattr(training_jobs, 'ROOT', tmp_path)
    (tmp_path / 'projects' / 'demo').mkdir(parents=True)
    (tmp_path / 'projects' / 'demo' / 'train.yaml').write_text('runner: {}\n')
    run, _, weights = _terminal_run(tmp_path)
    weights.write_bytes(b'w')
    training_jobs.adopt('demo', settle=0)
    [source] = [path.name for path in training_jobs.JOBS.iterdir()]
    monkeypatch.setattr(training_jobs, '_spawn', lambda job: None)
    with pytest.raises(ValueError, match='第 3 轮没有存下的权重'):
        training_jobs.start('demo', init={'job': source, 'step': 3})
    job = training_jobs.start('demo', init={'job': source, 'step': 4})
    assert job['init'] == {'job': source, 'step': 4, 'checkpoint': str(weights)}
    assert training_jobs.command(job, 'train') == ['bash', 'run.sh', 'train', 'demo', '--source', job['source'], '--allow-scene-change',
                                                   f'++actor.model.initial_checkpoint={weights}']
    monkeypatch.setattr(training_jobs._servers, 'server', lambda name: {'name': name})
    with pytest.raises(ValueError, match='同一台机器'):
        training_jobs.start('demo', server='far', init={'job': source, 'step': 4})


_TABLE = """╭──────╮
├──── Metric Table ────┤
│ Global Step:    {n}/9 │ Progress: ░░ │   0.1%                                 │
├──── Time ────┤
│step=3.166                             │sync_weights=0.0…                      │
├──── Environment ────┤
│return=-7.5                            │success_once={s}                      │
│num_trajectories={n}                    │                                       │
│task/reward/air_time=-0.03             │                                       │
├──── Training/Actor ────┤
│actor/approx_kl=0.040                  │                                       │
╰──────╯
"""


def test_curves_show_the_epochs_the_log_has_before_tensorboard_writes_them(jobs, monkeypatch):
    """TensorBoard's file is flushed only every two minutes; the train log's metric table has each epoch at once."""
    job = _job()
    log = training_jobs._phase_log('j1', 'train')
    log.write_text(_TABLE.format(n=1, s=0.0) + 'noise\n' + _TABLE.format(n=2, s=0.5))
    found = training_jobs.curves(job, 'overview')
    assert {item['tag']: item['points'] for item in found['items']}['env/success_once'] == [[0, 0.0], [1, 0.5]]
    # an episode metric's points say how many episodes each is (sized and weighed by it on the page)
    assert {item['tag']: item.get('episodes') for item in found['items']}['env/success_once'] == [1, 2]
    assert ['reward', '奖励', 1] in found['groups'] and ['time', '耗时', 1] in found['groups']  # a cut value is left out
    assert training_jobs.curves(job, 'train')['items'][0]['tag'] == 'train/actor/approx_kl'
    with open(log, 'a') as handle:  # read on from where it stopped
        handle.write(_TABLE.format(n=3, s=1.0))
    points = {item['tag']: item['points'] for item in training_jobs.curves(job, 'overview')['items']}
    assert points['env/success_once'][-1] == [2, 1.0]
    # what TensorBoard has written comes from it; the log only adds the later epochs
    events = type('E', (), {'Tags': lambda self: {'scalars': ['env/success_once']},
                            'Scalars': lambda self, tag: [type('P', (), {'step': 0, 'value': .25})()]})()
    monkeypatch.setattr(training_jobs, '_scalars', lambda run: events)
    run = jobs / 'tensorboard'
    run.mkdir(parents=True)
    points = {item['tag']: item['points'] for item in training_jobs.curves({**job, 'run': str(jobs)}, 'overview')['items']}
    assert points['env/success_once'] == [[0, .25], [1, .5], [2, 1.0]]


def test_a_run_that_runs_out_of_gpu_memory_is_ended_with_the_reason(tmp_path):
    """A Ray worker that hits CUDA out of memory dies in a thread and the run waits forever: seen in the log, the
    command and what it started are ended at once."""
    import subprocess
    import time
    hung = ('import subprocess, sys, time; subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"]); '
            'print("torch.AcceleratorError: CUDA error: out of memory", flush=True); time.sleep(600)')
    script = f"""
import sys, time
sys.path.insert(0, {str(training_jobs.ROOT)!r})
from pathlib import Path
from tools import training_jobs
start = time.time()
code, text, reason = training_jobs._execute([sys.executable, '-c', {hung!r}], Path({str(tmp_path / 'train.log')!r}))
print(code, round(time.time() - start), reason)
"""
    driver = subprocess.Popen([sys.executable, '-c', script], cwd=training_jobs.ROOT, stdout=subprocess.PIPE, text=True,
                              start_new_session=True)
    out, _ = driver.communicate(timeout=60)
    code, seconds, reason = out.split(' ', 2)
    assert code == '-1' and int(seconds) < 20 and '显存不足' in reason, out
    time.sleep(.5)
    left = [entry.name for entry in Path('/proc').iterdir() if entry.name.isdigit() and _pgrp(entry) == driver.pid]
    assert left == [], left  # the sleeping child too


def _pgrp(entry):
    try:
        return int((entry / 'stat').read_text().rpartition(')')[2].split()[2])
    except (OSError, IndexError, ValueError):
        return None


def _measured(job_id, envs, peak, created):
    (training_jobs.JOBS / job_id).mkdir(parents=True)
    training_jobs._save({'id': job_id, 'project': 'demo', 'created': created, 'status': 'done', 'phases': {},
                         'envs': envs, 'gpu_peak_mb': peak})


def test_the_memory_a_run_takes_comes_from_what_the_projects_runs_took(jobs, monkeypatch):
    monkeypatch.setattr(training_jobs, 'adopt', lambda project, settle=120.0: None)
    assert training_jobs.memory_need('demo', 1024) is None  # never measured
    _measured('a', 1024, 6000, 1.0)
    one = training_jobs.memory_need('demo', 2048)
    assert one['base_mb'] == 5100 and one['mb'] == round(5100 + 900 / 1024 * 2048) and not one['fitted']
    _measured('b', 64, 4958, 2.0)  # a second count: the line through both
    two = training_jobs.memory_need('demo', 1024)
    assert two['fitted'] and two['mb'] == 6000 and abs(two['per_env_mb'] - (6000 - 4958) / 960) < 1e-3
    assert two['from']['envs'] == 64  # the latest run
    # what fits 5500 MiB free (with room), in multiples of 512; nothing when the fixed part alone is too much
    assert training_jobs.fitting_envs(two, 5500, 512) is None and training_jobs.fitting_envs(two, 5500, 64) == 128
    assert training_jobs.fitting_envs({'base_mb': 4000, 'per_env_mb': 1.0}, 6000, 512) == 1024
    assert training_jobs.fitting_envs({'base_mb': 7000, 'per_env_mb': 1.0}, 6000, 512) is None


def test_a_training_phase_records_the_most_gpu_memory_its_processes_took(tmp_path, monkeypatch):
    import subprocess
    samples = iter([[{'pid': 11, 'mb': 900}, {'pid': 99, 'mb': 4000}], [{'pid': 11, 'mb': 1500}, {'pid': 12, 'mb': 700}]])
    monkeypatch.setattr(training_jobs, 'gpu_status', lambda: [{'apps': next(samples, [])}])
    monkeypatch.setattr(training_jobs, '_group_members', lambda group: [11, 12])  # 99 is someone else's
    usage = {'peak': 0}
    log = tmp_path / 'train.log'
    log.write_text('')
    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(.7)'])
    assert training_jobs._watch(process, log, usage=usage, every=.2) == (0, None)
    assert usage['peak'] == 2200


def test_a_task_without_success_shows_how_well_it_tracks_instead_of_a_success_rate(jobs, tmp_path, monkeypatch):
    """A tracking task (follow commands, only fail by falling) has no success: its success rate is 0 by design."""
    monkeypatch.setattr(training_jobs, 'ROOT', tmp_path)
    task = tmp_path / 'projects' / 'demo' / 'task.py'
    task.parent.mkdir(parents=True)
    task.write_text("def evaluate(obs):\n    return {'reward': r, 'failure': fallen, 'metrics': {}}  # no success here\n")
    job = _job()
    tags = {'env/success_once': .0, 'env/return': 5., 'env/fail_once': .0, 'env/episode_len': 1000.,
            'env/task/ang_vel_z_error_rad_s': .1, 'env/task/ee_position_error_m': .05, 'env/task/lin_vel_xy_error_m_s': .09,
            'env/task/base_height_m': .3, 'env/task/reward_torques': -1.}
    events = type('E', (), {'Tags': lambda self: {'scalars': list(tags)},
                            'Scalars': lambda self, tag: [type('P', (), {'step': 0, 'value': tags[tag]})()]})()
    monkeypatch.setattr(training_jobs, '_scalars', lambda run: events)
    (jobs / 'tensorboard').mkdir(parents=True)
    job['run'] = str(jobs)
    assert not training_jobs.task_has_success(job)
    shown = [item['label'] for item in training_jobs.curves(job, 'overview')['items']]
    assert shown == ['回报', '失败率', '末端位置误差 (m)', '线速度误差 (m/s)', '回合长度'], shown
    task.write_text('from shared.tasks import Near, compose\nTask = compose(Near("dog", "goal"))\n')
    assert training_jobs.task_has_success(job)
    assert training_jobs.curves(job, 'overview')['items'][0]['label'] == '成功率'


def test_a_checkpoint_can_be_tested_while_its_run_still_trains(jobs, monkeypatch):
    """边训练边测试: one test at a time, beside the training; it does not decide the run's own result."""
    run = jobs
    weights = run / 'demo' / 'checkpoints' / 'global_step_5' / 'actor' / 'model_state_dict'
    weights.mkdir(parents=True)
    (weights / 'full_weights.pt').write_bytes(b'w')
    job = _job()
    job.update(status='running', phase='train', pid=os.getpid(), envs=1024)
    job['phases']['train']['status'] = 'running'
    training_jobs._save(job)
    training_jobs._phase_log('j1', 'train').write_text(f'Frozen project: {run / "snapshot"}\n')
    monkeypatch.setattr(training_jobs, 'adopt', lambda project, settle=120.0: None)
    monkeypatch.setattr(training_jobs, 'gpu_status', lambda: [{'free_mb': 1000, 'apps': []}])  # < the ~1.5 GB it needs
    with pytest.raises(ValueError, match='显存不够边训练边测试'):
        training_jobs.test('j1', 5)
    monkeypatch.setattr(training_jobs, 'gpu_status', lambda: [{'free_mb': 9000, 'apps': []}])
    with monkeypatch.context() as patched:  # the test's process: this one, so it counts as running
        patched.setattr(training_jobs.subprocess, 'Popen', lambda *args, **kwargs: type('P', (), {'pid': os.getpid()})())
        tested = training_jobs.test('j1', 5)
        with pytest.raises(ValueError, match='有训练或测试在进行'):  # still one test at a time
            training_jobs.test('j1', 5)
    assert tested['tests']['5']['status'] == 'running' and tested['checkpoint'] is None


def test_the_run_and_a_test_saving_their_own_copies_do_not_undo_each_other(jobs):
    job = _job()
    stale = training_jobs._load('j1')  # the driver's copy, from before the test began
    tested = training_jobs._load('j1')
    tested['tests'] = {'5': {'step': 5, 'status': 'running', 'phase': 'record', 'started': 10.0, 'evaluation': {'x': 1}}}
    training_jobs._save(tested)
    stale['phases']['train']['status'] = 'done'
    training_jobs._save(stale)
    saved = training_jobs._load('j1')
    assert saved['phases']['train']['status'] == 'done' and saved['tests']['5']['phase'] == 'record'
    older = {**saved['tests']['5'], 'phase': 'evaluate', 'evaluation': None}  # a copy from before the record began
    training_jobs._save({**saved, 'tests': {'5': older}})
    assert training_jobs._load('j1')['tests']['5']['phase'] == 'record'
    again = {'step': 5, 'status': 'running', 'phase': None, 'started': 20.0}  # 重新测试: a later start wins
    training_jobs._save({**saved, 'tests': {'5': again}})
    assert training_jobs._load('j1')['tests']['5'] == again


def test_a_quick_test_records_whole_episodes_with_its_physics_on_the_cpu(tmp_path):
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    (snapshot / 'train.yaml').write_text('env:\n  train:\n    max_episode_steps: 1000\n    init_params: {backend: isaaclab3}\n')
    job = {'id': 'j1', 'project': 'demo', 'snapshot': str(snapshot), 'checkpoint': 'w.pt'}
    quick = training_jobs.command(job, 'record', episodes=1)
    assert quick[quick.index('--episodes') + 1] == '1' and quick[quick.index('--steps') + 1] == '1001'
    assert quick[-1] == 'env.train.init_params.device=cpu'
    assert '--allow-shared-change' in quick  # an older run is still looked at, its policy interface still checked
    assert training_jobs._failure('Traceback ...\nValueError: Shared framework source changed: a.py\n') == \
        '测试失败：Shared framework source changed: a.py'
    (snapshot / 'train.yaml').write_text('env:\n  train:\n    max_episode_steps: 1000\n    init_params: {backend: mjlab}\n')
    assert 'env.train.init_params.device=cpu' not in training_jobs.command(job, 'record', episodes=1)


def test_stopping_a_job_also_ends_workers_that_left_its_process_group():
    """Ray's workers leave the group the job leads; they still carry the job's tag and are ended with it."""
    import os
    import subprocess
    import sys
    import time
    from tools import training_jobs as T
    leader = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True,
                              env={**os.environ, T.JOB_TAG: 'zz_job'})
    escaped = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True,
                               env={**os.environ, T.JOB_TAG: 'zz_job'})
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True,
                             env={**os.environ, T.JOB_TAG: 'zz_job/test/5'})
    try:
        time.sleep(.3)
        assert {leader.pid, escaped.pid} <= set(T._tagged('zz_job')) and other.pid not in T._tagged('zz_job')
        T._kill_group(leader.pid, 'zz_job')
        assert leader.wait(5) is not None and escaped.wait(5) is not None
        assert other.poll() is None  # a test of the run is its own
    finally:
        for process in (leader, escaped, other):
            process.kill()


pytestmark = pytest.mark.group_core
