"""The editor's training jobs: phases in order, the run, checkpoint, evaluation and video read from what run.py prints."""
import os
import sys

import pytest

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
    code, text = training_jobs._execute(_script('import os; print(os.environ.get("RLINF_GROUP_INTERPRETER"))'),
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
    monkeypatch.setattr(training_jobs, 'command', lambda job, phase, checkpoint=None: used.append(checkpoint) or _script(
        "print(\"{'eval/success_once': 0.5}\")"))
    with monkeypatch.context() as patched:  # the test's process: this one, so it counts as running
        patched.setattr(training_jobs.subprocess, 'Popen', lambda *args, **kwargs: type('P', (), {'pid': os.getpid()})())
        job = training_jobs.test('j1', 5)
        with pytest.raises(ValueError, match='有训练或测试在进行'):  # one thing at a time on the project
            training_jobs.test('j1', 10)
    assert [(item['step'], item['full']) for item in training_jobs.checkpoints(job)] == [(5, False), (10, True)]
    assert training_jobs.drive_test('j1', 5) == 0
    job = training_jobs.detail('j1')
    assert [path for path in used if path] == [str(run / 'demo/checkpoints/global_step_5/actor/model_state_dict/full_weights.pt')] * 2
    assert job['tests']['5']['evaluation'] == {'success_once': 0.5} and job['tests']['5']['status'] == 'done'
    assert job['evaluation'] is None  # the last checkpoint's result is the run's own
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


pytestmark = pytest.mark.group_core
