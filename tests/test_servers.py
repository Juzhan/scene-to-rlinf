"""Runs on a registered server: the same commands over SSH, the project copied there and the records copied back.
SSH and rsync are replaced by local stand-ins (a shell in a folder playing the server's workspace)."""
import shlex
import sys

import pytest

from tools import servers, training_jobs


@pytest.fixture
def lab(tmp_path, monkeypatch):
    here, there = tmp_path / 'here', tmp_path / 'there'
    for root in (here, there):
        (root / 'outputs' / 'jobs').mkdir(parents=True)
    (here / 'projects' / 'demo').mkdir(parents=True)
    (here / 'projects' / 'demo' / 'train.yaml').write_text('runner: {}\n')
    monkeypatch.setattr(servers, 'SERVERS', tmp_path / 'servers.json')
    monkeypatch.setattr(servers, 'CONFIG', tmp_path)
    monkeypatch.setattr(servers, 'ROOT', here)
    monkeypatch.setattr(training_jobs, 'ROOT', here)
    monkeypatch.setattr(training_jobs, 'JOBS', here / 'outputs' / 'jobs')
    monkeypatch.setattr(servers, 'ssh', lambda entry, command: ['bash', '-c', f'cd {shlex.quote(entry["workspace"])} && {command}'])
    side = lambda path: f'{there}/{path[1:]}' if path.startswith(':') else path
    monkeypatch.setattr(servers, 'rsync', lambda entry, source, destination, *filters:
                        ['rsync', '-a', *filters, side(source), side(destination)])
    servers.add('lab', '10.0.0.5', str(there), user='me')
    return here, there


def test_a_server_is_registered_and_paths_map_between_the_workspaces(lab):
    here, there = lab
    entry = servers.server('lab')
    assert servers.target(entry) == 'me@10.0.0.5' and entry['port'] == 22
    assert servers.remote_path(entry, here / 'outputs' / 'x') == f'{there}/outputs/x'
    assert servers.local_path(entry, f'{there}/outputs/x') == str(here / 'outputs' / 'x')
    with pytest.raises(ValueError):
        servers.add('local', 'h', '/w')


def test_check_says_what_is_missing(lab, monkeypatch):
    monkeypatch.setattr(servers, '_local_commit', lambda: 'a' * 40)
    monkeypatch.setattr(servers, 'run', lambda argv, timeout=60: (0, f'commit={"b" * 40}\ndirty=0\nvenv=0\nrsync=1\n', ''))
    found = servers.check('lab')
    assert not found['ok'] and found['gpus'] == []
    assert any('代码版本不同' in problem for problem in found['problems'])
    assert any('.venv-il3' in problem for problem in found['problems'])
    assert any('GPU' in problem for problem in found['problems'])


def test_a_run_on_a_server_copies_the_project_there_and_its_records_back(lab, monkeypatch):
    here, there = lab
    run = there / 'outputs' / 'demo' / 'runs' / 'r1'
    weights = run / 'demo' / 'checkpoints' / 'global_step_3' / 'actor'
    script = {
        'check': 'import pathlib; assert pathlib.Path("projects/demo/train.yaml").is_file(); print("ok")',
        'train': (f'import pathlib; p = pathlib.Path(r"{weights}"); (p / "model_state_dict").mkdir(parents=True); '
                  f'(p / "model_state_dict" / "full_weights.pt").write_bytes(b"w"); (p / "dcp_checkpoint").mkdir(); '
                  f'(p / "dcp_checkpoint" / "optim").write_bytes(b"o"); print("Frozen project: {run / "snapshot"}")'),
        'evaluate': 'import sys; assert sys.argv[-1].startswith("runner.ckpt_path=' + str(there) + '"); '
                    "print(\"{'eval/success_once': 0.5}\")",
        'record': 'print("no video")',
    }

    original = training_jobs.command

    def command(job, phase, checkpoint=None):  # the real command's arguments, run by a stand-in for run.py
        return [sys.executable, '-c', script[phase], *original(job, phase, checkpoint)[3:]]
    monkeypatch.setattr(training_jobs, 'command', command)
    monkeypatch.setattr(training_jobs, '_spawn', lambda job: None)

    job = training_jobs.start('demo', server='lab')
    assert training_jobs.drive(job['id']) == 0, training_jobs.detail(job['id'])['log']
    job = training_jobs.detail(job['id'])
    assert job['status'] == 'done' and job['server'] == 'lab'
    assert (there / 'projects' / 'demo' / 'train.yaml').is_file()
    local_run = here / 'outputs' / 'demo' / 'runs' / 'r1'
    assert job['run'] == str(local_run)
    assert (local_run / 'demo/checkpoints/global_step_3/actor/model_state_dict/full_weights.pt').is_file()
    assert not (local_run / 'demo/checkpoints/global_step_3/actor/dcp_checkpoint').exists()  # stays on the server
    assert job['evaluation'] == {'success_once': 0.5}
    assert [item['step'] for item in job['checkpoints']] == [3]
    assert not list((there / 'outputs' / 'jobs' / job['id']).glob('*.pid'))  # the wrappers clean up after themselves


pytestmark = pytest.mark.group_core
