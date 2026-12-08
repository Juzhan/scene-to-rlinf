"""Browser sources: no imports, bounded paths, recoverable drafts and real Git versions."""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import zipfile

import pytest
from tools.editor_files import ProjectFiles, GitHistory, FileConflict, source_name, digest
from tools.editor_code import completions, post
from tools.editor_checks import freeze_source, traceback_locations


@pytest.fixture
def files(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'policy.py').write_text('value = 1\n')
    (root / 'task.py').write_text('def evaluate(obs):\n    return {}\n')
    (root / 'assets').mkdir()
    (root / 'assets' / 'large.py').write_text('must not be copied')
    draft = ProjectFiles(root, state=tmp_path / 'state')
    yield draft
    draft.close(discard=True)


@pytest.mark.parametrize('name', ['../outside.py', '/etc/passwd', 'assets/x.py', 'a/../../x.py', 'x\\p.py',
                                 '.git/config', 'data/x.json', 'a//x.py', 'a/./x.py', 'x\ty.py', 'weights/x.txt'])
def test_invalid_paths(name):
    with pytest.raises(ValueError):
        source_name(name)


def test_symlink_and_readonly_are_rejected(files, tmp_path):
    (files.root / 'link.py').symlink_to(tmp_path / 'outside.py')
    with pytest.raises(ValueError, match='符号链接'):
        files.get('link.py')
    with pytest.raises(ValueError, match='只读'):
        files.put('observation.py', 'a=1', None)
    with pytest.raises(ValueError, match='只读'):
        files.put('sub/__init__.py', 'a=1', None)


def test_edit_conflict_atomic_save_and_exact_git_contents(files):
    text = '\nvalue = "中文"\n\n'
    revision = files.get('policy.py')['revision']
    files.put('policy.py', text, revision)
    assert (files.root / 'policy.py').read_text() == 'value = 1\n'
    with pytest.raises(FileConflict):
        files.put('policy.py', 'stale', revision)
    result = files.commit()
    history = GitHistory(files.root, files.state)
    assert history.file(result['commit'], 'policy.py') == text
    assert len(history.log()) == 2
    assert files.commit()['commit'] == result['commit']
    assert len(history.log()) == 2
    assert set(history.contents(result['commit'])) == {'policy.py', 'task.py'}
    assert not (files.root / '.git').exists()


def test_external_change_never_overwritten(files):
    """A file edited outside and not in the draft is taken as it is now; one edited on both sides is refused."""
    files.put('policy.py', 'value=2', files.get('policy.py')['revision'])
    (files.root / 'task.py').write_text('external=1')
    result = files.commit()
    assert result['files'] == ['policy.py'] and (files.root / 'policy.py').read_text() == 'value=2'
    assert (files.root / 'task.py').read_text() == 'external=1' and files.get('task.py')['text'] == 'external=1'
    assert GitHistory(files.root, files.state).file(result['commit'], 'task.py') == 'external=1'
    files.put('task.py', 'mine=1', files.get('task.py')['revision'])
    (files.root / 'task.py').write_text('external=2')
    with pytest.raises(FileConflict, match='task.py'):
        files.commit()
    assert (files.root / 'task.py').read_text() == 'external=2'


def test_git_failure_rolls_back_source_writes(files, monkeypatch):
    files.commit()
    files.put('policy.py', 'value=2', files.get('policy.py')['revision'])
    original = GitHistory.record
    def record(self, contents, message):
        if message == 'save':
            raise OSError('disk full')
        return original(self, contents, message)
    monkeypatch.setattr(GitHistory, 'record', record)
    with pytest.raises(OSError):
        files.commit('save')
    assert (files.root / 'policy.py').read_text() == 'value = 1\n'
    assert files.get('policy.py')['text'] == 'value=2'


def test_recovery_only_inactive_drafts_and_checks_conflicts(files):
    files.put('policy.py', 'draft=2', files.get('policy.py')['revision'])
    next_editor = ProjectFiles(files.root, state=files.state)
    assert next_editor.recoveries() == []
    files.close()
    entry = next_editor.recoveries()[0]
    next_editor.recover(entry['id'])
    assert next_editor.get('policy.py')['text'] == 'draft=2'
    (files.root / 'policy.py').write_text('external=1')
    with pytest.raises(FileConflict):
        next_editor.recover(entry['id'])
    next_editor.close(discard=True)


def test_parsing_never_executes_user_code(files, tmp_path):
    sentinel = tmp_path / 'executed'
    text = f'from pathlib import Path\nPath({str(sentinel)!r}).touch()\nwhile True: pass\n'
    files.put('policy.py', text, files.get('policy.py')['revision'])
    assert not files.diagnostics() and not sentinel.exists()
    files.put('task.py', 'def evaluate(obs)\n    return {}', files.get('task.py')['revision'])
    assert files.diagnostics()[0]['path'] == 'task.py'
    assert files.diagnostics()[0]['line'] == 1


def test_zip_rejects_traversal_and_partial_upload(files):
    editor = SimpleNamespace(files=files, checkpoint=lambda *a: None, panel_revision=0)
    def upload(entries):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            for name, text in entries:
                archive.writestr(name, text)
        return post(editor, 'upload', {'workspace': files.directory.name, 'zip': base64.b64encode(buffer.getvalue()).decode(), 'overwrite': True})
    with pytest.raises(ValueError):
        upload([('helper.py', 'a=1'), ('../outside.py', 'a=2')])
    assert not files.path('helper.py').exists()
    with pytest.raises(ValueError):
        upload([('helper.py', 'a=1'), ('observation.py', 'a=2')])
    assert not files.path('helper.py').exists()
    upload([('helper.py', 'a=1'), ('policy.py', 'a=2')])
    assert files.get('helper.py')['text'] == 'a=1'
    assert (files.root / 'policy.py').read_text() == 'value = 1\n'


def test_generated_types_are_parsed_without_torch():
    classes = completions('from torch import Tensor\nclass Robot:\n    position: Tensor # [B, 3] m\nclass PolicyObs:\n    robot: Robot\nObs = PolicyObs\n')
    assert classes['Obs']['robot']['type'] == 'Robot'
    assert classes['Robot']['position']['detail'] == '[B, 3] m'


def test_frozen_sources_do_not_follow_later_edits(files, tmp_path):
    frozen = freeze_source(files.root, tmp_path / 'frozen' / 'project', files.contents(), 'a' * 40)
    (files.root / 'policy.py').write_text('later=1')
    assert (frozen / 'policy.py').read_text() == 'value = 1\n'
    assert not (frozen / 'policy.py').is_symlink()
    assert (frozen / 'assets').is_symlink()
    assert json.loads((frozen / '.source-version.json').read_text())['commit'] == 'a' * 40
    trace = f'Traceback:\n  File "{frozen}/policy.py", line 3, in forward\nValueError: wrong shape'
    assert traceback_locations(trace, frozen)[0]['line'] == 3


@pytest.mark.parametrize('cancel', [False, True])
def test_timeout_and_cancel_reap_only_owned_process_group(files, tmp_path, monkeypatch, cancel):
    import tools.editor_checks as checks
    runner = tmp_path / 'runner'
    runner.mkdir()
    (runner / 'run.sh').write_text('exec ' + sys.executable + ' -c "import time; time.sleep(60)"\n')
    monkeypatch.setattr(checks, 'ROOT', runner)
    monkeypatch.setitem(checks.TIMEOUTS, 'check', .3 if not cancel else 30)
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    try:
        job = checks.CodeCheck(files, 'check')
        if cancel:
            job.cancel()
        deadline = time.time() + 5
        while job.ended is None and time.time() < deadline:
            time.sleep(.05)
        assert job.result == ('cancelled' if cancel else 'timeout')
        assert job.process.poll() is not None
        assert unrelated.poll() is None
    finally:
        unrelated.kill(); unrelated.wait()


def test_local_training_records_and_runs_the_submitted_source(tmp_path, monkeypatch):
    from tools import training_jobs
    root = tmp_path / 'projects' / 'demo'
    root.mkdir(parents=True)
    (root / 'train.yaml').write_text('env: {train: {total_num_envs: 1}}\n')
    (root / 'policy.py').write_text('version = 1\n')
    monkeypatch.setattr(training_jobs, 'ROOT', tmp_path)
    monkeypatch.setattr(training_jobs, 'JOBS', tmp_path / 'outputs' / 'jobs')
    monkeypatch.setattr(training_jobs, '_spawn', lambda job: None)
    job = training_jobs.start('demo', phases=('check', 'train'))
    (root / 'policy.py').write_text('version = 2\n')
    assert (Path(job['source']) / 'policy.py').read_text() == 'version = 1\n'
    assert training_jobs.command(job, 'check')[-2:] == ['--source', job['source']]
    history = GitHistory(root, tmp_path / 'outputs' / 'editor')
    assert history.file(job['source_commit'], 'policy.py') == 'version = 1\n'


pytestmark = pytest.mark.group_core
