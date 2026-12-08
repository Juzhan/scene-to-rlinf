"""A real headless editor keeps code, graphical edits, undo and Git saves consistent."""
from pathlib import Path
import shutil
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_code_and_scene_share_one_save_and_undo(tmp_path):
    project = tmp_path / 'demo'
    shutil.copytree(ROOT / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    script = r'''
import sys
from pathlib import Path
from tools.web_editor import Editor
from tools.editor_files import GitHistory, FileConflict
from tools.editor_code import post, stage
from shared.assembly import frames as F
import tools.editor_files
import numpy as np

root = Path(sys.argv[1])
tools.editor_files.STATE = root.parent / 'editor-state'
editor = Editor(root / 'scene.yaml', port=0, native_preview=False)
try:
    original = {name: (root / name).read_text() for name in ('policy.py', 'task.py', 'scene.yaml', 'train.yaml', 'observation.py')}
    editor.apply_policy_preset.__wrapped__(editor, 'mlp', True)
    preset = editor.policy_file().read_text()
    assert preset != original['policy.py']
    assert (root / 'policy.py').read_text() == original['policy.py']
    editor.undo_edit.__wrapped__(editor)
    assert editor.policy_file().read_text() == original['policy.py']
    editor.redo_edit.__wrapped__(editor)
    assert editor.policy_file().read_text() == preset
    workspace = editor.files.directory.name
    marker = '\nraise RuntimeError("EDITOR_MUST_NOT_IMPORT_POLICY")\n'
    row = editor.files.get('policy.py')
    post(editor, 'write', {'workspace': workspace, 'path': 'policy.py', 'text': row['text'] + marker, 'revision': row['revision']})
    editor.info['world/robot']['node'].local = F.transform((1.5, 0.5, 0.05), np.eye(3))
    editor.pending['training'] = {'hidden_dims': [64, 64]}
    task = editor.files.get('task.py')  # edited here and outside: a real conflict
    post(editor, 'write', {'workspace': workspace, 'path': 'task.py', 'text': task['text'] + '\n# browser edit\n',
                           'revision': task['revision']})
    (root / 'task.py').write_text(original['task.py'] + '\n# external edit\n')
    try:
        editor.save.__wrapped__(editor)
    except FileConflict:
        pass
    else:
        raise AssertionError('external edit overwritten')
    assert (root / 'policy.py').read_text() == original['policy.py']
    assert (root / 'scene.yaml').read_text() == original['scene.yaml']
    assert (root / 'train.yaml').read_text() == original['train.yaml']
    (root / 'task.py').write_text(original['task.py'])
    result = editor.save.__wrapped__(editor)
    assert marker in (root / 'policy.py').read_text()
    assert 'hidden_dims: [64, 64]' in (root / 'train.yaml').read_text()
    assert '1.5' in (root / 'scene.yaml').read_text()
    assert not editor.unsaved()
    history = GitHistory(root, editor.files.state)
    assert history.file(result['commit'], 'policy.py') == (root / 'policy.py').read_text()
    first = history.log()[-1]['commit']
    post(editor, 'restore', {'workspace': workspace, 'commit': first})
    assert editor.policy_file().read_text() == original['policy.py']
    assert marker in (root / 'policy.py').read_text()  # restored into the draft first
    editor.save.__wrapped__(editor)
    assert (root / 'policy.py').read_text() == original['policy.py']
    assert 'hidden_dims: [128, 128]' in (root / 'train.yaml').read_text()
finally:
    editor.library.close()
    editor.server.stop()
    editor.discard_copy()
'''
    result = subprocess.run([sys.executable, '-c', script, str(project)], cwd=ROOT,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]


pytestmark = pytest.mark.group_editor
