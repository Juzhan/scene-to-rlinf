"""Browser code actions; file storage and process execution stay in their small modules."""
import ast
import copy
import io
import base64
from pathlib import Path
import zipfile

from tools.editor_files import GitHistory, atomic_text, MAX_FILE, MAX_TOTAL, MAX_FILES, source_name, digest


def stage(editor):
    """Materialize scene controls and recipe fields into the same source draft as code."""
    from shared.assembly import editing
    from shared.assembly.object_schema import generate
    from shared.assembly.layout import load_world_spec
    pending = copy.deepcopy(editor.pending)
    editor._apply(editor.collect(), record=False)
    files = editor.files
    atomic_text(files.path(editor.target.name), editor.scene.read_text())
    scene = files.path(editor.target.name)
    try:
        if pending.get('simulation'):
            editing.write_simulation_settings(scene, pending['simulation'])
        if pending.get('training'):
            editing.write_training_settings(scene, {k: v for k, v in pending['training'].items()
                                                    if k in ('hidden_dims', 'action_std')})
            editing.write_training_recipe(scene, {k: v for k, v in pending['training'].items()
                                                  if k not in ('hidden_dims', 'action_std')})
        if pending.get('randomization') is not None:
            editing.write_randomization(scene, pending['randomization'], force=load_world_spec(editor.scene))
        if pending.get('hardware') is not None:
            editing.write_hardware_settings(scene, pending['hardware'])
        # Resolve assets in the actual project, and read the staged policy's return types.
        if files.path('task.py').is_file():
            files.path('observation.py')
            generate(editor.scene, source_directory=files.directory)
    except Exception:
        # A rejected save must keep every pending training field available for correction.
        for key in ('simulation', 'training', 'randomization', 'hardware'):
            editor.pending[key] = pending[key]
        raise


def completions(text):
    """The generated observation types, read as syntax; no Python evaluation or imports."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    classes = {}
    lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = {item.target.id: {'type': ast.unparse(item.annotation),
                                                  'detail': lines[item.lineno - 1].partition('#')[2].strip()}
                                  for item in node.body if isinstance(item, ast.AnnAssign)
                                  and isinstance(item.target, ast.Name)}
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            for target in node.targets:
                if isinstance(target, ast.Name) and node.value.id in classes:
                    classes[target.id] = classes[node.value.id]
    return classes


def get(editor, name, query):
    files = editor.files
    if name == 'state':
        return {'workspace': files.directory.name, 'files': files.listing(),
                'history': GitHistory(files.root, files.state).log(),
                'recoveries': [{k: v for k, v in row.items() if k not in ('contents', 'original')}
                               for row in files.recoveries()],
                'check': getattr(editor, 'code_check', None).status() if getattr(editor, 'code_check', None) else None}
    if name == 'file':
        return files.get(query.get('path', 'policy.py'))
    if name == 'types':
        return {'classes': completions(files.get('observation.py')['text'])}
    if name == 'version':
        path = query.get('path', 'policy.py')
        return {'path': path, 'text': GitHistory(files.root, files.state).file(query.get('commit'), path)}
    if name == 'recovery':
        entry = next((row for row in files.recoveries() if row['id'] == query.get('id')), None)
        if entry is None:
            raise ValueError('草稿不存在或仍在使用')
        return {'contents': entry['contents']}
    if name == 'check':
        check = getattr(editor, 'code_check', None)
        if check and check.project_root == files.root:
            return {**check.status(), 'stale': check.fingerprint != {name: digest(text) for name, text in files.contents().items()}}
        return None
    raise ValueError('未知的代码请求')


def post(editor, name, request):
    files = editor.files
    # A tab left on another project must never write into the newly selected project.
    if request.get('workspace') != files.directory.name:
        raise ValueError('当前项目已切换，请重新打开代码面板')
    if name == 'write':
        if request.get('path') == 'train.yaml' and any(editor.pending.get(k) for k in ('training', 'simulation', 'hardware', 'randomization')):
            raise ValueError('训练面板还有待应用的修改，请先运行语法检查再编辑 train.yaml')
        editor.checkpoint(('code', request.get('path')))
        result = files.put(request.get('path'), request.get('text'), request.get('revision'))
        editor.panel_revision += 1
        return result
    if name == 'upload':
        uploads = request.get('files') or []
        if request.get('zip'):
            raw = base64.b64decode(request['zip'], validate=True)
            if len(raw) > MAX_TOTAL:
                raise ValueError('ZIP 超过 16 MiB')
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                entries = [item for item in archive.infolist() if not item.is_dir()]
                if len(entries) > MAX_FILES or sum(item.file_size for item in entries) > MAX_TOTAL:
                    raise ValueError('解压后超过 500 个文件或 16 MiB')
                uploads = []
                for item in entries:
                    source_name(item.filename)
                    if (item.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError('ZIP 不能包含符号链接')
                    if item.file_size > MAX_FILE:
                        raise ValueError(f'{item.filename} 超过 1 MiB')
                    uploads.append({'path': item.filename, 'text': archive.read(item).decode('utf-8')})
        if not uploads or len(uploads) > MAX_FILES:
            raise ValueError('请选择代码文件；最多 500 个')
        # Validate the entire batch before changing any draft; overwrite is explicit in the UI.
        names = [str(row.get('path', '')) for row in uploads]
        if len(names) != len(set(names)):
            raise ValueError('上传含重复文件名')
        before = files.contents()
        editor.checkpoint()
        try:
            for row in uploads:
                existing = files.get(row['path'])
                if existing['exists'] and not request.get('overwrite'):
                    raise ValueError(f"{row['path']} 已存在，请确认覆盖草稿")
                files.put(row['path'], row['text'], existing['revision'])
        except Exception:
            files.restore(before)
            raise
        editor.panel_revision += 1
        return {'files': names}
    if name == 'save':
        result = editor.save.__wrapped__(editor)
        editor._reload_policy()
        return result
    if name == 'diagnostics':
        errors = files.diagnostics()
        if not errors:
            try:
                stage(editor)
            except Exception as error:
                errors.append({'path': 'scene.yaml', 'line': 1, 'column': 1, 'severity': 'error', 'message': str(error)})
        return {'diagnostics': errors}
    if name == 'run':
        from tools.editor_checks import CodeCheck
        errors = files.diagnostics()
        if errors:
            return {'diagnostics': errors}
        stage(editor)
        previous = getattr(editor, 'code_check', None)
        if previous and previous.status()['status'] == 'running':
            raise ValueError('检查正在运行，请等待或先停止')
        editor.code_check = CodeCheck(files, request.get('operation'))
        return editor.code_check.status()
    if name == 'cancel':
        if getattr(editor, 'code_check', None):
            editor.code_check.cancel()
        return {}
    if name == 'restore':
        editor.checkpoint()
        before, scene_before = files.contents(), editor.scene.read_text()
        try:
            contents = GitHistory(files.root, files.state).contents(request.get('commit'))
            files.restore(contents)
            atomic_text(editor.scene, files.path(editor.target.name).read_text())
            editor.load()
        except Exception:
            files.restore(before)
            atomic_text(editor.scene, scene_before)
            editor.load()
            raise
        return {'files': files.listing()}
    if name == 'recover':
        editor.checkpoint()
        before = files.contents()
        try:
            changed = files.recover(request.get('id'))
            atomic_text(editor.scene, files.path(editor.target.name).read_text())
            editor.load()
        except Exception:
            files.restore(before)
            atomic_text(editor.scene, before[editor.target.name])
            editor.load()
            raise
        return {'files': changed}
    raise ValueError('未知的代码操作')
