"""Small text-only project drafts and Git history for the browser editor.

No project module is imported here. Assets, datasets and checkpoints never enter
the draft or Git repository. The original project remains usable by run.py.
"""
from contextlib import contextmanager
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
# Source history, drafts and checks; tests point RLINF_EDITOR_STATE at a temporary folder (tests/conftest.py).
STATE = Path(os.environ.get('RLINF_EDITOR_STATE') or ROOT / 'outputs' / 'editor')
EXTENSIONS = {'.py', '.yaml', '.yml', '.json', '.md', '.toml', '.txt'}
EXCLUDED = {'assets', 'data', 'datasets', 'weights', 'outputs', 'runs', 'node_modules', '__pycache__'}
READONLY = {'observation.py', '__init__.py', 'assets.py', 'terms.py', 'project.py', 'scene.yaml'}
MAX_FILE = 1024 * 1024
MAX_TOTAL = 16 * MAX_FILE
MAX_FILES = 500


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest() if text is not None else None


class FileConflict(ValueError):
    pass


def source_name(name):
    """A relative source path, never an asset or hidden/system file."""
    if not isinstance(name, str) or not name or '\\' in name or any(ord(c) < 32 for c in name):
        raise ValueError('需要项目内的相对文件名')
    path = PurePosixPath(name)
    if path.is_absolute() or str(path) != name or any(
            part in ('', '.', '..') or part.startswith('.') or part in EXCLUDED or part.startswith('data_')
            for part in path.parts):
        raise ValueError('只能访问项目内的代码和配置文件，不能访问资产、数据或隐藏目录')
    if path.suffix not in EXTENSIONS and not (path.name in ('policy.py.bak', 'task.py.bak')):
        raise ValueError('支持 Python、YAML、JSON、TOML、Markdown 和文本文件')
    return path


def safe_path(root, name):
    path = source_name(name)
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'{name} 是符号链接，不能通过代码编辑器访问')
    if not current.resolve().is_relative_to(root.resolve()):
        raise ValueError('文件路径超出项目目录')
    return current


def read_text(path):
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > MAX_FILE:
        raise ValueError(f'{path.name} 不是可编辑文本，或超过 1 MiB')
    text = path.read_text(encoding='utf-8')
    if '\0' in text:
        raise ValueError(f'{path.name} 不是文本文件')
    return text


def source_files(root):
    found = []
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d not in EXCLUDED
                         and not d.startswith('data_') and not (Path(folder) / d).is_symlink())
        for file in sorted(files):
            name = (Path(folder) / file).relative_to(root).as_posix()
            try:
                path = safe_path(root, name)
            except ValueError:
                continue
            if path.is_file():
                if path.stat().st_size > MAX_FILE:
                    raise ValueError(f'{name} 超过 1 MiB；数据请放入 data/ 或 assets/')
                found.append(name)
            if len(found) > MAX_FILES:
                raise ValueError('项目源码文件超过 500 个；资产和数据请放到 assets/、data/ 等目录')
    return found


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.write-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            os.chmod(temporary, path.stat().st_mode)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def project_lock(root, state=None):
    directory = (state or STATE) / 'locks'
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()
    with (directory / key).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class ProjectFiles:
    def __init__(self, root, *, state=None):
        self.root = Path(root).resolve()
        self.state = Path(state or STATE)
        self.key = hashlib.sha256(str(self.root).encode()).hexdigest()[:24]
        self.directory = self.state / 'drafts' / (self.key + '-' + uuid.uuid4().hex[:12])
        self.directory.mkdir(parents=True)
        self.original = {}
        self.readonly_names = set(READONLY)
        self._lease = (self.directory / '.lease').open('w')
        fcntl.flock(self._lease, fcntl.LOCK_EX)
        self._cache = {}
        for name in source_files(self.root):
            value = read_text(safe_path(self.root, name))
            self.original[name] = value
            if value is not None:
                atomic_text(safe_path(self.directory, name), value)
        if sum(len((v or '').encode()) for v in self.original.values()) > MAX_TOTAL:
            self.close(discard=True)
            raise ValueError('项目源码超过 16 MiB，请将数据放入 data/ 或 assets/')
        self._manifest()

    def _manifest(self):
        atomic_text(self.directory / '.draft.json', json.dumps({
            'project': str(self.root), 'created': time.time(), 'original': self.original}, ensure_ascii=False))

    def path(self, name):
        source, target = safe_path(self.root, name), safe_path(self.directory, name)
        if name not in self.original:
            text = read_text(source)
            self.original[name] = text
            if text is not None:
                atomic_text(target, text)
            self._manifest()
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def contents(self):
        names = set(self.original) | set(source_files(self.directory))
        result = {}
        for name in sorted(names):
            path = safe_path(self.directory, name)
            stat = path.stat() if path.is_file() else None
            stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino) if stat else None
            previous = self._cache.get(name)
            if previous is None or previous[0] != stamp:
                self._cache[name] = (stamp, read_text(path))
            result[name] = self._cache[name][1]
        return result

    def _adopt(self, name, text):
        """Take the project's current ``text`` of ``name`` as both its base and its draft."""
        self.original[name] = text
        target = safe_path(self.directory, name)
        if text is None:
            target.unlink(missing_ok=True)
        else:
            atomic_text(target, text)
        self._cache.pop(name, None)

    def changed(self):
        return {name: text for name, text in self.contents().items() if text != self.original.get(name)}

    def readonly(self, name):
        return PurePosixPath(name).name in self.readonly_names or name.endswith('.bak')

    def get(self, name):
        path = self.path(name)
        text = read_text(path)
        return {'path': name, 'text': text or '', 'exists': text is not None, 'revision': digest(text),
                'readonly': self.readonly(name), 'dirty': text != self.original[name]}

    def put(self, name, text, expected):
        if self.readonly(name):
            raise ValueError(f'{name} 由系统维护，只读')
        if not isinstance(text, str) or '\0' in text or len(text.encode()) > MAX_FILE:
            raise ValueError('需要 UTF-8 文本，单个文件不能超过 1 MiB')
        path = self.path(name)
        if digest(read_text(path)) != expected:
            raise FileConflict(f'{name} 的草稿已经变化，请比较最新内容后再保存')
        contents = self.contents() | {name: text}
        if len(contents) > MAX_FILES or sum(len((v or '').encode()) for v in contents.values()) > MAX_TOTAL:
            raise ValueError('项目源码超过 500 个文件或 16 MiB')
        atomic_text(path, text)
        return self.get(name)

    def restore(self, contents):
        for name in set(self.contents()) | set(contents):
            path = self.path(name)
            text = contents.get(name)
            if text is None:
                path.unlink(missing_ok=True)
            else:
                atomic_text(path, text)

    def listing(self):
        return [{'path': name, 'readonly': self.readonly(name), 'dirty': text != self.original.get(name),
                 'size': len((text or '').encode())}
                for name, text in self.contents().items() if text is not None]

    def recoveries(self):
        """Only unlocked drafts of this project; an active editor keeps its lease."""
        found = []
        for directory in sorted((self.state / 'drafts').glob(self.key + '-*')):
            if directory == self.directory:
                continue
            try:
                with (directory / '.lease').open('a') as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    manifest = json.loads((directory / '.draft.json').read_text())
                    if manifest['project'] != str(self.root):
                        continue
                    names = set(manifest['original']) | set(source_files(directory))
                    changes = {name: read_text(safe_path(directory, name)) for name in names
                               if read_text(safe_path(directory, name)) != manifest['original'].get(name)}
                    if changes:
                        found.append({'id': directory.name, 'time': directory.stat().st_mtime,
                                      'files': list(changes), 'contents': changes, 'original': manifest['original']})
            except (OSError, ValueError, KeyError):
                continue
        # Old editor versions left an adjacent scene copy after a crash. Keep the file for manual recovery.
        import re
        for path in self.root.glob('.*.editing'):
            match = re.fullmatch(r'\.(.+)\.(\d+)\.editing', path.name)
            if not match or path.is_symlink():
                continue
            try:
                os.kill(int(match[2]), 0)
            except ProcessLookupError:
                name = match[1]
                try:
                    source_name(name)
                    content, before = read_text(path), read_text(safe_path(self.root, name))
                    if content != before:
                        found.append({'id': path.name, 'time': path.stat().st_mtime, 'files': [name],
                                      'contents': {name: content}, 'original': {name: before}})
                    else:
                        path.unlink()  # No unsaved work; never delete a different or live copy.
                except (OSError, ValueError):
                    pass
            except (PermissionError, OverflowError):
                pass
        return found

    def recover(self, identifier):
        entry = next((row for row in self.recoveries() if row['id'] == identifier), None)
        if entry is None:
            raise ValueError('草稿已不存在或仍有编辑器在使用')
        for name in entry['contents']:
            if read_text(safe_path(self.root, name)) != entry['original'].get(name):
                raise FileConflict(f'{name} 的原文件已变化；请先查看旧草稿并复制需要的内容')
        self.restore(self.contents() | entry['contents'])
        return entry['files']

    def diagnostics(self):
        errors = []
        for name, text in self.contents().items():
            if text is None:
                continue
            try:
                if name.endswith('.py'):
                    ast.parse(text, filename=name)
                elif name.endswith(('.yaml', '.yml')):
                    import yaml
                    yaml.safe_load(text)
                elif name.endswith('.json'):
                    json.loads(text)
                elif name.endswith('.toml'):
                    import tomllib
                    tomllib.loads(text)
            except Exception as error:
                mark = getattr(error, 'problem_mark', None)
                errors.append({'path': name, 'line': getattr(error, 'lineno', None) or (mark.line + 1 if mark else 1),
                               'column': getattr(error, 'offset', None) or (mark.column + 1 if mark else 1),
                               'message': str(error), 'severity': 'error'})
        return errors

    def commit(self, message='保存项目'):
        """Check *all* source conflicts before writing; roll back a failed write.

        API saves serialize under the project lock. Per-file replacements are atomic;
        this does not claim a filesystem transaction across a machine power failure.
        """
        with project_lock(self.root, self.state):
            contents = self.contents()
            for name, before in list(self.original.items()):
                outside = read_text(safe_path(self.root, name))
                if outside == before:
                    continue
                mine = contents.get(name)
                if mine != before and mine != outside:  # changed here and there, differently
                    raise FileConflict(f'{name} 已在编辑器外修改，未覆盖；重新加载或比较后再保存')
                # Not edited here (or edited to the same text): the draft follows the file on disk.
                self._adopt(name, outside)
                contents[name] = outside
            for name in contents.keys() - self.original.keys():
                if safe_path(self.root, name).exists():
                    raise FileConflict(f'{name} 已在编辑器外创建，未覆盖')
            history = GitHistory(self.root, self.state)
            # Create the initial version too, so the first browser save has a useful diff.
            history.record({k: v for k, v in self.original.items() if v is not None}, '打开项目时的版本')
            changed = {k: v for k, v in contents.items() if v != self.original.get(k)}
            written = []
            try:
                for name, text in changed.items():
                    path = safe_path(self.root, name)
                    if text is None:
                        path.unlink(missing_ok=True)
                    else:
                        atomic_text(path, text)
                    written.append(name)
                commit = history.record(contents, message)
            except Exception:
                for name in reversed(written):
                    path, before = safe_path(self.root, name), self.original.get(name)
                    if before is None:
                        path.unlink(missing_ok=True)
                    else:
                        atomic_text(path, before)
                raise
            self.original = dict(contents)
            self._manifest()
            return {'changed': bool(changed), 'commit': commit, 'files': list(changed)}

    def close(self, discard=False):
        import shutil
        if self._lease.closed:
            return
        clean = not self.changed()
        self._lease.close()
        if discard or clean:
            shutil.rmtree(self.directory, ignore_errors=True)


class GitHistory:
    """Git stores only the explicit source file set, outside the user's checkout."""
    def __init__(self, root, state=None):
        self.root = Path(root).resolve()
        key = hashlib.sha256(str(self.root).encode()).hexdigest()[:24]
        self.repo = Path(state or STATE) / 'history' / (key + '.git')

    def git(self, *args, data=None, check=True, env=None, raw=False):
        environment = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        environment.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
                           GIT_AUTHOR_NAME='Project editor', GIT_AUTHOR_EMAIL='editor@localhost',
                           GIT_COMMITTER_NAME='Project editor', GIT_COMMITTER_EMAIL='editor@localhost')
        environment.update(env or {})
        result = subprocess.run(['git', '--git-dir', str(self.repo), *args], input=data,
                                capture_output=True, text=True, timeout=30, env=environment)
        if check and result.returncode:
            raise ValueError('Git 版本保存失败：' + result.stderr.strip())
        return result.stdout if raw else result.stdout.strip()

    def record(self, contents, message):
        if len(contents) > MAX_FILES or sum(len((text or '').encode()) for text in contents.values()) > MAX_TOTAL:
            raise ValueError('项目源码超过 500 个文件或 16 MiB')
        if not self.repo.exists():
            self.repo.parent.mkdir(parents=True, exist_ok=True)
            self.git('init', '--bare', str(self.repo))
            self.git('symbolic-ref', 'HEAD', 'refs/heads/project')
        head = self.git('rev-parse', '--verify', 'refs/heads/project', check=False)
        with tempfile.TemporaryDirectory(prefix='rlinf-git-') as temporary:
            env = {'GIT_INDEX_FILE': str(Path(temporary) / 'index')}
            self.git('read-tree', '--empty', env=env)
            entries = []
            for name, text in sorted(contents.items()):
                source_name(name)
                if text is None or name.endswith('.bak'):
                    continue
                if len(text.encode()) > MAX_FILE:
                    raise ValueError(f'{name} 超过源码文件大小限制')
                blob = self.git('hash-object', '-w', '--stdin', data=text)
                entries.append(f'100644 {blob}\t{name}\0')
            self.git('update-index', '-z', '--index-info', data=''.join(entries), env=env)
            tree = self.git('write-tree', env=env)
        if head and self.git('rev-parse', head + '^{tree}') == tree:
            return head
        commit = self.git('commit-tree', tree, *(['-p', head] if head else []), '-m', message)
        self.git('update-ref', 'refs/heads/project', commit, head or '0' * 40)
        return commit

    def log(self):
        if not self.repo.exists():
            return []
        result = self.git('log', '-20', '--format=%H%x09%aI%x09%s', 'refs/heads/project', check=False)
        return [dict(zip(('commit', 'time', 'message'), line.split('\t', 2))) for line in result.splitlines()]

    def file(self, commit, name):
        import re
        source_name(name)
        if not re.fullmatch('[0-9a-f]{40}', commit or ''):
            raise ValueError('无效的版本号')
        # Only commits on this project's saved history are accepted.
        self.git('merge-base', '--is-ancestor', commit, 'refs/heads/project')
        return self.git('show', f'{commit}:{name}', raw=True)

    def contents(self, commit):
        import re
        if not re.fullmatch('[0-9a-f]{40}', commit or ''):
            raise ValueError('无效的版本号')
        self.git('merge-base', '--is-ancestor', commit, 'refs/heads/project')
        names = self.git('ls-tree', '-rz', '--name-only', commit, raw=True).split('\0')
        return {name: self.file(commit, name) for name in names if name}
