"""Bounded check/smoke subprocesses over a frozen source copy (not a security sandbox)."""
import atexit
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

from tools.editor_files import ROOT, atomic_text, digest

TIMEOUTS = {'check': 120, 'smoke': 300}
LOG_LIMIT = 2 * 1024 * 1024


def freeze_source(root, destination, contents, revision=None):
    """Copy explicit text sources, reference existing large resources; never import user code."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name, text in contents.items():
        if text is not None:
            # Match the existing experiment snapshot convention for explicit project imports.
            frozen = re.sub(r'\bprojects\.' + re.escape(root.name) + r'\b', destination.name, text) if name.endswith(('.py', '.yaml', '.yml')) else text
            atomic_text(destination / name, frozen)
    # Keep project-relative assets available without copying them or including them in Git.
    def resources(source, target):
        for item in source.iterdir():
            if item.name.startswith('.') or item.name == '__pycache__':
                continue
            name = item.relative_to(root).as_posix()
            if name in contents:  # includes intentional source deletions
                continue
            output = target / item.name
            if item.is_dir() and output.is_dir():
                resources(item, output)
            elif not output.exists():
                output.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    resources(root, destination)
    atomic_text(destination / '.source-version.json', json.dumps({
        'project': root.name, 'original_project': str(root), 'commit': revision,
        'files': {name: digest(text) for name, text in contents.items() if text is not None}}, ensure_ascii=False))
    return destination


def traceback_locations(text, source):
    result = []
    source = Path(source).resolve()
    message = next((line for line in reversed(text.splitlines()) if line.strip()), '运行失败')
    for match in re.finditer(r'File "([^"\n]+)", line (\d+)', text):
        path = Path(match[1])
        if path.is_absolute() and path.resolve().is_relative_to(source):
            result.append({'path': path.resolve().relative_to(source).as_posix(), 'line': int(match[2]),
                           'column': 1, 'severity': 'error', 'message': message})
    return result


class CodeCheck:
    def __init__(self, files, operation):
        if operation not in TIMEOUTS:
            raise ValueError('只支持 check 或 smoke')
        self.operation, self.project = operation, files.root.name
        self.project_root = files.root
        contents = files.contents()
        self.fingerprint = {name: digest(text) for name, text in contents.items()}
        self.directory = files.state / 'checks' / uuid.uuid4().hex
        self.source = freeze_source(files.root, self.directory / ('_submission_' + self.directory.name), contents)
        self.log = self.directory / 'output.log'
        self.started, self.ended = time.time(), None
        self.result, self.error, self.returncode = 'running', None, None
        self._cancel = threading.Event()
        environment = {k: v for k, v in os.environ.items()
                       if k not in ('DISPLAY', 'RLINF_GROUP_INTERPRETER', 'RLINF_BACKEND_INTERPRETER', 'RAY_ADDRESS')}
        self.command = ['bash', 'run.sh', operation, self.project, '--source', str(self.source)]
        if operation == 'smoke':
            self.command += ['env.train.total_num_envs=1', f'runner.logger.log_path={self.directory / "results"}']
        with self.log.open('wb') as output:
            self.process = subprocess.Popen(self.command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                            stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        atexit.register(self.cancel)
        threading.Thread(target=self._watch, daemon=True, name='editor-code-check').start()

    def _kill(self):
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _watch(self):
        try:
            while self.process.poll() is None:
                if self._cancel.wait(.1):
                    self.error, self.result = '已停止', 'cancelled'
                    break
                if time.time() - self.started > TIMEOUTS[self.operation]:
                    self.error, self.result = f'超过 {TIMEOUTS[self.operation]} 秒，已停止整个检查进程组', 'timeout'
                    break
                if self.log.stat().st_size > LOG_LIMIT:
                    self.error, self.result = '输出超过 2 MiB，已停止检查', 'failed'
                    break
            # Reap any child left by user code, including after the main process exited.
            self._kill()
            self.returncode = self.process.wait()
            if self._cancel.is_set():
                self.result, self.error = 'cancelled', '已停止'
            if self.result == 'running':
                self.result = 'passed' if self.returncode == 0 else 'failed'
        finally:
            self.ended = time.time()
            atexit.unregister(self.cancel)

    def cancel(self):
        if self.result == 'running':
            self._cancel.set()
            self._kill()

    def status(self):
        with self.log.open('rb') as stream:
            stream.seek(max(0, self.log.stat().st_size - 64_000))
            text = stream.read(64_000).decode('utf-8', errors='replace')
        text = re.sub(r'\x1b\[[0-9;]*m', '', text)
        return {'operation': self.operation, 'status': self.result, 'started': self.started, 'ended': self.ended,
                'error': self.error, 'exit_code': self.returncode, 'log': text,
                'diagnostics': traceback_locations(text, self.source) if self.result == 'failed' else [],
                'source': str(self.source)}
