"""Servers a training run can go to: ones that already exist and that this machine reaches by SSH with a key.

A server is ``{name, host, port, user, workspace, key}`` in ``~/.config/rlinf/servers.json`` (not in the repository):
``workspace`` is a checkout of this repository there, with its environments installed the same way. Nothing is
installed or scheduled from here; ``check`` lists what is missing (the same code version, ``.venv-il3``, a GPU).

A run on a server is the same ``run.sh`` command, started over SSH in its own process group (so stopping it ends
everything it started), with the project folder copied there first (rsync) and the run's records copied back.

    python tools/servers.py add lab --host 10.0.0.5 --user me --workspace /data/rlinf-workspace
    python tools/servers.py check lab
"""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path.home() / '.config' / 'rlinf'
SERVERS = CONFIG / 'servers.json'
FIELDS = ('name', 'host', 'port', 'user', 'workspace', 'key')


def servers():
    """The registered servers, in the order they were added."""
    if not SERVERS.is_file():
        return []
    return json.loads(SERVERS.read_text()).get('servers', [])


def server(name):
    found = next((item for item in servers() if item['name'] == name), None)
    if found is None:
        raise KeyError(f'没有登记服务器 {name}')
    return found


def _store(items):
    SERVERS.parent.mkdir(parents=True, exist_ok=True)
    temporary = SERVERS.with_name('.servers.json.tmp')
    temporary.write_text(json.dumps({'servers': items}, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, SERVERS)


def add(name, host, workspace, user='', port=22, key=''):
    """Register (or replace) a server."""
    if not re.fullmatch(r'[\w.-]+', name or '') or name == 'local':
        raise ValueError('服务器名只能用字母、数字、点、横线、下划线，且不能叫 local')
    if not host or not workspace:
        raise ValueError('需要地址和远端工作区路径')
    entry = {'name': name, 'host': host.strip(), 'port': int(port or 22), 'user': (user or '').strip(),
             'workspace': workspace.strip().rstrip('/'), 'key': os.path.expanduser((key or '').strip())}
    _store([item for item in servers() if item['name'] != name] + [entry])
    return entry


def remove(name):
    server(name)
    _store([item for item in servers() if item['name'] != name])


# ------------------------------------------------------------------------------------------------ talking to it
def ssh_options(entry):
    """What ssh (and rsync's ssh) is given: key only, no prompt, this tool's own known-hosts file."""
    options = ['-p', str(entry.get('port') or 22), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
               '-o', 'ServerAliveInterval=30', '-o', 'StrictHostKeyChecking=accept-new',
               '-o', f'UserKnownHostsFile={CONFIG / "known_hosts"}']
    if entry.get('key'):
        options += ['-i', entry['key']]
    return options


def target(entry):
    return f'{entry["user"]}@{entry["host"]}' if entry.get('user') else entry['host']


def ssh(entry, command):
    """The argv that runs shell ``command`` in the server's workspace."""
    CONFIG.mkdir(parents=True, exist_ok=True)
    return ['ssh', *ssh_options(entry), target(entry), f'cd {shlex.quote(entry["workspace"])} && {command}']


def rsync(entry, source, destination, *filters):
    """The argv that copies ``source`` to ``destination``; a remote side is written ``:path`` (in the workspace)."""
    CONFIG.mkdir(parents=True, exist_ok=True)
    side = lambda path: f'{target(entry)}:{entry["workspace"]}/{path[1:]}' if path.startswith(':') else path
    return ['rsync', '-a', '--partial', '-e', shlex.join(['ssh', *ssh_options(entry)]), *filters,
            side(source), side(destination)]


def run(argv, timeout=60):
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    return result.returncode, result.stdout, result.stderr


def remote_path(entry, local):
    """A path in this workspace, as the same path in the server's."""
    relative = Path(local).resolve().relative_to(ROOT)
    return f'{entry["workspace"]}/{relative.as_posix()}'


def local_path(entry, remote):
    """A path in the server's workspace, as the same path here."""
    prefix = entry['workspace'].rstrip('/') + '/'
    if not str(remote).startswith(prefix):
        raise ValueError(f'{remote} 不在服务器工作区 {entry["workspace"]} 里')
    return str(ROOT / str(remote)[len(prefix):])


def _local_commit():
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def check(name):
    """Whether a run can go there: ``{ok, problems, commit, local_commit, gpus}``. Only reads; installs nothing."""
    entry = server(name)
    probe = ('printf "commit=%s\\n" "$(git rev-parse HEAD 2>/dev/null)"; '
             'printf "dirty=%s\\n" "$(git status --porcelain --untracked-files=no -- run.py run.sh shared tools '
             'configs 2>/dev/null | wc -l)"; '
             'test -x .venv-il3/bin/python && echo venv=1 || echo venv=0; '
             'command -v rsync >/dev/null && echo rsync=1 || echo rsync=0; '
             'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed "s/^/gpu=/"')
    try:
        code, out, err = run(ssh(entry, probe), timeout=30)
    except subprocess.TimeoutExpired:
        return {'ok': False, 'problems': ['连接超时'], 'gpus': []}
    if code == 255 or (code and not out):
        return {'ok': False, 'problems': [f'连不上：{(err.strip().splitlines() or ["ssh 失败"])[-1]}'], 'gpus': []}
    if 'commit=' not in out:
        return {'ok': False, 'problems': [f'工作区 {entry["workspace"]} 不存在或不是这个仓库'], 'gpus': []}
    values = dict(line.split('=', 1) for line in out.splitlines() if '=' in line and not line.startswith('gpu='))
    gpus = [line[4:].strip() for line in out.splitlines() if line.startswith('gpu=')]
    problems, local = [], _local_commit()
    if not values.get('commit'):
        problems.append(f'{entry["workspace"]} 不是 git 工作区')
    elif values['commit'] != local:
        problems.append(f'代码版本不同：服务器 {values["commit"][:8]}，本机 {local[:8]}')
    if values.get('dirty', '0').strip() not in ('', '0'):
        problems.append('服务器工作区的共享代码有未提交的改动')
    if values.get('venv') != '1':
        problems.append('服务器上没有 .venv-il3（tools/setup_env.py 安装）')
    if values.get('rsync') != '1':
        problems.append('服务器上没有 rsync')
    if not gpus:
        problems.append('服务器上看不到 GPU（nvidia-smi）')
    return {'ok': not problems, 'problems': problems, 'commit': values.get('commit'), 'local_commit': local,
            'gpus': gpus}


def main(arguments=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='action', required=True)
    added = sub.add_parser('add')
    added.add_argument('name')
    added.add_argument('--host', required=True)
    added.add_argument('--workspace', required=True)
    added.add_argument('--user', default='')
    added.add_argument('--port', type=int, default=22)
    added.add_argument('--key', default='')
    sub.add_parser('list')
    for action in ('check', 'remove'):
        sub.add_parser(action).add_argument('name')
    args = parser.parse_args(arguments)
    if args.action == 'add':
        print(json.dumps(add(args.name, args.host, args.workspace, args.user, args.port, args.key), ensure_ascii=False))
    elif args.action == 'list':
        for item in servers():
            print(f'{item["name"]:<12} {target(item)}:{item["port"]}  {item["workspace"]}')
    elif args.action == 'check':
        print(json.dumps(check(args.name), indent=2, ensure_ascii=False))
    else:
        remove(args.name)
    return 0


if __name__ == '__main__':
    sys.exit(main())
