"""New environments in the browser and Blender editors: a draft copy of a maintained template.

It is the same skeleton as ``run.py new`` (``tools/create.py``), so a new environment
already has control targets, policy.py, task.py and train.yaml and can be checked and
trained. The draft lives in a temporary directory until the first save moves the whole
project to ``projects/<name>``; an existing project is never overwritten.
"""
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROJECTS = ROOT / 'projects'


DEFAULT_TEMPLATE = 'go2_goal'  # a new project starts from this one unless another is chosen


def create_draft(name, template=DEFAULT_TEMPLATE):
    """Copy ``template`` as project ``name`` into a temporary directory; returns its scene.yaml."""
    from tools.create import create_project
    if (PROJECTS / name).exists():
        raise FileExistsError(f'项目目录已经存在：projects/{name}')
    directory = Path(tempfile.mkdtemp(prefix='rlinf-environment-'))
    try:
        target, _ = create_project(name, template, destination=directory)
    except BaseException:
        shutil.rmtree(directory)
        raise
    return target / 'scene.yaml'


def publish_draft(scene, name):
    """Move the draft project of ``scene`` to projects/<name>; returns the new scene.yaml."""
    source, destination = Path(scene).parent, PROJECTS / name
    if destination.exists():
        raise FileExistsError(f'项目目录已经存在：projects/{name}')
    shutil.copytree(source, destination)
    shutil.rmtree(source.parent, ignore_errors=True)
    _repoint_visuals(destination, source)
    return destination / 'scene.yaml'


def _repoint_visuals(destination, source):
    """The copied mesh manifest still names the draft's ``.cache`` files, which are gone after publishing: point it at
    the copies, or every entity would be drawn as a placeholder box (and a mounted or fixed child lose the link
    frames that place it) until the editor exports the scene again."""
    manifest = destination / '.cache' / 'scene_visuals.json'
    if not manifest.is_file():
        return
    try:
        data = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return
    changed = False
    for record in (data.get('entities') or {}).values():
        path = record.get('path') if isinstance(record, dict) else None
        if not path:
            continue
        try:
            relative = Path(path).relative_to(source)
        except ValueError:
            continue
        record['path'] = str(destination / relative)
        changed = True
    if changed:
        manifest.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
