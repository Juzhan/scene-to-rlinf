"""NeoWorld-10K: the manifest is the catalogue, one object is fetched when used (network mocked here)."""
import json

import pytest

from shared import neoworld

pytestmark = pytest.mark.group_editor  # runs in the [editor] dependency group (the shelf test starts the editor)

ROWS = [{'object_id': 'aud_adjustable_loudspeaker-abc--00005', 'category': 'aud_adjustable_loudspeaker',
         'category_name': 'Mechanically adjustable loudspeaker', 'domain': 'Audio and musical equipment',
         'family': 'Loudspeakers', 'joint_count': 1, 'part_count': 2,
         'files': {'usd': 'objects/aud_adjustable_loudspeaker-abc--00005/object.usdz',
                   'urdf': 'objects/aud_adjustable_loudspeaker-abc--00005/object.urdf'}},
        {'object_id': 'hh_basket-def--00001', 'category': 'hh_basket', 'category_name': 'Basket',
         'domain': 'Furniture and general storage', 'family': 'Containers', 'joint_count': 0, 'part_count': 1,
         'files': {'usd': 'objects/hh_basket-def--00001/object.usdz'}}]


@pytest.fixture
def cached(tmp_path, monkeypatch):
    cache = tmp_path / '.cache'
    (cache / 'thumbnails').mkdir(parents=True)
    (cache / neoworld.MANIFEST).write_text('\n'.join(json.dumps(row) for row in ROWS) + '\n')
    monkeypatch.setattr(neoworld, 'CACHE', cache)
    monkeypatch.setattr(neoworld, 'MIRROR', tmp_path / 'assets' / 'neoworld')
    monkeypatch.setattr(neoworld, '_manifest', [None])
    return tmp_path


def test_the_manifest_lists_objects_without_downloading_any(cached):
    assert len(neoworld.manifest(online=False)) == 2
    assert [row['object_id'] for row in neoworld.entries('LOUD')] == ['aud_adjustable_loudspeaker-abc--00005']
    assert [row['object_id'] for row in neoworld.entries('basket')] == ['hh_basket-def--00001']
    assert neoworld.entry('hh_basket-def--00001')['joint_count'] == 0
    with pytest.raises(KeyError, match='相近'):
        neoworld.entry('hh_basket-deff--00001')


def test_nothing_is_downloaded_until_the_object_is_used(cached, monkeypatch):
    row = neoworld.entry('aud_adjustable_loudspeaker-abc--00005')
    assert neoworld.local_source(row) == {}  # only the 2 MB manifest is here
    assert not neoworld.thumbnail(row['object_id'], cached / 'thumb.png', online=False)

    def offline(path, target, attempts=3):
        raise neoworld.Offline('没有网络')

    monkeypatch.setattr(neoworld, '_fetch', offline)
    with pytest.raises(neoworld.Offline):  # using it needs the one object fetched, nothing else
        neoworld.prepare(row['object_id'])


def test_one_object_downloads_only_its_usdz(tmp_path, monkeypatch):
    fetched = []

    def fetch(path, target, attempts=3):
        fetched.append(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'usdz' if path.endswith('.usdz') else b'')
        return target

    monkeypatch.setattr(neoworld, '_fetch', fetch)
    row = dict(ROWS[0])
    monkeypatch.setattr(neoworld, 'MIRROR', tmp_path)
    folder = neoworld.download(row)
    assert fetched == ['objects/aud_adjustable_loudspeaker-abc--00005/object.usdz']  # not the URDF, not the GLB
    assert (folder / 'source' / 'object.usdz').is_file()
    assert neoworld.local_source(row).keys() == {'usd'}


def test_the_editor_lists_neoworld_cards_and_downloads_on_add(tmp_path, monkeypatch):
    """Like SimReady: the shelf shows the catalogue; adding a card is what downloads the object."""
    import shutil
    from pathlib import Path
    import tools.web_editor as W

    root = Path(__file__).resolve().parents[1]
    project = tmp_path / 'goal'
    shutil.copytree(root / 'projects/go2_goal', project, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    cache = tmp_path / '.cache'
    cache.mkdir()
    (cache / neoworld.MANIFEST).write_text('\n'.join(json.dumps(row) for row in ROWS) + '\n')
    monkeypatch.setattr(neoworld, 'CACHE', cache)
    monkeypatch.setattr(neoworld, '_manifest', [None])
    fetched = []

    def fetch(path, target, attempts=3):  # the dataset's 1024 px render, as a real PNG
        fetched.append(path)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        render(target)
        return target

    monkeypatch.setattr(neoworld, '_fetch', fetch)
    monkeypatch.setattr(W, 'THUMBNAILS', tmp_path / 'thumbs')

    prepared, added = [], []
    usd = tmp_path / 'usd' / 'object.usda'
    usd.parent.mkdir()
    usd.write_text('#usda 1.0\n')

    def prepare(object_id, progress=None):
        prepared.append(object_id)
        return {'kind': 'object', 'usd': str(usd)}

    monkeypatch.setattr(neoworld, 'prepare', prepare)
    editor = W.Editor(str(project / 'scene.yaml'), port=0, native_preview=False)
    try:
        editor._load_neoworld()
        cards = [item for item in editor.shelf_items if item['category'].startswith('neoworld:')]
        speaker = next(card for card in cards if card['label'] == 'Mechanically adjustable loudspeaker')
        assert speaker['members'][0]['key'] == 'neoworld:aud_adjustable_loudspeaker-abc--00005'
        # The dataset's own taxonomy: one shelf category per domain, in a group of its own, like SimReady's.
        assert speaker['category'] == 'neoworld:音响与乐器' and '添加时下载' in speaker['meta']
        groups = {category['value']: category['group'] for category in editor.shelf_categories}
        assert {'neoworld:', 'neoworld:音响与乐器', 'neoworld:家具与收纳'} <= groups.keys()
        assert len({groups[value] for value in groups if value.startswith('neoworld:')}) == 1
        assert all(member['image'] for card in cards for member in card['members'])  # variants have pictures too
        # The picture is the dataset's render, fetched when the browser draws the card (not with the catalogue),
        # kept as a small JPEG: a few kB for a 30-100 px tile instead of a 1024 px PNG.
        assert fetched == [] and speaker['image'].startswith('thumb/neoworld')
        picture = editor.shelf_picture('neoworld:aud_adjustable_loudspeaker-abc--00005')
        assert picture[:2] == b'\xff\xd8' and len(picture) < 20_000
        from PIL import Image
        import io
        assert max(Image.open(io.BytesIO(picture)).size) == neoworld.PICTURE
        assert fetched == ['objects/aud_adjustable_loudspeaker-abc--00005/renders/isometric.png']
        editor.shelf_picture('neoworld:aud_adjustable_loudspeaker-abc--00005')  # cached: no second fetch
        assert len(fetched) == 1
        job = editor.library_add('neoworld:aud_adjustable_loudspeaker-abc--00005', 'speaker', [0.0, 0.0, 0.0])
        for _ in range(200):
            if not job['running']:
                break
            import time
            time.sleep(0.05)
        assert prepared == ['aud_adjustable_loudspeaker-abc--00005']  # downloaded only when added
        assert 'world/speaker' in editor.items or 'speaker' in str(editor.snapshot['entities'])
        assert not job.get('error'), job
    finally:
        editor.server.stop()


def render(target):
    from PIL import Image
    Image.new('RGBA', (1024, 1024), (200, 120, 60, 255)).save(target)


def test_the_picture_is_the_datasets_own_render_kept_small(cached, monkeypatch):
    from pathlib import Path
    requested = []

    def fetch(path, target, attempts=3):
        requested.append(path)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        render(target)
        return target

    monkeypatch.setattr(neoworld, '_fetch', fetch)
    target = cached / 'thumb.jpg'
    assert neoworld.thumbnail('hh_basket-def--00001', target)
    assert requested == ['objects/hh_basket-def--00001/renders/isometric.png']  # not the 30 MB model
    assert neoworld.thumbnail('hh_basket-def--00001', target) and len(requested) == 1  # cached
    kept = sorted(path.name for path in (cached / '.cache' / 'pictures').iterdir())
    assert kept == ['hh_basket-def--00001.jpg']  # only the small copy stays, not the 1024 px render
    assert not neoworld.thumbnail('aud_adjustable_loudspeaker-abc--00005', target, online=False)


def test_prefetch_keeps_every_missing_picture_and_gives_up_offline(cached, monkeypatch):
    from pathlib import Path
    requested = []

    def fetch(path, target, attempts=3):
        requested.append(path)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        render(target)
        return target

    monkeypatch.setattr(neoworld, '_fetch', fetch)
    assert neoworld.thumbnail('hh_basket-def--00001', cached / 'thumb.jpg')  # already kept: not fetched again
    assert neoworld.prefetch_pictures() == (1, 0)
    assert len(requested) == 2 and neoworld.prefetch_pictures() == (0, 0)

    def offline(path, target, attempts=3):
        raise neoworld.Offline('没有网络')

    monkeypatch.setattr(neoworld, '_fetch', offline)
    for path in (cached / '.cache' / 'pictures').iterdir():
        path.unlink()
    assert neoworld.prefetch_pictures() == (0, 2)


def test_an_object_imported_by_an_older_wrapper_is_wrapped_again(cached, monkeypatch):
    """An entity added before a wrapper fix keeps its path; refresh repairs that wrapper from the file here."""
    folder = neoworld.MIRROR / 'hh_basket-def--00001'
    (folder / 'source').mkdir(parents=True)
    (folder / 'source' / 'object.usdz').write_bytes(b'usdz')
    (folder / 'IMPORT.json').write_text(json.dumps({'kind': 'object', 'usd': 'old.usda'}))  # no wrapper version
    wrapped = []

    def import_asset(directory, kind, name, main=None, progress=None):
        wrapped.append((name, main))
        return {'kind': 'object', 'usd': 'new.usda'}

    import shared.asset_import
    monkeypatch.setattr(shared.asset_import, 'import_asset', import_asset)
    assert neoworld.refresh() == ['hh_basket-def--00001']
    assert wrapped == [('hh_basket-def--00001', 'object.usdz')]
    assert json.loads((folder / 'IMPORT.json').read_text())['neoworld_wrapper'] == neoworld.WRAPPER
    assert neoworld.refresh() == []  # up to date: nothing done again


def test_the_size_of_an_added_object_is_stated(tmp_path):
    """NeoWorld's metric scale is unverified, so adding an object states its outer size from the wrapper."""
    usd = tmp_path / 'object.usda'
    usd.write_text('#usda 1.0\n(\n    defaultPrim = "Asset"\n    upAxis = "Z"\n)\n'
                   'def Xform "Asset" {\n    def Cube "box" {\n        double size = 2\n'
                   '        float3 xformOp:scale = (0.4, 0.1, 0.3)\n        uniform token[] xformOpOrder = ["xformOp:scale"]\n'
                   '    }\n}\n')
    assert neoworld.size({'usd': str(usd)}) == [0.8, 0.2, 0.6]
    (tmp_path / 'empty.usda').write_text('#usda 1.0\n')
    assert neoworld.size({'usd': str(tmp_path / 'empty.usda')}) is None
