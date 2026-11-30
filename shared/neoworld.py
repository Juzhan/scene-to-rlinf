"""NeoWorld-10K (Doxi-AI) articulated objects from Hugging Face: the manifest is the catalogue, one object is
fetched when it is used.

The dataset holds 1,324 SimReady-style objects (URDF / USDZ / GLB / Blender, with articulated joints). Only its
``manifest.jsonl`` (2 MB, cached) is read to list them; choosing one downloads just that object's USDZ and URDF into
``assets/neoworld/<object_id>/source/`` and imports it like any other file — the ordinary import writes ASSET.json,
the wrapper and the shelf entry, so the editor and ``usd_object`` need no special case. Preview renders (a few
hundred kB each) come on demand for the shelf picture.

License: CC-BY-4.0 (the dataset's LICENSE file); keep the attribution when showing these assets.
"""
import difflib
import json
import os
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Doxi-AI/NeoWorld-10K'
REVISION = '47cc035fe0a5d0b302d88435382bb7b4178fc945'  # the release this catalogue is stable against
LICENSE = 'CC-BY-4.0'
MIRROR = ROOT / 'assets' / 'neoworld'
CACHE = ROOT / '.cache' / 'neoworld'
MANIFEST = 'manifest.jsonl'
# What one object is made of, in the manifest's keys: its USDZ alone (articulated, meshes inside), not the URDF that
# points at 60 MB of loose GLB parts, nor the GLB and Blender alternatives beside it.
USED = ('usd',)
PREVIEW = 'isometric.png'
# The import's wrapper version: an object imported by an older one is wrapped again (refresh), from the file already
# here. 2: kinematic bodies made dynamic (NeoWorld authors every part kinematic, which Newton rejects below a joint).
WRAPPER = 2
# The dataset's 19 top-level domains, as the shelf names its categories (the English name stays searchable).
DOMAINS = {
    'Household cleaning, laundry and waste handling': '清洁、洗衣与垃圾处理',
    'Bathroom, hygiene and personal care': '卫浴与个人护理',
    'Furniture and general storage': '家具与收纳',
    'Kitchen, food-processing and catering equipment': '厨房与餐饮设备',
    'Computing, communications and general electronics': '电脑、通信与电子',
    'Office, education and document equipment': '办公与文教',
    'Audio and musical equipment': '音响与乐器',
    'Sports, exercise and recreation': '运动与休闲',
    'Wearable accessories and personal carrying equipment': '穿戴与随身携带',
    'Garden, grounds and outdoor living equipment': '园艺与户外',
    'Lighting, stage and exhibition equipment': '照明、舞台与展陈',
    'Optics, photography and imaging': '光学与摄影',
    'Medical, dental and assistive equipment': '医疗与辅具',
    'Safety, security and emergency equipment': '安全与应急',
    'Retail, vending and commercial service equipment': '零售与商用服务',
    'Measurement, scientific instrumentation and laboratories': '测量与实验仪器',
    'Industrial tools and manufacturing equipment': '工业工具与制造',
    'Transport packaging and material handling': '运输包装与搬运',
    'Land-vehicle components': '车辆部件',
}


def domain_label(domain):
    """The shelf name of a dataset domain (its own English name when it is new to this list)."""
    return DOMAINS.get(domain or '', domain or '其他')

_lock = threading.Lock()
_manifest = [None]
# Pictures not yet cached hit Hugging Face at most this many at a time: each takes seconds, but is small.
_fetching = threading.BoundedSemaphore(20)
PICTURE = 256  # px: the shelf shows cards of ~100 px and tiles of 30; the dataset's renders are 1024


class Offline(OSError):
    """Hugging Face could not be reached."""


def _url(path):
    endpoint = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')  # as huggingface_hub reads it
    return f'{endpoint}/datasets/{REPO}/resolve/{REVISION}/{path}'


_client = [None]


def _session():
    """One HTTP client for every download: a new connection to Hugging Face and then to its CDN costs ~3 s from
    here, a kept-alive one ~0.8 s per picture (the files themselves are small). Thread-safe; it pools connections."""
    with _lock:
        if _client[0] is None:
            import httpx
            _client[0] = httpx.Client(follow_redirects=True, timeout=120,
                                      limits=httpx.Limits(max_connections=24, max_keepalive_connections=24))
        return _client[0]


def _fetch(path, target, attempts=3):
    """Download one file to ``target`` (atomically); raises Offline when the network is not there."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # One temporary per thread: the shelf may ask for the same picture twice at once.
    temporary = target.with_name(f'{target.name}.{os.getpid()}.{threading.get_ident()}.part')
    for attempt in range(attempts):
        try:
            with _session().stream('GET', _url(path)) as response:
                if response.status_code == 404:
                    raise FileNotFoundError(f'{REPO}: 没有 {path}')
                response.raise_for_status()
                with temporary.open('wb') as stream:
                    for block in response.iter_bytes(1 << 20):
                        stream.write(block)
            temporary.replace(target)
            return target
        except FileNotFoundError:
            raise
        except Exception as error:  # noqa: BLE001 - any network problem is Offline for the caller
            temporary.unlink(missing_ok=True)
            if attempt == attempts - 1:
                raise Offline(f'Hugging Face 暂时无法连接：{error}') from None
    raise Offline('Hugging Face 暂时无法连接')


def manifest(online=True):
    """The dataset's ``manifest.jsonl`` rows: object id, category, part and joint counts, and its file paths."""
    with _lock:
        if _manifest[0] is not None:
            return _manifest[0]
    cached = CACHE / MANIFEST
    if not cached.is_file():
        if not online:
            raise Offline('NeoWorld-10K 的清单还没下载过（需要一次联网）')
        _fetch(MANIFEST, cached)
    rows = [json.loads(line) for line in cached.read_text().splitlines() if line.strip()]
    with _lock:
        _manifest[0] = rows
    return rows


def entries(query=None, limit=None):
    """Catalogue rows filtered by a case-insensitive substring of the object id or category name."""
    rows = manifest()
    if query:
        needle = query.strip().lower()
        rows = [row for row in rows
                if needle in row['object_id'].lower() or needle in (row.get('category_name') or '').lower()]
    return rows[:limit] if limit else rows


def entry(object_id):
    """One catalogue row by exact id, else the closest ids (a mistyped id names what it might have meant)."""
    rows = manifest()
    found = next((row for row in rows if row['object_id'] == object_id), None)
    if found is not None:
        return found
    close = difflib.get_close_matches(object_id, [row['object_id'] for row in rows], n=5)
    raise KeyError(f'NeoWorld-10K 没有 {object_id!r}' + (f'；相近：{", ".join(close)}' if close else ''))


def local_source(row):
    """The object's files in the mirror: ``{'usd': path, 'urdf': path}`` for those already downloaded."""
    folder = MIRROR / row['object_id'] / 'source'
    return {key: folder / Path(row['files'][key]).name for key in USED
            if row['files'].get(key) and (folder / Path(row['files'][key]).name).is_file()}


def download(row, progress=None):
    """Fetch the object's USDZ and URDF into the mirror (skipping what is already there); returns its folder."""
    have = local_source(row)
    for index, key in enumerate(USED):
        if key not in have:
            if progress:
                progress(f'下载 {row["category_name"] or row["object_id"]} 的 {key.upper()}…')
            _fetch(row['files'][key], MIRROR / row['object_id'] / 'source' / Path(row['files'][key]).name)
    return MIRROR / row['object_id']


def prepare(object_id, progress=None):
    """Download if needed, then import: the IMPORT.json record (``usd`` is what ``usd_object`` takes).

    Like a SimReady asset it stays a NeoWorld card on the shelf (adding it again reuses the download), not an entry
    of the workspace library: that one is for maintainers' own imports."""
    row = entry(object_id)
    download(row, progress)
    return _wrap(MIRROR / row['object_id'], row, progress)


def picture(object_id, online=True):
    """The shelf picture of an object, as JPEG bytes (None when it is not available offline).

    The dataset's 1024 px render (200-400 kB, seconds to fetch from here) is shrunk once to a 256 px JPEG of a
    few kB on a white background and only that is kept: the next look is instant, and all 1,324 objects take ~13 MB."""
    row = entry(object_id)
    cached = CACHE / 'pictures' / f'{object_id}.jpg'
    if cached.is_file():
        return cached.read_bytes()
    if not online:
        return None
    with _fetching:
        if not cached.is_file():  # fetched by another request while this one waited
            folder = Path(row['files']['usd']).parent  # the renders sit beside the model, in renders/
            original = CACHE / 'pictures' / f'{object_id}.{threading.get_ident()}.png'
            try:
                _fetch(row['files'].get('preview') or f'{folder}/renders/{PREVIEW}', original)
                from PIL import Image
                with Image.open(original) as image:
                    image = image.convert('RGBA')
                    image.thumbnail((PICTURE, PICTURE))
                    flat = Image.new('RGB', image.size, (255, 255, 255))
                    flat.paste(image, mask=image.getchannel('A'))
                    temporary = cached.with_name(f'{cached.name}.{threading.get_ident()}.part')
                    flat.save(temporary, 'JPEG', quality=85)
                    temporary.replace(cached)
            except (Offline, FileNotFoundError):
                return None
            finally:
                original.unlink(missing_ok=True)
    return cached.read_bytes()


def _wrap(folder, row, progress=None):
    """Import the downloaded USDZ (the wrapper and IMPORT.json), stamped with this wrapper version."""
    from shared.asset_import import import_asset
    record = import_asset(folder, kind='object', name=row['object_id'], main=Path(row['files']['usd']).name,
                          progress=progress or (lambda _: None))
    record['neoworld_wrapper'] = WRAPPER
    (Path(folder) / 'IMPORT.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    return record


def refresh(progress=None):
    """Wrap again every object here that an older wrapper version imported (no download: its USDZ is here).

    An entity added before a wrapper fix keeps pointing at the same wrapper path, so this repairs it in place. Returns
    the object ids it wrapped again."""
    redone = []
    for folder in sorted(MIRROR.glob('*/')) if MIRROR.is_dir() else []:
        record_path = folder / 'IMPORT.json'
        try:
            record = json.loads(record_path.read_text()) if record_path.is_file() else None
        except ValueError:
            record = None
        if record is None or record.get('neoworld_wrapper', 1) >= WRAPPER:
            continue
        try:
            row = entry(folder.name)
        except (KeyError, Offline):
            continue
        if not local_source(row):
            continue
        _wrap(folder, row, progress)
        redone.append(folder.name)
    return redone


def prefetch_pictures(workers=6, stop=None):
    """Fetch the shelf picture of every object not cached yet (about 10 MB kept; the dataset only has 1024 px renders,
    so the first time downloads ~400 MB). Few workers, so pictures the shelf asks for meanwhile still come first;
    gives up after a run of failures (offline). Returns (fetched, missing)."""
    from concurrent.futures import ThreadPoolExecutor
    wanted = [row['object_id'] for row in manifest()
              if not (CACHE / 'pictures' / f"{row['object_id']}.jpg").is_file()]
    fetched, failures = 0, [0]

    def one(object_id):
        if failures[0] >= 20 or (stop and stop()):
            return False
        try:
            ok = picture(object_id) is not None
        except Exception:  # noqa: BLE001 - one bad render does not stop the rest
            ok = False
        failures[0] = 0 if ok else failures[0] + 1
        return ok
    with ThreadPoolExecutor(workers) as pool:
        fetched = sum(pool.map(one, wanted))
    return fetched, len(wanted) - fetched


def size(record):
    """Outer size (x, y, z) in metres of an imported object at its rest pose, from its wrapper.

    NeoWorld's metric scale is ``unverified_from_images`` for every object (its annotations say so): a phone stand
    of 23 cm or a 4-in-a-row game 80 cm wide is in the files as such, so the editor states the size when it adds one."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(ROOT / record['usd']))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(
        stage.GetPseudoRoot()).ComputeAlignedRange()
    return None if box.IsEmpty() else [round(float(value), 3) for value in box.GetSize()]


def thumbnail(object_id, target, online=True):
    """Write the object's shelf picture (JPEG) to ``target``; False when it is not available offline."""
    data = picture(object_id, online)
    if data is None:
        return False
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_bytes(data)
    return True
