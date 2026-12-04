"""Gaussian splats of scanned maps in Newton's preview window.

Neither Newton's GL viewer nor the visualizer draws a ``ParticleField3DGaussianSplat`` prim, and a map's collision
mesh is ``guide`` purpose, which Newton hides unless it is told to show colliders: a scanned map is therefore not
drawn at all, and ``view`` shows the robots in empty space. Logging each splat prim as a coloured point cloud is
what makes it visible. Scene cameras and path-traced frames read the splats themselves, and physics uses the
collision mesh, so this only affects the preview window.
"""

SPLAT_TYPES = ('ParticleField3DGaussianSplat', 'GaussianSplat')


def has_splats(description):
    """Whether a visible entity of the scene is a scanned map of Gaussians (its import record says so): the preview
    then draws through the camera renderer, which renders them, rather than the GL window's point cloud."""
    import json
    from pathlib import Path
    from shared.assembly.assets import workspace_file
    for node, _ in description.index().values():
        usd = (getattr(node, 'parameters', None) or {}).get('usd_path')
        if not isinstance(usd, str) or getattr(node, 'visible', True) is False:
            continue
        try:
            record = json.loads((Path(workspace_file(usd)).parent.parent / 'IMPORT.json').read_text())
        except (OSError, ValueError):
            continue
        if record.get('kind') == 'map' and record.get('format') == 'gaussian':
            return True
    return False


def splat_prims(stage, root=None):
    """The drawn Gaussian splat prims of ``stage`` (below ``root`` when given), in stage order."""
    from pxr import Usd, UsdGeom
    found = []
    start = stage.GetPrimAtPath(root) if root is not None else stage.GetPseudoRoot()
    if start is None or not start.IsValid():
        return found
    for prim in Usd.PrimRange(start, Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() not in SPLAT_TYPES or not prim.IsActive():
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        found.append(prim)
    return found


def log_gaussians(visualizer, stage, root=None, env_index=0):
    """Log the splat prims of ``stage`` into the preview window; returns the prim paths logged.

    Only ``env_index``'s own splats and the global ones: every environment carries its own copy of a map, one map
    per window is drawn. ``[]`` when the viewer has no Gaussian drawing at all (the OVRTX viewer) or the stage has
    no splats."""
    viewer = getattr(visualizer, '_viewer', None)
    if viewer is None or not hasattr(viewer, 'log_gaussian'):
        return []
    import newton
    logged = []
    for prim in splat_prims(stage, root):
        if not _shown(str(prim.GetPath()), env_index):
            continue
        gaussian = newton.Gaussian.create_from_usd(prim)
        if not gaussian.count:
            continue
        viewer.log_gaussian(str(prim.GetPath()), gaussian, xform=_placement(prim))
        logged.append(str(prim.GetPath()))
    return logged


def _shown(path, env_index):
    """Whether the preview draws this prim: everything outside ``/World/envs/``, and environment ``env_index``."""
    parts = path.split('/')
    return 'envs' not in parts or (len(parts) > parts.index('envs') + 1
                                   and parts[parts.index('envs') + 1] == f'env_{env_index}')


def _placement(prim):
    """The prim's world transform as a Newton transform, or ``None`` at the origin (a map USD is authored there)."""
    import logging
    import numpy as np
    from pxr import Gf, Usd, UsdGeom
    matrix = Gf.Matrix4d(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    translation = np.array(matrix.ExtractTranslation())
    rotation = matrix.ExtractRotationQuat()
    imaginary = np.array(rotation.GetImaginary())
    real = float(rotation.GetReal())
    scale = float(real ** 2 + imaginary @ imaginary) ** .5
    if abs(scale - 1.0) > 1e-6:
        logging.warning('预览里的高斯点云忽略 %s 的缩放 %s', prim.GetPath(), round(scale, 4))
    if not np.any(np.abs(translation) > 1e-6) and abs(abs(real) - 1.0) < 1e-6:
        return None  # identity, or a 180 degree turn about z, which the points already carry
    import warp as wp
    return wp.transformf(wp.vec3(*map(float, translation)),
                         wp.quat(float(imaginary[0]), float(imaginary[1]), float(imaginary[2]), real))
