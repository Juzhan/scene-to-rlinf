"""One local project entry for checking, previewing and training a configured scene.

This module only reads configuration. Isaac and RLinf imports are deferred until
launch/registration; project asset and term factories must defer SDK imports too.
"""

from dataclasses import asdict, dataclass
from importlib import import_module, util
import json
import os
from pathlib import Path
import sys

from .assets import DEFAULT_BACKEND, backend_module, selected_backend


# Task id -> environment constructor. Kept here, not in the training integration, so
# ``view``/``record``/``smoke`` construct the same environment without the training framework.
_ENVIRONMENT_FACTORIES = {}


def register_environment_factory(task_id, *, factory):
    """Make ``task_id`` constructible outside the trainer; a second different factory is an error."""
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a nonempty string")
    if not callable(factory):
        raise TypeError("Environment factory must be callable")
    previous = _ENVIRONMENT_FACTORIES.get(task_id)
    if previous is not None and previous != factory:
        raise ValueError(f"Task {task_id} already has an environment factory")
    _ENVIRONMENT_FACTORIES[task_id] = factory


def environment_factory(task_id):
    """The registered constructor for ``task_id``, or None."""
    return _ENVIRONMENT_FACTORIES.get(task_id)


def require_online_backend(parameters):
    selected_backend(parameters)


def backend_interpreter(backend):
    """Interpreter able to import the selected simulator.

    A backend package may declare ``SDK`` (module it needs) and ``INTERPRETER`` (workspace
    path of a separate environment). That interpreter is chosen automatically unless the
    user named one with ``RLINF_PYTHON``.
    """
    from . import runtimes
    package = import_module(f'shared.backends.{selected_backend({"backend": backend})}')
    sdk = getattr(package, 'SDK', None)
    if sdk is None or util.find_spec(sdk) is not None:
        return sys.executable
    interpreter = getattr(package, 'INTERPRETER', None)
    candidate = Path(__file__).resolve().parents[2] / interpreter if interpreter else None
    if os.environ.get(runtimes.OVERRIDE) or candidate is None or not candidate.is_file():
        raise RuntimeError(f'{sys.executable} has no {sdk}; {runtimes.message((backend,))}'
                           + (f' (e.g. {interpreter})' if interpreter else ''))
    return str(candidate)


def follow_train_backend(cfg, overrides, previous=None):
    """A backend (or a backend's physics engine or renderer) chosen for training on the command line also moves evaluation.

    Recipes resolve ``env.eval`` from ``env.train`` before command-line overrides apply, so
    without this a train override would silently leave evaluation on the old simulator.
    An explicit eval choice, or an eval backend that already differed (``previous``), is kept.
    """
    keys = {item.lstrip('+').split('=', 1)[0] for item in overrides}
    if previous is not None and selected_backend(cfg.env.eval.init_params) != previous:
        return cfg
    from omegaconf import open_dict
    with open_dict(cfg):
        for name in ('backend', 'physics', 'renderer'):
            if f'env.train.init_params.{name}' in keys and f'env.eval.init_params.{name}' not in keys:
                cfg.env.eval.init_params[name] = cfg.env.train.init_params[name]
    return cfg


@dataclass
class PreparedScene:
    path: Path
    settings: dict
    application: dict
    factories: dict
    terms: dict
    tasks: dict
    description: object
    backend: str = DEFAULT_BACKEND


def project_registry(package=None, *, factories=None, terms=None, tasks=None, backend=DEFAULT_BACKEND, prefer=None):
    """Discover optional project assets.py and terms.py; never invoke factories.

    ``backend=None`` is the static view used for generated types and the catalog: asset names of every
    backend (``prefer``'s factories, the project's backend, win a shared name, else the default backend's),
    terms as on the default backend. Preparing a scene for one backend still rejects an asset that backend lacks."""
    from .assets import factories_for, installed_backends

    present = installed_backends()
    last = prefer if prefer in present else DEFAULT_BACKEND
    chosen = (*(name for name in present if name != last), last) if backend is None else (backend,)
    assets, registered_terms, registered_tasks = {}, {}, {}
    for name in chosen:
        assets.update(factories_for(name))
    support = backend_module(backend or DEFAULT_BACKEND, 'project')
    if package:
        for suffix in ("assets", "terms"):
            name = package + "." + suffix
            if util.find_spec(name) is None:
                continue
            module = import_module(name)
            if suffix == "assets":
                for one in chosen:
                    if backend_module(one, 'project').UNKEYED_FACTORIES:
                        assets.update(getattr(module, "FACTORIES", {}))
                    assets.update(getattr(module, 'BACKEND_FACTORIES', {}).get(one, {}))
            else:
                if not support.PROJECT_TERMS:
                    continue  # Native simulator terms are not portable across backends.
                registered_terms.update(getattr(module, "TERMS", {}))
                registered_tasks.update(getattr(module, "TASKS", {}))
    assets.update(factories or {})
    for category, entries in (terms or {}).items():
        registered_terms[category] = {**registered_terms.get(category, {}), **entries}
    registered_tasks.update(tasks or {})
    for label, registry in (("Asset", assets), ("Task", registered_tasks)):
        if not isinstance(registry, dict) or any(
            not isinstance(name, str) or not name or not callable(factory)
            for name, factory in registry.items()
        ):
            raise ValueError(f"{label} registry must map nonempty names to callable factories")
    return assets, registered_terms, registered_tasks


def _selected_sources(settings):
    """Observation sources chosen in observation groups and control components."""
    from .native_terms import selection as _selection
    from .layers import normalize
    settings = normalize(settings)
    sources = [name for group, selection in settings.get('observations', {}).items()
               for name in _selection(selection, f'observations.{group}')[0]]
    if 'control' in settings:
        from .control import component_observations
        sources += [entry['source'] for component in settings['control']['components'].values()
                    for entry in component_observations(component['observations'])]
    return sources


def _check_factory(name, parameters, factories, location):
    if name not in factories:
        raise ValueError(f"{location}: unknown asset factory {name!r}")
    if not isinstance(parameters, dict):
        raise ValueError(f"{location}: parameters must be a mapping")
    from .assets import check_parameters
    try:
        check_parameters(factories[name], parameters)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{location}: factory {name!r}: {error}") from error


def prepare_geometry(scene_config, *, project_package=None, backend=DEFAULT_BACKEND):
    """Scene tree and asset factories only, for visual export of a scene still being edited.

    Control, observations and Task are not compiled: an unfinished control section
    must not block seeing the scene.
    """
    from .layout import load_scene_config, load_world_spec
    path = Path(scene_config).expanduser().resolve()
    assets, _, _ = project_registry(project_package, backend=backend)
    settings = load_scene_config(path)
    application = {"headless": True, "enable_cameras": False, **settings.get("application", {})}
    application.update(headless=True, enable_cameras=False)
    description = load_world_spec(path, cameras=False, factories=assets)
    for entity_path, (node, _) in description.index().items():
        if node.factory:
            _check_factory(node.factory, node.parameters, assets, entity_path)
    return PreparedScene(path, settings, application, assets, {}, {}, description)


def refresh_observation_types(scene, package, **options):
    """Regenerate a live project's observation.py; a frozen run snapshot keeps the file it recorded.

    The generator's comments follow the shared code, so rewriting a snapshot would break its hash."""
    if package and package.startswith('_experiment_'):
        return
    from .object_schema import generate
    generate(scene, **options)


def prepare_scene(parameters, *, scene_config, project_package=None, factories=None,
                  terms=None, tasks=None, headless=None, enable_cameras=None, require_training=True):
    """Same static preparation for check, preview and every RLinf worker."""
    from .layout import load_scene_config, load_world_spec
    backend = selected_backend(parameters)
    path = Path(parameters.get("scene_config", scene_config)).expanduser().resolve()
    assets, registered_terms, registered_tasks = project_registry(
        project_package, factories=factories, terms=terms, tasks=tasks, backend=backend)
    try:
        settings = load_scene_config(path)
        if (Path(scene_config).parent / 'task.py').is_file() and project_package:
            if settings.get('variables') or settings.get('task'):
                raise ValueError('Python Task projects define evaluation in task.py; remove task/variables from scene.yaml')
            # Project-local assets must be discoverable while the typed schema
            # is regenerated, exactly as they are for the environment itself.
            refresh_observation_types(path, project_package, factories=assets, terms=registered_terms)
            registered_terms['object_api'] = {'module': project_package}
            task_module = import_module(project_package + '.task')
            if not callable(getattr(getattr(task_module, 'Task', task_module), 'evaluate', None)):
                raise ValueError('task.py must define evaluate(obs) or Task.evaluate(self, obs)')
        # Model registration belongs to the project, not an alternate scene file.
        if path != Path(scene_config).expanduser().resolve():
            original = load_scene_config(scene_config).get('control', {})
            alternate = settings.get('control', {})
            def model_boundary(control):
                role = control.get('train')
                component = control.get('components', {}).get(role, {})
                return role, component.get('model'), component.get('parameters', {})
            if model_boundary(original) != model_boundary(alternate):
                raise ValueError('Change the trained component in project scene.yaml; scene_config overrides may not change model registration')
        evaluation = None
        if 'object_api' not in registered_terms:
            from .legacy.task import evaluation_config
            evaluation = evaluation_config(settings)
        from .control import compile_control
        from .robot import robot_frames
        # The recipe's actor.model (configs/state_ppo.yaml hands it to the environment as init_params.model): a fixed
        # layer, or the trained one's trial step, gets it as ``config`` like the trained model in the workers.
        model = parameters.get('model')
        if model is not None and not isinstance(model, dict):
            from omegaconf import OmegaConf
            model = OmegaConf.to_container(model, resolve=True)
        settings['_model_config'] = model
        world = load_world_spec(path, cameras=False, factories=assets)
        settings['_robot_frames'] = robot_frames(world)
        settings, registered_terms = compile_control(settings, registered_terms, project_package=project_package,
                                                     backend=backend, world=world)
        application = {"headless": True, "enable_cameras": False, **settings.get("application", {})}
        if headless is not None:
            application["headless"] = headless
        if enable_cameras is not None:
            application["enable_cameras"] = enable_cameras
        description = load_world_spec(path, cameras=application["enable_cameras"], factories=assets)
        for entity_path, (node, _) in description.index().items():
            if node.factory:
                _check_factory(node.factory, node.parameters, assets, entity_path)
        backend_module(backend, 'project').validate_project(
            description, settings, registered_terms, tasks=registered_tasks, factories=assets,
            require_training=require_training, evaluation=evaluation)
        from .randomization import resolve
        randomization = parameters.get('randomization')
        if randomization is not None and not isinstance(randomization, dict):
            from omegaconf import OmegaConf
            randomization = OmegaConf.to_container(randomization, resolve=True)
        settings['_randomization'] = resolve(randomization, description)
        backend_module(backend, 'randomization').validate(settings['_randomization'], settings)
        return PreparedScene(path, settings, application, assets, registered_terms, registered_tasks, description, backend)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def _warnings(index):
    """What runs but not as authored: a global scanned map (Newton gives a global static mesh no collision masks once
    a scene has several environments, so the robot walks through it) is the one known here."""
    warnings = []
    for path, (node, _) in index.items():
        if node.scope != 'global' or node.factory != 'usd_object':
            continue
        usd = str((node.parameters or {}).get('usd_path') or '')
        if not usd:
            continue
        target = Path(usd) if Path(usd).is_absolute() else Path.cwd() / usd
        for parent in target.parents:
            record = parent / 'IMPORT.json'
            if record.is_file():
                try:
                    if json.loads(record.read_text()).get('kind') == 'map':
                        warnings.append(f'{path}: a scanned map as a global entity has no collision once a scene has '
                                        'several environments (Newton); drop scope: global so each environment has '
                                        'its own copy')
                except ValueError:
                    pass
                break
    return warnings


def check_project(cfg, *, scene_config, project_package=None, **registries):
    """Static CLI report. Physical behavior and tensor sizes require a smoke run."""
    environment = cfg.env.eval if cfg.runner.only_eval else cfg.env.train
    prepared = prepare_scene(environment.init_params, scene_config=scene_config,
                             project_package=project_package, **registries)
    from .layout import load_scene_config
    from .layers import layer_name_errors
    raw = load_scene_config(scene_config)
    mismatched = layer_name_errors(raw.get("policy"), Path(scene_config).parent)
    if mismatched:  # the first step would fail with an AttributeError on the typed view
        raise ValueError("策略层之间读的名字对不上：\n  " + "\n  ".join(mismatched))
    authored = load_scene_config(scene_config).get("control", {}).get("output")
    if authored:  # automatic targets (no control.output) drive all joints of each robot
        from .control import require_listed_joints
        require_listed_joints(authored)
    from .scene_metadata import scene_metadata
    index = prepared.description.index()
    metadata = scene_metadata(prepared.description)
    joints = prepared.description.ordered_connections()
    layout = []
    for path, (node, _) in index.items():
        mount = prepared.description.resolve_mount(path, node.mount) if node.mount else None
        layout.append({"path": path, "native_key": metadata.keys.get(path), "kind": node.kind, "factory": node.factory,
                       "local_pose": asdict(node.pose), "parameters": node.parameters,
                       "mount": asdict(mount) if mount else None,
                       "scope": node.scope, "meshes": list(node.meshes), "prim_name": node.prim_name})
    task_evaluation = None
    if 'object_api' not in prepared.terms:
        from .legacy.task import evaluation_config
        from .legacy.sources import validate_sources
        task_evaluation = validate_sources(evaluation_config(prepared.settings),
                                           prepared.terms.get("signals"), prepared.settings)
    return {"scene_config": str(prepared.path), "entities": list(index), "warnings": _warnings(index),
            "task_evaluation": task_evaluation,
            "control": prepared.settings.get("control"),
            "connections": len(joints), "observations": prepared.settings["observations"],
            "actions": list(prepared.settings["actions"]), "task": "task.py" if "object_api" in prepared.terms else prepared.settings.get("task", {}).get("preset", "custom"),
            "capabilities": {"backend": prepared.backend, "training": "RLinf PPO", "task": "Python" if "object_api" in prepared.terms else "legacy native terms",
                             "commands": ["check", "view", "record", "smoke", "train", "evaluate"],
                             "validation": "static; runtime capabilities require smoke/evaluation"},
            "layout": layout, "physical_connections": [asdict(joint) for joint in joints],
            "layout_note": "Poses are authored relative to logical parents; sensor mounts use body-local poses. "
                           "Fixed attachments use parent_pose/child_pose. These are not measured world poses.",
            "enable_cameras": prepared.application["enable_cameras"],
            "checks": "asset names/arguments, composition references, task and observation selection",
            "limitations": "Native SDK configuration, tensor dimensions and physical behavior require smoke/view"}


class Project:
    """The entire project entry: scene.yaml, optional assets/terms, and policy.py.

    Projects bind ``register = project.register`` and ``check = project.check``;
    no project environment class or simulator loop is needed.
    """

    def __init__(self, source, package, *, task_id, model_type):
        self.scene_config = Path(source).resolve().parent / "scene.yaml"
        self.package, self.task_id, self.model_type = package, task_id, model_type

    def check(self, cfg):
        return check_project(cfg, scene_config=self.scene_config, project_package=self.package)

    def make_environment(self, parameters, num_envs, seed, horizon, **options):
        make_environment = backend_module(selected_backend(parameters), 'environment').make_environment
        return make_environment(parameters, num_envs, seed, horizon, scene_config=self.scene_config,
                                project_package=self.package, **options)

    def trained_component(self):
        """``(component, layered)`` from scene.yaml: the trained layer's entry, and whether this is a
        ``policy.layers`` project (its ``weights`` are then the whole adapter's checkpoint)."""
        from .control import component_config
        from .layout import load_scene_config
        settings = load_scene_config(self.scene_config)
        if 'control' not in settings:
            return {}, False
        control = component_config(settings['control'], self.package)
        return control['components'][control['train']], control.get('layers') is True

    def model_builder(self):
        """``build(config, torch_dtype)`` for the trained component: the layer's model, or ``build_model``.

        Weights that are a checkpoint of the whole PPO adapter stay with the adapter (register);
        a fixed layer's own ``weights`` are loaded here.
        """
        policy = import_module(self.package + ".policy")
        from .layout import load_scene_config
        settings = load_scene_config(self.scene_config)
        if 'control' not in settings:
            return policy.build_model
        from .control import component_config, load_factory
        control = component_config(settings['control'], self.package)
        selected = control['components'][control['train']]
        if control.get('layers') is True:
            from .policy_runtime import build_layer
            drives = control['train'] == control['driver']

            def build_layer_model(config, torch_dtype):
                # Weights of the trained layer are a checkpoint of the whole adapter (see register).
                trained = {**selected, 'parameters': {k: v for k, v in selected.get('parameters', {}).items()
                                                      if k != 'weights'}}
                return build_layer(trained, actions=config.action_dim if drives else None,
                                   model_config=config).to(dtype=torch_dtype)
            return build_layer_model
        factory = load_factory(selected['model'])

        def build_fixed_layer(config, torch_dtype):
            return factory(config=config, torch_dtype=torch_dtype, **selected.get('parameters', {}))
        return build_fixed_layer

    def register(self):
        """Register the shared environment; with the training framework installed, also its RLinf model.

        ``check``/``view``/``record``/``smoke`` register here without RLinf. Training and
        evaluation need it, and then the project's model and its adapter are registered too.
        """
        register_environment_factory(self.task_id, factory=self.make_environment)
        object_api = (self.scene_config.parent / 'task.py').is_file()
        if object_api:
            factories, terms, _ = project_registry(self.package, backend=None)
            refresh_observation_types(self.scene_config, self.package, factories=factories, terms=terms)
        try:
            from rlinf.models import register_model
            from shared.integrations.rlinf.isaac import register_isaac_assembly_env
        except ModuleNotFoundError:
            return  # the training framework is an optional group (see docs/PACKAGING_PLAN.md)
        build = self.model_builder()
        if object_api:
            selected, layered = self.trained_component()
            project_build = build
            def build_object(config, torch_dtype):
                from shared.integrations.rlinf.object_policy import ObjectPolicy
                schema = import_module(self.package + '.observation')
                model = project_build(config, torch_dtype)
                import torch
                if config.num_action_chunks != 1:
                    raise ValueError('The PPO object adapter currently supports one action chunk')
                shapes = config.get('observation_shapes')
                if not shapes:
                    raise ValueError('Inspect the scene before constructing the object policy')
                import math
                # action_std: the initial spread of the sampled actions, in the units of the layer's actions.
                result = ObjectPolicy(model, schema.Obs, config.get('collect_gaussian_stats', False),
                                      action_dim=config.action_dim, hidden=config.get('hidden_dims') or (256, 128),
                                      log_std=math.log(float(config.get('action_std', .5))))
                result.to(dtype=torch_dtype)
                # Materialize LazyLinear layers (the project's and the default critic) before FSDP/optimizers.
                was_training = result.training
                result.eval()
                with torch.no_grad():
                    dtypes = config.get('observation_dtypes', {})
                    samples = {}
                    for key, shape in shapes.items():
                        dtype = getattr(torch, dtypes.get(key) or 'float32')
                        samples[key] = torch.zeros((1, *shape), dtype=torch_dtype if dtype.is_floating_point else dtype)
                    result._evaluate(samples)
                result.train(was_training)
                weights = selected.get('parameters', {}).get('weights') if layered else None
                if weights:
                    from .policy_runtime import weights_path
                    state = torch.load(weights_path(weights, selected['model']), map_location='cpu', weights_only=True)
                    if not result.legacy and 'model.actor_logstd' in state:
                        # Saved by a model that owned its action noise: now the adapter's log_std.
                        state['log_std'] = state.pop('model.actor_logstd')
                    result.load_state_dict(state, strict=True)
                checkpoint = config.get('initial_checkpoint')
                if checkpoint:
                    import torch
                    result.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
                return result
            build = build_object
        register_model(self.model_type, build, category="embodied", force=True)
        register_isaac_assembly_env(self.task_id, factory=self.make_environment)
