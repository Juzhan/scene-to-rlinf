"""Workspace checkpoint retention for RLinf embodied training."""

import shutil
from pathlib import Path

from rlinf.runners.embodied_runner import EmbodiedRunner


class RetainingEmbodiedRunner(EmbodiedRunner):
    """Use RLinf's saver, then retain only the configured recent checkpoints (older ones whole, or with
    ``runner.keep_old_weights`` just their policy weights)."""

    def _save_checkpoint(self):
        super()._save_checkpoint()
        self._prune_checkpoints()

    def _prune_checkpoints(self):
        keep = int(self.cfg.runner.get("keep_last_checkpoints", -1))
        if keep < 0:
            return
        if keep == 0:
            raise ValueError("runner.keep_last_checkpoints must be at least 1")

        root = (
            Path(self.cfg.runner.logger.log_path)
            / self.cfg.runner.logger.experiment_name
            / "checkpoints"
        )
        checkpoints = []
        for path in root.glob("global_step_*"):
            try:
                step = int(path.name.removeprefix("global_step_"))
            except ValueError:
                continue
            if path.is_dir():
                checkpoints.append((step, path))

        weights_only = bool(self.cfg.runner.get("keep_old_weights", False))
        for _, path in sorted(checkpoints)[:-keep]:
            if weights_only:
                _keep_weights(path)
                continue
            shutil.rmtree(path)
            self.logger.info(f"Removed superseded checkpoint {path}.")


# What an older checkpoint keeps with runner.keep_old_weights: the policy, enough to evaluate or record it (a quarter
# of the size); the optimizer and sharded state that resuming needs go.
WEIGHTS = Path("actor") / "model_state_dict" / "full_weights.pt"


def _keep_weights(path):
    weights = path / WEIGHTS
    if not weights.is_file():
        shutil.rmtree(path)
        return
    for item in path.rglob("*"):
        if item.is_file() and item != weights:
            item.unlink()
    for folder in sorted((item for item in path.rglob("*") if item.is_dir()), key=lambda item: -len(item.parts)):
        if not any(folder.iterdir()):
            folder.rmdir()
