"""An older checkpoint kept for testing: its policy weights stay, what resuming needs goes."""
from pathlib import Path

import pytest


def test_an_older_checkpoint_keeps_only_its_policy_weights(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'third_party/RLinf-upstream'))
    checkpoints = pytest.importorskip('shared.integrations.rlinf.checkpoints')
    folder = tmp_path / 'global_step_4'
    weights = folder / checkpoints.WEIGHTS
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'w')
    (folder / 'actor' / 'dcp_checkpoint').mkdir()
    (folder / 'actor' / 'dcp_checkpoint' / '__0_0.distcp').write_bytes(b'optimizer')

    checkpoints._keep_weights(folder)
    assert [path.relative_to(folder) for path in folder.rglob('*') if path.is_file()] == [checkpoints.WEIGHTS]
    assert not (folder / 'actor' / 'dcp_checkpoint').exists()

    bare = tmp_path / 'global_step_2'
    (bare / 'actor').mkdir(parents=True)
    checkpoints._keep_weights(bare)  # nothing to test with: gone
    assert not bare.exists()


pytestmark = pytest.mark.group_train
