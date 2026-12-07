import json
import pytest
from bnn_inversion.review_revision.artifacts import RunStore, digest, file_hash


def test_identity_is_order_invariant_and_changes_with_inputs():
    assert digest({'a': 1, 'b': [2]}) == digest({'b': [2], 'a': 1})
    assert digest({'a': 1}) != digest({'a': 2})


def test_cache_rejects_stale_identity_and_partial_or_corrupted_output(tmp_path):
    store = RunStore(tmp_path / 'run', {'protocol': 1, 'source_hash': 'abc'})
    store.write_json('selected.json', {'method': 'rf'})
    with pytest.raises(ValueError, match='missing'):
        store.complete(['selected.json', 'predictions.npz'])
    store.complete(['selected.json'])
    assert store.is_complete(['selected.json'])
    with pytest.raises(ValueError, match='identity'):
        RunStore(tmp_path / 'run', {'protocol': 2, 'source_hash': 'abc'})
    store.write_json('selected.json', {'method': 'mlp'})
    assert not store.is_complete(['selected.json'])


def test_lock_cannot_be_replaced_or_add_test_scope(tmp_path):
    store = RunStore(tmp_path / 'run', {'protocol': 1})
    roles = dict(train_wells=['a'], calibration_wells=['b'], test_wells=['c'])
    store.freeze({'selected': 1, 'fit_wells': ['a'], 'calibration_wells': ['b']}, roles)
    before = file_hash(store.path/'locked_run.json')
    store.freeze({'selected': 1, 'fit_wells': ['a'], 'calibration_wells': ['b']}, roles)
    assert before == file_hash(store.path/'locked_run.json')
    with pytest.raises(ValueError, match='frozen'):
        store.freeze({'selected': 2, 'fit_wells': ['a'], 'calibration_wells': ['b']}, roles)
    other = RunStore(tmp_path / 'other', {'protocol': 1})
    with pytest.raises(ValueError, match='scope'):
        other.freeze({'fit_wells': ['a','c'], 'calibration_wells': ['b']}, roles)


def test_path_escape_is_rejected(tmp_path):
    store = RunStore(tmp_path/'run', {})
    with pytest.raises(ValueError, match='outside'):
        store.write_json('../escape.json', {})
