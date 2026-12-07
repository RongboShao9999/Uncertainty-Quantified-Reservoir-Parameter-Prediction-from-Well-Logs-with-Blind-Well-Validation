import numpy as np
import pandas as pd
import pytest

from bnn_inversion.review_revision import evaluation as ev
from bnn_inversion.review_revision import acquisition as ac


def test_point_and_interval_known_values():
    p = ev.point_metrics([0, 1, 2], [0, 0, 2])
    assert p['mae'] == pytest.approx(1/3)
    assert p['rmse'] == pytest.approx(np.sqrt(1/3))
    assert p['r2'] == pytest.approx(.5)
    m = ev.interval_metrics([0, 1, 3], [-1, 0, 0], [1, 2, 2], .8, 4, bounds=(0, 1))
    assert m['picp'] == pytest.approx(2/3)
    assert m['mpiw'] == 2
    assert m['nmpiw'] == .5
    assert m['interval_score'] == pytest.approx(16/3)
    assert m['physical_violation_rate'] == 1
    assert np.isnan(ev.point_metrics([1, 1], [1, 1])['r2'])


def test_m5_endpoint_keeps_bnn_mean_and_epistemic():
    mc = dict(mean=np.array([[1.]]), epistemic=np.array([[2.]]), aleatoric=np.array([[3.]]))
    bnn = dict(mean=np.array([[5.]]), epistemic=np.array([[7.]]), aleatoric=np.array([[11.]]))
    m = ev.fuse(mc, bnn, weight=1)
    assert m['mean'][0, 0] == 3
    assert m['epistemic'][0, 0] == 7
    assert m['aleatoric'][0, 0] == 3
    assert ev.fuse(mc, bnn, weight=1, ablation='no_epistemic')['epistemic'][0, 0] == 0
    assert ev.fuse(mc, bnn, ablation='simple')['aleatoric'][0, 0] == 7


def test_finite_sample_calibration_and_empty_failure():
    assert ev.conformal_quantile(np.arange(9.), .9) == 8
    assert np.isinf(ev.conformal_quantile(np.arange(9.), .95))
    with pytest.raises(ValueError, match='empty'):
        ev.conformal_quantile([], .8)
    pred = dict(mean=np.zeros((9, 1)), epistemic=np.ones((9, 1)), aleatoric=np.zeros((9, 1)))
    scale = ev.fit_calibration(np.arange(9.)[:, None], pred, .9)
    lo, hi = ev.intervals(pred, .9, calibration=scale)
    np.testing.assert_allclose(hi, 8.)
    np.testing.assert_allclose(lo, -8.)
    lo, hi = ev.intervals(pred, .95, calibration=ev.fit_calibration(np.zeros((9, 1)), pred, .95))
    assert np.isneginf(lo).all() and np.isposinf(hi).all()


def test_cqr_calibration_reduces_to_nonconformity_and_handles_crossing():
    pred = dict(mean=np.zeros((9, 1)), lower_90=np.zeros((9, 1)), upper_90=np.ones((9, 1)))
    cal = ev.fit_calibration(np.full((9, 1), 2.), pred, .9)
    lo, hi = ev.intervals(pred, .9, calibration=cal)
    np.testing.assert_allclose(lo, -1)
    np.testing.assert_allclose(hi, 2)


def test_clip_recomputes_metrics_and_missing_targets_do_not_hide_endpoint_counts():
    y = np.array([.2, .9, np.nan])
    lo, hi = np.array([-.2, .8, -.4]), np.array([.4, 1.4, 1.4])
    raw = ev.interval_metrics(y, lo, hi, .9, 1, bounds=(0, 1))
    clipped = ev.interval_metrics(y, np.clip(lo, 0, 1), np.clip(hi, 0, 1), .9, 1, bounds=(0, 1))
    assert clipped['mpiw'] < raw['mpiw']
    assert raw['n_intervals'] == 3 and raw['n'] == 2
    assert clipped['physical_violation_rate'] == 0


def test_depth_block_resampling_never_crosses_segments():
    meta = pd.DataFrame(dict(wellid=['a']*6+['b']*4, segment=[1]*3+[2]*3+[3]*4, depth=[0, 1, 2, 20, 21, 22, 0, 1, 2, 3]))
    blocks = ev.depth_blocks(meta, 2)
    assert sorted(np.concatenate(blocks).tolist()) == list(range(10))
    assert all(meta.iloc[b].wellid.nunique() == meta.iloc[b].segment.nunique() == 1 for b in blocks)
    result = ev.ranking_metrics(np.arange(10.), np.arange(10.), meta, threshold=7, block_length=2, repeats=30, seed=3)
    assert result['spearman'] == pytest.approx(1)
    assert result['top20_mae'] == 8.5
    assert result['top20_capture'] == pytest.approx(2/3)
    assert result['ci_unit'] == 'contiguous_depth_block'
    assert result['top20_random_repeats']==30
    assert result['top20_random_mae_ci_low']<=result['top20_random_mae']<=result['top20_random_mae_ci_high']
    assert result['top20_random_capture_ci_low']<=result['top20_random_capture']<=result['top20_random_capture_ci_high']


def test_acquisition_budgets_are_unique_units_not_windows():
    units = ['a:1', 'a:1', 'a:2', 'b:1', 'b:2']
    chosen = ac.select_units(units, selected=['a:1'], count=2, strategy='uncertainty', scores=[1, 100, 3, 8, 6], seed=1)
    assert chosen == ['b:1', 'b:2']
    random = ac.select_units(units, selected=['a:1'], count=9, strategy='random', seed=1)
    assert len(random) == len(set(random)) == 3
    assert 'a:1' not in random


def test_label_savings_negative_and_unreached_no_extrapolation():
    result = ac.label_savings([100, 200, 500], [2, .9, .6], [2, 1.2, .8], 1.)
    assert result['saving_percent'] == -150
    assert ac.label_savings([100, 200], [2, .9], [2, 1.1], 1.)['status'] == 'method_not_reached'
    assert ac.label_savings([100, 200], [2, 1.1], [2, .9], 1.)['status'] == 'reference_not_reached'


def test_consistency_flag_comparison_uses_same_budget_and_fixed_rule():
    diagnostic=ev.consistency_diagnostics(
        error=np.array([1.,2.,8.,9.]),uncertainty=np.array([4.,3.,2.,1.]),
        point=np.array([0.,0.,10.,10.]),lower=np.full(4,-1.),upper=np.ones(4),
        threshold=7.,flag_weight=2.,budgets=(.5,),width_edges=[0,3])
    assert diagnostic['summary']['disagreement_fraction']==.5
    assert diagnostic['summary']['disagreement_mae']==8.5
    assert diagnostic['capture'][0]['uncertainty_capture']==0
    assert diagnostic['capture'][0]['combined_capture']==1
    assert diagnostic['capture'][0]['n_review']==2
    assert diagnostic['width_strata'][0]['n_consistent']==2
    assert diagnostic['width_strata'][0]['n_disagreement']==2


def test_flag_rule_fit_receives_validation_only_and_ties_choose_no_flag():
    fitted=ev.fit_flag_rule([1,2,8,9],[4,3,2,1],[False,False,True,True],threshold=7,budget=.5)
    assert fitted['flag_weight']>0
    tied=ev.fit_flag_rule([1,2,3,4],[1,2,3,4],[False]*4,threshold=3,budget=.5)
    assert tied['flag_weight']==0
