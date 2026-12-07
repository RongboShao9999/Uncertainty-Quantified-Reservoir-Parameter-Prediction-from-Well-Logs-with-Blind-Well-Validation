import numpy as np
import pytest


def cache():
    return dict(role=np.array(['test']*4), wellid=np.array(['a','a','b','b']),
                depth=np.array([1.,2.,1.,2.]), row_id=np.arange(4), targets=np.array(['SW']),
                y=np.array([[0.],[.2],[.8],[1.]]), mean=np.array([[.1],[.1],[.5],[.9]]))


def test_sw_bins_include_endpoints_without_double_counting_and_keep_wells():
    from bnn_inversion.review_revision.diagnostics import sw_strata
    rows=sw_strata(cache())
    pooled=rows[rows.wellid=='__pooled__']
    assert pooled.n.sum()==4
    assert pooled.loc[pooled.stratum=='[0,0.2)', 'n'].iloc[0]==1
    assert pooled.loc[pooled.stratum=='[0.8,1]', 'n'].iloc[0]==2
    assert set(pooled.stratum)=={'below_0','above_1','[0,0.2)','[0.2,0.5)','[0.5,0.8)','[0.8,1]'}
    assert set(rows.wellid)=={'a','b','__pooled__'}


def test_consistency_uses_bilstm_errors_and_locked_rule_and_checks_alignment():
    from bnn_inversion.review_revision.diagnostics import consistency_tables
    point=cache(); uq=cache()
    uq.update(lower_raw_90=np.array([[0.],[0.],[.6],[.8]]),
              upper_raw_90=np.array([[.2],[.2],[.9],[1.]]))
    rule=dict(status='fitted',point_method='bilstm',uq_method='m5',interval_variant='raw_90',
              by_target={'SW':dict(flag_weight=.5,threshold=.25,width_edges=[0,.25,np.inf])})
    summary,capture,strata,distribution=consistency_tables(point,uq,rule)
    pooled=summary[summary.wellid=='__pooled__'].iloc[0]
    assert pooled.disagreement_fraction==.25
    assert np.isclose(pooled.disagreement_mae,.3)
    assert pooled.flag_weight==.5
    assert set(capture.review_fraction)=={.1,.2}
    assert strata.n_disagreement.sum()==2  # pooled plus per-well
    assert set(distribution.flag)=={'consistent','disagreement'}
    uq['row_id']=uq['row_id'][::-1]
    with pytest.raises(ValueError,match='aligned'):
        consistency_tables(point,uq,rule)


def test_diagnostics_reject_training_predictions():
    from bnn_inversion.review_revision.diagnostics import sw_strata
    item=cache(); item['role'][0]='train'
    with pytest.raises(ValueError,match='outer test'):
        sw_strata(item)
