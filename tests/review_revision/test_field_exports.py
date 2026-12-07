import numpy as np
import pandas as pd
import pytest


def test_core_tables_pool_unique_outer_wells_not_fold_macro_and_keep_sensitivities():
    from bnn_inversion.review_revision.field_exports import core_tables
    core=pd.DataFrame(dict(wellid=['a','b','b','z'],sample_id=['1','2','3','4'],
                           top=[1.,1.2,2.,1.],bottom=[1.,1.2,2.,1.],PHIF=[.2,.3,.4,.5]))
    caches=[]
    for well,depth,y,mean in [('a',[1.],[.1],[.2]),('b',[1.,2.],[.3,.4],[.4,.6])]:
        caches.append(dict(wellid=np.array([well]*len(depth)),depth=np.array(depth),role=np.array(['test']*len(depth)),
                           targets=np.array(['PHIF']),y=np.array(y)[:,None],mean=np.array(mean)[:,None]))
    pairs,excluded,metrics=core_tables(core,caches)
    main=metrics[(metrics.tolerance==.25)&(metrics.wellid=='__pooled__')]
    assert set(metrics.tolerance)=={.125,.25,.5}
    assert set(main.n)=={3}
    assert main.loc[main.comparator=='model','mae'].iloc[0]==pytest.approx(.1)
    assert set(excluded.reason)=={'outside_tolerance','no_test_well'}
    assert len(pairs[pairs.tolerance==.25])==3
    with pytest.raises(ValueError,match='duplicate'):
        core_tables(core,caches+caches[:1])


def test_core_export_rejects_partial_matrix_before_reading_core(tmp_path):
    import json
    from bnn_inversion.review_revision.field_exports import export_core
    (tmp_path/'matrix_manifest.json').write_text(json.dumps(dict(config={},expected_folds=[0])))
    with pytest.raises(ValueError,match='incomplete'):
        export_core(tmp_path,tmp_path/'missing.csv',tmp_path/'core_summary')
