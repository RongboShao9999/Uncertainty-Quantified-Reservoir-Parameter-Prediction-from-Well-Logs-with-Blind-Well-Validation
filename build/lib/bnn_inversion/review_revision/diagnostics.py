"""Frozen-rule diagnostics, never fitting thresholds on outer predictions."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .evaluation import point_metrics, consistency_diagnostics


def _test_only(cache):
    if not np.all(cache['role']=='test'):
        raise ValueError('diagnostics require outer test predictions')


def _well_masks(cache):
    wells=cache['wellid'].astype(str)
    yield '__pooled__',np.ones(len(wells),dtype=bool)
    for well in sorted(set(wells)):
        yield well,wells==well


def sw_strata(cache):
    """Fixed fraction bins, including out-of-bound labels as separate strata."""
    _test_only(cache)
    targets=list(cache['targets'].astype(str))
    if 'SW' not in targets: return pd.DataFrame()
    j=targets.index('SW'); y,mean=cache['y'][:,j],cache['mean'][:,j]
    bins=[('below_0',y<0),('above_1',y>1)]
    edges=(0.,.2,.5,.8,1.)
    for lo,hi in zip(edges[:-1],edges[1:]):
        closed=hi==1
        bins.append((f'[{lo:g},{hi:g}'+(']' if closed else ')'),
                     (y>=lo)&((y<=hi) if closed else (y<hi))))
    rows=[]
    for well,within in _well_masks(cache):
        for label,mask in bins:
            take=within&mask
            rows.append(dict(target='SW',space='fraction',wellid=well,stratum=label,
                             **point_metrics(y[take],mean[take])))
    return pd.DataFrame(rows)


def consistency_tables(point,uq,rule):
    """Return per-well/pooled groups, capture, width strata and error quantiles."""
    _test_only(point); _test_only(uq)
    if rule.get('status')!='fitted': return (pd.DataFrame(),)*4
    if (rule['point_method'],rule['uq_method'],rule['interval_variant'])!=('bilstm','m5','raw_90'):
        raise ValueError('unsupported frozen consistency rule')
    for key in ('wellid','depth','row_id','targets'):
        if not np.array_equal(point[key],uq[key]):
            raise ValueError(f'point/UQ caches not aligned: {key}')
    if not np.array_equal(point['y'],uq['y'],equal_nan=True):
        raise ValueError('point/UQ labels not aligned')
    summaries,captures,strata,distributions=[],[],[],[]
    for j,target in enumerate(point['targets'].astype(str)):
        fitted=rule['by_target'][target]
        lo,hi=uq['lower_raw_90'][:,j],uq['upper_raw_90'][:,j]
        prediction=point['mean'][:,j]; error=np.abs(point['y'][:,j]-prediction)
        for well,mask in _well_masks(point):
            attrs=dict(target=target,space='log10_mD' if target=='PERM' else 'fraction',wellid=well)
            result=consistency_diagnostics(error[mask],(hi-lo)[mask],prediction[mask],lo[mask],hi[mask],
                threshold=fitted['threshold'],flag_weight=fitted['flag_weight'],
                width_edges=fitted['width_edges'])
            summaries.append(dict(**attrs,**result['summary']))
            captures.extend(dict(**attrs,**row) for row in result['capture'])
            strata.extend(dict(**attrs,**row) for row in result['width_strata'])
            valid=mask&np.isfinite(error)&np.isfinite(prediction)&np.isfinite(lo)&np.isfinite(hi)
            disagreement=(prediction<lo)|(prediction>hi)
            for name,flag in [('consistent',~disagreement),('disagreement',disagreement)]:
                values=error[valid&flag]
                quantiles=np.quantile(values,[.1,.25,.5,.75,.9]) if len(values) else [np.nan]*5
                distributions.append(dict(**attrs,flag=name,n=len(values),
                    **dict(zip(('q10','q25','median','q75','q90'),quantiles))))
    return tuple(pd.DataFrame(rows) for rows in (summaries,captures,strata,distributions))
