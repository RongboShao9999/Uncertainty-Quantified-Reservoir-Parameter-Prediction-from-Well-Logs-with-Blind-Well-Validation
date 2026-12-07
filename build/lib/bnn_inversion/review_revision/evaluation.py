"""Prediction-only evaluation. Selection/calibration callers must enforce well roles.

Pointwise conformal ranks are descriptive here: correlated depths do not imply
exchangeability or a distribution-free guarantee for a new well.
"""
from __future__ import annotations

from statistics import NormalDist
import numpy as np
from scipy.stats import spearmanr,rankdata


def _vectors(*arrays):
    out = [np.asarray(a, dtype=float) for a in arrays]
    if any(a.ndim != 1 or a.shape != out[0].shape for a in out):
        raise ValueError('expected equally shaped one-dimensional arrays')
    return out


def point_metrics(y, mean):
    y, mean = _vectors(y, mean)
    valid = np.isfinite(y) & np.isfinite(mean)
    y, mean = y[valid], mean[valid]
    if not len(y):
        return dict(n=0, bias=np.nan, mae=np.nan, rmse=np.nan, r2=np.nan, r2_reason='no_pairs')
    residual = mean-y
    ss = np.sum((y-y.mean())**2)
    reason = 'fewer_than_two' if len(y)<2 else ('constant_target' if ss == 0 else '')
    return dict(n=len(y), bias=float(residual.mean()), mae=float(np.abs(residual).mean()),
                rmse=float(np.sqrt(np.mean(residual**2))),
                r2=float(1-np.sum(residual**2)/ss) if not reason else np.nan, r2_reason=reason)


def interval_metrics(y, lower, upper, coverage, normalization_range, bounds=None):
    y, lower, upper = _vectors(y, lower, upper)
    if not 0<coverage<1: raise ValueError('coverage must be in (0,1)')
    usable = ~np.isnan(lower) & ~np.isnan(upper)
    if np.any(lower[usable]>upper[usable]): raise ValueError('crossed interval')
    valid = usable & np.isfinite(y)
    n = int(valid.sum())
    lo, hi, target = lower[valid], upper[valid], y[valid]
    width = hi-lo
    score = width + 2/(1-coverage)*(np.maximum(lo-target, 0)+np.maximum(target-hi, 0))
    mpiw = float(width.mean()) if n else np.nan
    out = dict(n=n, n_intervals=int(usable.sum()), picp=float(((target>=lo)&(target<=hi)).mean()) if n else np.nan,
               mpiw=mpiw, nmpiw=mpiw/normalization_range if normalization_range>0 else np.nan,
               interval_score=float(score.mean()) if n else np.nan, normalization_range=float(normalization_range),
               physical_violation_rate=np.nan)
    if bounds is not None and usable.any():
        out['physical_violation_rate'] = float(((lower[usable]<bounds[0])|(upper[usable]>bounds[1])).mean())
    return out


def fuse(mc, bnn, weight=.5, ablation='full'):
    if ablation not in ('full','simple','no_epistemic','no_aleatoric','mean_epistemic'):
        raise ValueError('unknown fusion ablation')
    weight = np.asarray(weight, dtype=float)
    if not np.isfinite(weight).all() or np.any((weight<0)|(weight>1)):
        raise ValueError('weight outside [0,1]')
    for key in ('mean','epistemic','aleatoric'):
        if np.shape(mc[key]) != np.shape(bnn[key]): raise ValueError('fusion shape mismatch')
        if not np.isfinite(mc[key]).all() or not np.isfinite(bnn[key]).all(): raise ValueError('nonfinite fusion input')
        if key!='mean' and (np.any(mc[key]<0) or np.any(bnn[key]<0)): raise ValueError('negative variance')
    epi = np.maximum(mc['epistemic'], bnn['epistemic'])
    ale = weight*mc['aleatoric']+(1-weight)*bnn['aleatoric']
    if ablation in ('simple','mean_epistemic'): epi = .5*(mc['epistemic']+bnn['epistemic'])
    if ablation == 'simple': ale = .5*(mc['aleatoric']+bnn['aleatoric'])
    if ablation == 'no_epistemic': epi = np.zeros_like(epi)
    if ablation == 'no_aleatoric': ale = np.zeros_like(ale)
    return dict(mean=.5*(mc['mean']+bnn['mean']), epistemic=epi, aleatoric=ale)


def conformal_quantile(scores, coverage):
    if not 0<coverage<1: raise ValueError('coverage must be in (0,1)')
    scores = np.asarray(scores, dtype=float).ravel()
    scores = scores[~np.isnan(scores)]
    if not len(scores): raise ValueError('empty calibration target')
    rank = int(np.ceil((len(scores)+1)*coverage))
    return float(np.sort(scores)[rank-1]) if rank<=len(scores) else np.inf


def _sigma(pred):
    variance = np.asarray(pred['epistemic'])+np.asarray(pred['aleatoric'])
    if not np.isfinite(variance).all() or (variance<0).any(): raise ValueError('invalid variance')
    return np.sqrt(np.maximum(variance, 1e-12))


def fit_calibration(y, pred, coverage):
    y = np.asarray(y, dtype=float)
    if y.ndim!=2 or y.shape!=np.shape(pred['mean']): raise ValueError('calibration shape mismatch')
    key = str(round(100*coverage))
    if 'lower_'+key in pred:
        lo, hi = intervals(pred, coverage)
        scores = np.maximum(lo-y, y-hi)
        kind = 'cqr_additive'
    else:
        scores = np.abs(y-pred['mean'])/_sigma(pred)
        kind = 'standardized_absolute_residual'
    scores = np.where(np.isfinite(y), scores, np.nan)
    return dict(kind=kind, coverage=coverage, n=np.sum(~np.isnan(scores),axis=0).tolist(),
                values=[conformal_quantile(scores[:,j],coverage) for j in range(y.shape[1])])


def intervals(pred, coverage, calibration=None, bounds=None):
    if not 0<coverage<1: raise ValueError('coverage must be in (0,1)')
    key = str(round(100*coverage))
    cqr = 'lower_'+key in pred
    if calibration is not None:
        expected = 'cqr_additive' if cqr else 'standardized_absolute_residual'
        if calibration['coverage']!=coverage or calibration['kind']!=expected: raise ValueError('calibration mismatch')
        q = np.asarray(calibration['values'])
    if cqr:
        lo, hi = np.asarray(pred['lower_'+key]), np.asarray(pred['upper_'+key])
        if np.any(lo>hi): raise ValueError('crossed quantile interval')
        if calibration is not None:
            # Negative CQR scores can shrink intervals. Collapse empty intervals
            # at the original midpoint (recorded policy, never swap endpoints).
            center = .5*(lo+hi)
            lo, hi = np.minimum(lo-q,center), np.maximum(hi+q,center)
    else:
        q = q if calibration is not None else NormalDist().inv_cdf(.5+coverage/2)
        radius = q*_sigma(pred)
        lo, hi = pred['mean']-radius, pred['mean']+radius
    if bounds is not None: lo, hi = np.clip(lo,*bounds), np.clip(hi,*bounds)
    return lo, hi


def depth_blocks(metadata, block_length):
    if block_length<1: raise ValueError('positive block length required')
    work = metadata.reset_index(drop=True)
    blocks = []
    for _, group in work.groupby(['wellid','segment'], sort=False):
        indices = group.sort_values('depth',kind='stable').index.to_numpy()
        blocks.extend(indices[i:i+block_length] for i in range(0,len(indices),block_length))
    return blocks


def _rho(error, score):
    if len(error)<3 or np.ptp(error)==0 or np.ptp(score)==0: return np.nan
    return float(spearmanr(error,score).statistic)


def ranking_metrics(error, uncertainty, metadata, *, threshold, block_length=15, repeats=500, seed=0):
    error, uncertainty = _vectors(error, uncertainty)
    if len(metadata)!=len(error): raise ValueError('metadata length mismatch')
    valid = np.isfinite(error)&np.isfinite(uncertainty)
    err, score = error[valid], uncertainty[valid]
    # Form blocks before filtering missing labels, so missing intervals do not
    # become falsely adjacent in the bootstrap.
    blocks = [b[valid[b]] for b in depth_blocks(metadata,block_length)]
    blocks = [b for b in blocks if len(b)]
    rng = np.random.default_rng(seed)
    rhos = []
    if len(blocks)>1:
        for _ in range(repeats):
            idx = np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
            rho = _rho(error[idx],uncertainty[idx])
            if np.isfinite(rho): rhos.append(rho)
    out = dict(n=len(err), spearman=_rho(err,score), ci_low=np.quantile(rhos,.025) if rhos else np.nan,
               ci_high=np.quantile(rhos,.975) if rhos else np.nan, ci_unit='contiguous_depth_block',
               ci_repeats=repeats, ci_valid_repeats=len(rhos), ci_seed=seed, block_length=block_length,
               error_threshold=threshold)
    order = np.argsort(-score,kind='stable')
    high = err>=threshold
    for percent in (10,20):
        k = int(np.ceil(len(err)*percent/100))
        chosen = order[:k]
        prefix = f'top{percent}'
        out[prefix+'_mae'] = float(err[chosen].mean()) if k else np.nan
        out[prefix+'_error_enrichment'] = out[prefix+'_mae']/err.mean() if k and err.mean()>0 else np.nan
        out[prefix+'_capture'] = float(high[chosen].sum()/high.sum()) if high.sum() else np.nan
        out[prefix+'_high_error_enrichment'] = float(high[chosen].mean()/high.mean()) if k and high.any() else np.nan
        out[prefix+'_random_mae'] = float(err.mean()) if k else np.nan
        out[prefix+'_random_capture'] = k/len(err) if k and high.any() else np.nan
        out[prefix+'_random_repeats']=repeats
        if k and repeats>0:
            random_rng=np.random.default_rng(seed+104729+percent)
            draws=np.array([random_rng.choice(len(err),size=k,replace=False) for _ in range(repeats)])
            sample_mae=err[draws].mean(axis=1)
            out[prefix+'_random_mae_ci_low'],out[prefix+'_random_mae_ci_high']=map(float,np.quantile(sample_mae,[.025,.975]))
            if high.any():
                sample_capture=high[draws].sum(axis=1)/high.sum()
                out[prefix+'_random_capture_ci_low'],out[prefix+'_random_capture_ci_high']=map(float,np.quantile(sample_capture,[.025,.975]))
            else:
                out[prefix+'_random_capture_ci_low']=out[prefix+'_random_capture_ci_high']=np.nan
        else:
            for suffix in ('mae_ci_low','mae_ci_high','capture_ci_low','capture_ci_high'):
                out[prefix+'_random_'+suffix]=np.nan
    return out


def _priority(uncertainty,disagreement,weight):
    return rankdata(uncertainty,method='average')/max(1,len(uncertainty))+weight*np.asarray(disagreement,dtype=float)


def fit_flag_rule(error,uncertainty,disagreement,*,threshold,budget=.2,weights=(0,.25,.5,1,2)):
    """Internal-validation-only rule selection; caller records the well scope."""
    error,uncertainty,flag=_vectors(error,uncertainty,disagreement)
    valid=np.isfinite(error)&np.isfinite(uncertainty)&np.isfinite(flag)
    error,uncertainty,flag=error[valid],uncertainty[valid],flag[valid].astype(bool)
    if not len(error): raise ValueError('empty validation diagnostics')
    if not 0<budget<=1: raise ValueError('invalid review budget')
    high=error>=threshold; k=int(np.ceil(len(error)*budget))
    scans=[]
    for weight in sorted(weights):
        chosen=np.argsort(-_priority(uncertainty,flag,weight),kind='stable')[:k]
        scans.append(dict(flag_weight=float(weight),capture=float(high[chosen].sum()/high.sum()) if high.any() else 0.))
    best=max(scans,key=lambda s:s['capture'])
    return dict(**best,threshold=float(threshold),review_fraction=budget,scan=scans)


def consistency_diagnostics(error,uncertainty,point,lower,upper,*,threshold,flag_weight,budgets=(.1,.2),width_edges):
    error,uncertainty,point,lower,upper=_vectors(error,uncertainty,point,lower,upper)
    valid=np.isfinite(error)&np.isfinite(uncertainty)&np.isfinite(point)&np.isfinite(lower)&np.isfinite(upper)
    error,uncertainty,point,lower,upper=(v[valid] for v in (error,uncertainty,point,lower,upper))
    if np.any(lower>upper): raise ValueError('crossed interval')
    width=upper-lower; disagreement=(point<lower)|(point>upper); high=error>=threshold
    summary=dict(n=len(error),disagreement_fraction=float(disagreement.mean()) if len(error) else np.nan,
                 consistent_fraction=float((~disagreement).mean()) if len(error) else np.nan,
                 flag_weight=flag_weight,error_threshold=threshold)
    for name,mask in [('consistent',~disagreement),('disagreement',disagreement)]:
        summary[name+'_n']=int(mask.sum())
        summary[name+'_mae']=float(error[mask].mean()) if mask.any() else np.nan
        summary[name+'_high_error_rate']=float(high[mask].mean()) if mask.any() else np.nan
    capture=[]
    for fraction in budgets:
        if not 0<fraction<=1: raise ValueError('invalid review budget')
        k=int(np.ceil(len(error)*fraction)); record=dict(review_fraction=fraction,n_review=k)
        for name,scores in [('uncertainty',uncertainty),('combined',_priority(uncertainty,disagreement,flag_weight))]:
            chosen=np.argsort(-scores,kind='stable')[:k]
            record[name+'_capture']=float(high[chosen].sum()/high.sum()) if high.any() else np.nan
            record[name+'_mae']=float(error[chosen].mean()) if k else np.nan
        record['capture_increment']=record['combined_capture']-record['uncertainty_capture']
        capture.append(record)
    edges=np.asarray(width_edges,dtype=float)
    if len(edges)<2 or np.any(np.diff(edges)<=0): raise ValueError('width edges must increase')
    strata=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        within=(width>=lo)&((width<=hi) if hi==edges[-1] else (width<hi))
        record=dict(width_low=lo,width_high=hi)
        for name,flag in [('consistent',~disagreement),('disagreement',disagreement)]:
            mask=within&flag
            record['n_'+name]=int(mask.sum())
            record[name+'_mae']=float(error[mask].mean()) if mask.any() else np.nan
            record[name+'_high_error_rate']=float(high[mask].mean()) if mask.any() else np.nan
        strata.append(record)
    return dict(summary=summary,capture=capture,width_strata=strata)
