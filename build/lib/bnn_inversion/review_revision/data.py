"""Source adapters and depth windows with no label-dependent reservoir filter."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class Bundle:
    frame: pd.DataFrame
    features: tuple[str,...]
    targets: tuple[str,...]


def load_bundle(dataset, root, well_map=None):
    root=Path(root)
    common=('GR','CAL','SP','AC','CNL','DEN','RT')
    if dataset=='field':
        f=pd.read_csv(root/'区块4(筛选).csv',na_values=[-9999,-999.25]).rename(columns={'POR':'PHIF','DEPTH':'depth'})
        if well_map is None:
            raise ValueError('field requires verified integer well map')
        m=pd.read_csv(well_map)[['WELLNUM','wellid']]
        if m.WELLNUM.duplicated().any() or m.wellid.duplicated().any():
            raise ValueError('well map must be bijective')
        f=f.merge(m,on='WELLNUM',how='left',validate='many_to_one')
        features,targets=common,('PHIF','SW','PERM')
        for c in ('PHIF','SW'): f[c]=f[c]/100
        f['PERM']=np.log10(f.PERM.where(f.PERM>0))
    elif dataset=='spwla':
        f=pd.read_csv(root/'train.csv',na_values=[-9999,-999.25]).rename(columns={'DEPTH':'depth','WELLNUM':'wellid'})
        features=('CALI','DEN','GR','NEU','RDEP','RMED'); targets=('PHIF','SW','VSH')
    elif dataset=='forward':
        paths=sorted((root/'forward_dataset').glob('*.csv'))
        if not paths: raise ValueError('no forward source files')
        f=pd.concat([pd.read_csv(p).assign(wellid=p.stem) for p in paths],ignore_index=True)
        f=f.rename(columns={'#DEPTH':'depth','POR':'PHIF','Sw':'SW','Vsh':'VSH'})
        features,targets=common,('PHIF','SW','VSH')
        for c in targets: f[c]=f[c]/100
    else:
        raise ValueError(f'unknown dataset {dataset}')
    if f.wellid.isna().any(): raise ValueError('unmapped well ID')
    f['wellid']=f.wellid.astype(str)
    f['row_id']=np.arange(len(f))
    for c in (*features,*targets,'depth'):
        f[c]=pd.to_numeric(f[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    for c in set(targets)&{'PHIF','SW','VSH'}: f[c]=f[c].where(f[c].between(0,1))
    for c in set(features)&{'RT','RDEP','RMED'}: f[c]=np.log10(f[c].where(f[c]>0))
    return Bundle(f,features,targets)


def make_windows(bundle, window_size=15, max_gap=1.0):
    if window_size<1 or window_size%2!=1 or max_gap<=0:
        raise ValueError('positive odd window and positive max_gap required')
    f=bundle.frame.copy()
    if 'row_id' not in f: f['row_id']=np.arange(len(f))
    keys=['wellid','depth']
    duplicates=f[f.duplicated(keys,keep=False)]
    if len(duplicates):
        columns=[*bundle.features,*bundle.targets]
        variation=duplicates.groupby(keys)[columns].nunique(dropna=False)
        if (variation>1).any().any(): raise ValueError('conflicting duplicate well/depth records')
        f=f.drop_duplicates(keys)
    f=f.dropna(subset=['depth']).sort_values(keys,kind='stable').reset_index(drop=True)
    new=f.wellid.ne(f.wellid.shift()) | f.depth.diff().gt(max_gap) | f.depth.diff().le(0)
    f['segment']=new.cumsum()
    indices=[]
    for _,part in f.groupby('segment',sort=False):
        if len(part)<window_size: continue
        p=part.index.to_numpy()
        indices.append(np.lib.stride_tricks.sliding_window_view(p,window_size))
    if not indices: raise ValueError('no depth-contiguous windows')
    idx=np.concatenate(indices); centers=idx[:,window_size//2]
    x=f[list(bundle.features)].to_numpy(dtype=np.float32)[idx]
    y=f[list(bundle.targets)].to_numpy(dtype=np.float64)[centers]
    meta=f.iloc[centers][['wellid','depth','row_id','segment']].reset_index(drop=True)
    return x,y,meta


class FeatureScaler:
    def fit(self,x):
        flat=np.asarray(x,dtype=float).reshape(-1,x.shape[-1])
        if not len(flat) or (~np.isfinite(flat)).all(axis=0).any():
            raise ValueError('training feature has no observed values')
        flat=np.where(np.isfinite(flat),flat,np.nan)
        self.median=np.nanmedian(flat,axis=0)
        self.low,self.high=np.nanquantile(flat,[.01,.99],axis=0)
        q25,q75=np.nanquantile(flat,[.25,.75],axis=0)
        self.scale=np.where(q75-q25>1e-12,q75-q25,1.)
        return self

    def transform(self,x):
        a=np.asarray(x,dtype=np.float32)
        a=np.where(np.isfinite(a),a,self.median)
        return ((np.clip(a,self.low,self.high)-self.median)/self.scale).astype(np.float32)

    def to_dict(self):
        return {key:getattr(self,key).tolist() for key in ('median','low','high','scale')}
