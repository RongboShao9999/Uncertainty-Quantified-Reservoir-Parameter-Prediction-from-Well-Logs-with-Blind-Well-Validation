"""Content-bound runs; partial artifacts never imply completion."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
from importlib.metadata import version, PackageNotFoundError


def _json(value):
    # Nonfinite calibration ranks are encoded explicitly rather than invalid JSON.
    import numpy as np
    def clean(item):
        if isinstance(item, dict): return {str(k):clean(v) for k,v in item.items()}
        if isinstance(item, (list,tuple)): return [clean(v) for v in item]
        if isinstance(item,np.ndarray): return clean(item.tolist())
        if isinstance(item,np.generic): return clean(item.item())
        if isinstance(item,float) and not np.isfinite(item):
            return 'Infinity' if item>0 else ('-Infinity' if item<0 else None)
        if isinstance(item,Path): return str(item)
        return item
    return json.dumps(clean(value),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)


def digest(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path,'rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def code_hash(root):
    root = Path(root)
    return digest({str(p.relative_to(root)):file_hash(p) for p in sorted(root.rglob('*.py'))})


def environment():
    packages = {}
    for name in ('numpy','pandas','scipy','scikit-learn','torch','xgboost','joblib','matplotlib'):
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = None
    import torch
    return dict(python=platform.python_version(),platform=platform.platform(),packages=packages,
                cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


class RunStore:
    def __init__(self,path,identity):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True,exist_ok=True)
        manifest = self.path/'identity.json'
        record = dict(identity=identity,sha256=digest(identity))
        if manifest.exists():
            if json.loads(manifest.read_text(encoding='utf-8')) != json.loads(_json(record)):
                raise ValueError('run identity mismatch; use a new output directory')
        else:
            self.write_json('identity.json',record)

    def target(self,name):
        target = (self.path/name).resolve()
        if not target.is_relative_to(self.path) or target == self.path:
            raise ValueError('artifact outside run directory')
        return target

    def write_json(self,name,value):
        path = self.target(name)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_name(path.name+'.tmp')
        temporary.write_text(_json(value)+'\n',encoding='utf-8')
        os.replace(temporary,path)

    def freeze(self,selection,roles):
        train,cal,test = (set(roles[k]) for k in ('train_wells','calibration_wells','test_wells'))
        if train&cal or train&test or cal&test: raise ValueError('overlapping role scope')
        if not set(selection['fit_wells'])<=train or not set(selection['calibration_wells'])<=cal:
            raise ValueError('selection used forbidden well scope')
        path = self.target('locked_run.json')
        value = dict(selection=selection,roles=roles,selection_sha256=digest(selection))
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8'))!=json.loads(_json(value)):
                raise ValueError('run already frozen with different settings')
            return
        self.write_json('locked_run.json',value)

    def complete(self,expected):
        missing = [name for name in expected if not self.target(name).is_file()]
        if missing: raise ValueError(f'missing required artifacts: {missing}')
        hashes = {name:file_hash(self.target(name)) for name in sorted(set(expected)|{'identity.json'})}
        self.write_json('complete.json',dict(sha256=hashes))

    def is_complete(self,expected):
        path = self.target('complete.json')
        if not path.exists(): return False
        try:
            hashes = json.loads(path.read_text(encoding='utf-8'))['sha256']
            if not set(expected)<=set(hashes): return False
            return all(self.target(name).is_file() and file_hash(self.target(name))==value for name,value in hashes.items())
        except (ValueError,KeyError,OSError): return False
