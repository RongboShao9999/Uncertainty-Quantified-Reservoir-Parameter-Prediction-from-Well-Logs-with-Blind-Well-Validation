"""Explicit preparation/run/smoke commands; source tables are read-only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import RunStore,file_hash,digest
from .data import Bundle,load_bundle
from .workflow import prepare_bundle,load_prepared,synthetic_bundle,source_identity


def _prepare(args):
    if args.dataset == 'field' and not getattr(args, 'well_map', None):
        raise ValueError('field preparation requires --well-map')
    if getattr(args, 'geology_mode', 'all') != 'all' and not getattr(args, 'geology_counts', None):
        raise ValueError('geological preparation requires --geology-counts')
    if args.dataset=='synthetic':
        source=synthetic_bundle()
        Path(args.output).mkdir(parents=True,exist_ok=True)
        path=Path(args.output)/'synthetic_source.csv'
        source.frame.to_csv(path,index=False)
        # Read the generated raw file back through the same Bundle contract.
        bundle=Bundle(pd.read_csv(path),source.features,source.targets)
        identity=dict(dataset='synthetic',synthetic=True,files={str(path.resolve()):file_hash(path)})
    else:
        bundle=load_bundle(args.dataset,args.data_root,args.well_map)
        identity=source_identity(args.dataset,args.data_root,args.well_map)
    groups=None
    geology=getattr(args,'geology_mode','all')
    if geology!='all':
        if args.dataset!='field': raise ValueError('geological metadata available only for field data')
        from .field_validation import geology_groups
        counts=pd.read_csv(args.geology_counts)
        groups,composition=geology_groups(counts)
        bundle.frame=bundle.frame[bundle.frame.wellid.isin(groups)].copy()
        identity.update(geology_mode=geology,geology_counts_sha256=file_hash(args.geology_counts))
        Path(args.output).mkdir(parents=True,exist_ok=True)
        composition.to_csv(Path(args.output)/'geological_composition.csv')
        if geology=='random': groups=None
    result=prepare_bundle(bundle,args.output,window_size=args.window_size,max_gap=args.max_gap,identity=identity,groups=groups)
    print(json.dumps(dict(stage='prepared',dataset=args.dataset,n_centers=result['n_centers'],
                          n_wells=result['n_wells'],unpredictable_wells=result['unpredictable_wells']),ensure_ascii=False),flush=True)


def _run(prepared,output,config,fold_ids=None):
    from .runner import run_fold
    x,y,metadata,targets,manifest=load_prepared(prepared)
    identity=dict(prepared_identity=file_hash(Path(prepared)/'identity.json'),sources=manifest['source'])
    root=Path(output); root.mkdir(parents=True,exist_ok=True)
    RunStore(root,dict(source=identity,config=config)).write_json('matrix_manifest.json',dict(
        config=config,expected_folds=[r['fold'] for r in manifest['folds']],prepared=str(Path(prepared).resolve()),
        status='not_yet_complete',synthetic=manifest['source'].get('synthetic',False)))
    for roles in manifest['folds']:
        if fold_ids is not None and roles['fold'] not in fold_ids: continue
        print(json.dumps(dict(stage='fold_started',fold=roles['fold'],smoke=config.get('smoke',False))),flush=True)
        run_fold(x,y,metadata,targets,roles,root/f"fold_{roles['fold']}",config=config,source_identity=identity)
        print(json.dumps(dict(stage='fold_finished',fold=roles['fold'])),flush=True)
    print(json.dumps(dict(stage='requested_folds_finished',summary='not automatically declared complete')),flush=True)


def _active_run(prepared,output,config,fold_ids=None):
    from .active import _resolved_config,run_active_fold
    x,y,metadata,targets,manifest=load_prepared(prepared)
    config=_resolved_config(config)
    source=dict(prepared_identity=file_hash(Path(prepared)/'identity.json'),sources=manifest['source'])
    expected_folds=[int(row['fold']) for row in manifest['folds']]
    root=Path(output); root.mkdir(parents=True,exist_ok=True)
    matrix_identity=dict(matrix_kind='active_learning',source=source,config=config,
                         expected_folds=expected_folds,prepared=str(Path(prepared).resolve()),
                         synthetic=manifest['source'].get('synthetic',False))
    RunStore(root,matrix_identity).write_json('matrix_manifest.json',dict(
        **matrix_identity,status='not_yet_complete'))
    for roles in manifest['folds']:
        if fold_ids is not None and roles['fold'] not in fold_ids: continue
        print(json.dumps(dict(stage='active_fold_started',fold=roles['fold'],
                              smoke=config.get('run_label')=='smoke')),flush=True)
        run_active_fold(x,y,metadata,targets,roles,root/f"fold_{roles['fold']}",
                        config=config,source_identity=source)
        print(json.dumps(dict(stage='active_fold_finished',fold=roles['fold'])),flush=True)
    print(json.dumps(dict(stage='requested_active_folds_finished',
                          summary='not automatically declared complete')),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('prepare')
    prepare.add_argument('--dataset',choices=['synthetic','field','spwla','forward'],required=True)
    prepare.add_argument('--data-root',default='dataset')
    prepare.add_argument('--well-map')
    prepare.add_argument('--output',required=True)
    prepare.add_argument('--window-size',type=int,default=15)
    prepare.add_argument('--max-gap',type=float,default=1.)
    prepare.add_argument('--geology-mode',choices=['all','random','grouped'],default='all')
    prepare.add_argument('--geology-counts')
    run=commands.add_parser('run')
    run.add_argument('--prepared',required=True); run.add_argument('--output',required=True)
    run.add_argument('--config',required=True); run.add_argument('--folds',type=int,nargs='+')
    smoke=commands.add_parser('smoke')
    smoke.add_argument('--output',required=True)
    smoke.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    summary=commands.add_parser('summarize')
    summary.add_argument('--runs',required=True)
    active_run=commands.add_parser('active-run')
    active_run.add_argument('--prepared',required=True); active_run.add_argument('--output',required=True)
    active_run.add_argument('--config',required=True); active_run.add_argument('--folds',type=int,nargs='+')
    active_smoke=commands.add_parser('active-smoke')
    active_smoke.add_argument('--output',required=True)
    active_smoke.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    active_summary=commands.add_parser('active-summarize')
    active_summary.add_argument('--runs',required=True)
    args=parser.parse_args(argv)
    if args.command=='prepare': _prepare(args)
    elif args.command=='run':
        config=json.loads(Path(args.config).read_text(encoding='utf-8'))
        _run(args.prepared,args.output,config,args.folds)
    elif args.command=='summarize':
        from .reporting import summarize_matrix
        print(json.dumps(summarize_matrix(args.runs)),flush=True)
    elif args.command=='active-run':
        config=json.loads(Path(args.config).read_text(encoding='utf-8'))
        _active_run(args.prepared,args.output,config,args.folds)
    elif args.command=='active-summarize':
        from .active_reporting import summarize_active_matrix
        print(json.dumps(summarize_active_matrix(args.runs)),flush=True)
    elif args.command=='active-smoke':
        root=Path(args.output)
        prepared=root/'prepared'
        _prepare(argparse.Namespace(dataset='synthetic',output=prepared,window_size=3,max_gap=1.))
        config=dict(run_label='smoke',initial_budget=12,budgets=[12,15,20],seeds=[0],
                    strategies=['random','mixed','diversity'],tuning_seeds=[0],candidate_count=1,
                    epochs=1,patience=1,samples=5,validation_limit=100,device=args.device,
                    split_seed=20261111)
        _active_run(prepared,root/'runs',config)
    else:
        root=Path(args.output)
        prepared=root/'prepared'
        _prepare(argparse.Namespace(dataset='synthetic',output=prepared,window_size=3,max_gap=1.))
        config=dict(protocol_version='synthetic_smoke_only',run_label='smoke',smoke=True,
                    methods=['mlp','rf','xgb','lstm','bilstm','mc','bnn','ensemble','cqr'],inputs=['single','window'],
                    seeds=[0],tuning_seeds=[0],candidate_count=1,budget=24,epochs=2,patience=2,device=args.device,
                    samples=5,validation_limit=100,coverages=[.8,.9,.95],split_seed=20261111)
        _run(prepared,root/'runs',config)


if __name__=='__main__': main()
