"""运行入口。示例：python run_experiment.py all --root .. --out outputs。"""
import argparse
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')

import psutil
from svm_pipeline.data import audit,make_split,write_json
from svm_pipeline.settings import DEFAULT_CONFIG


def main():
    p=argparse.ArgumentParser(description='Potsdam 六分类 sklearn.SVC 实验')
    p.add_argument('stage',choices=['audit','inspect','labels','sample','train','test','finish','report','all'])
    p.add_argument('--root',default='..');p.add_argument('--out',default='outputs')
    p.add_argument('--config',default='configs/cpu.json');p.add_argument('--split',default=None)
    args=p.parse_args();out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(out/'experiment.log',encoding='utf-8'),logging.StreamHandler()])
    logging.getLogger('rasterio').setLevel(logging.ERROR)
    config_path=Path(args.config)
    if not config_path.exists() and args.config=='configs/cpu.json':
        write_json(config_path,DEFAULT_CONFIG)
    config=json.loads(config_path.read_text(encoding='utf-8'))
    if config['block']%32 or config['halo']%32 or config['halo']<32:
        raise ValueError('分块边长与halo须为32倍数，halo至少32以保证GLCM跨块一致')
    versions={n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn','rasterio','affine','pandas','matplotlib','joblib','psutil','pytest','tifffile','threadpoolctl']}
    write_json(out/'environment.json',{'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
        'versions':versions,'cpu_logical':psutil.cpu_count(),'cpu_physical':psutil.cpu_count(logical=False),
        'memory_total':psutil.virtual_memory().total,'memory_available_at_start':psutil.virtual_memory().available,
        'disk':dict(psutil.disk_usage(str(out))._asdict()),'config':config,'argv':sys.argv})
    stages=['audit','inspect','labels','sample','train','test','finish'] if args.stage=='all' else [args.stage]
    t=time.perf_counter()
    for stage in stages:
        logging.info('STAGE %s',stage)
        if stage=='audit':
            m=audit(args.root,out/'data',config.get('exclude_ids'));make_split(m,out/'data',args.split)
        elif stage=='inspect':
            from svm_pipeline.label_analysis import inspect_labels
            inspect_labels(out/'data')
        elif stage=='labels':
            import share_protocol
            share_protocol.main(['export-labels','--data-dir',str(out/'data')])
        elif stage=='finish':
            import finish_results
            finish_results.main(['--out',str(out)])
        elif stage=='report':
            from svm_pipeline.report import build_report
            build_report(out,Path(__file__).parent)
        else:
            manifest=json.loads((out/'data/manifest.json').read_text(encoding='utf-8'))
            split=json.loads((out/'data/split.json').read_text(encoding='utf-8'))
            if stage=='sample':
                from svm_pipeline.sampling import build_samples
                build_samples(args.root,out/'samples',manifest,split,config)
            elif stage=='train':
                from svm_pipeline.training import fit_models
                fit_models(out/'samples/samples.npz',out/'training',config)
            elif stage=='test':
                from svm_pipeline.prediction import evaluate_test
                evaluate_test(args.root,out,manifest,split,config)
    logging.info('DONE stage=%s elapsed=%.1fs',args.stage,time.perf_counter()-t)


if __name__=='__main__':
    main()
