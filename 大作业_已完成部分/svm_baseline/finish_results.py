"""完整测试后，从保存的预测TIFF独立复算指标，再生成局部图和报告。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import share_protocol
from svm_pipeline.data import write_json
from svm_pipeline.details import generate_detail_figures
from svm_pipeline.features import FEATURE_SETS
from svm_pipeline.report import build_report
from svm_pipeline.training import export_model_parameters
from svm_pipeline.label_analysis import inspect_labels


def read_confusion(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.reader(stream))
    return np.array([[int(v) for v in r[1:]] for r in rows[1:]],dtype=np.int64)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='outputs')
    args=parser.parse_args(argv);out=Path(args.out).resolve()
    summary_path=out/'test/summary.json'
    if not summary_path.exists():
        raise SystemExit('完整测试汇总尚不存在，请先完成 run_experiment.py test')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    if {r['feature_set'] for r in summary['rows']}!=set(FEATURE_SETS):
        raise SystemExit('四组完整测试记录不齐全')
    inspect_labels(out/'data')
    checks=[]
    for feature in FEATURE_SETS:
        destination=out/'rechecked_metrics'/feature
        share_protocol.main(['evaluate','--data-dir',str(out/'data'),
                             '--pred-dir',str(out/'test/tiles'),'--pattern','{id}/'+feature+'.tif',
                             '--subset','test','--output-dir',str(destination)])
        original=read_confusion(out/'test'/(feature+'_confusion.csv'))
        reread=read_confusion(destination/'test_confusion.csv')
        if not np.array_equal(original,reread):
            raise AssertionError(feature+' 保存的全幅TIFF与在线累计混淆矩阵不同')
        primary=json.loads((out/'test'/(feature+'_metrics.json')).read_text(encoding='utf-8'))
        disk=json.loads((destination/'test_metrics.json').read_text(encoding='utf-8'))
        if primary!=disk:
            raise AssertionError(feature+' 两条评价路径的指标不一致')
        checks.append({'feature_set':feature,'full_prediction_files_rechecked':len(summary['full_test_images']),
                       'valid_pixels':int(reread.sum()),'confusion_identical':True,'all_metrics_identical':True})
    write_json(out/'test/raster_recheck.json',{'rows':checks,'method':'独立共享评价CLI重新读取全部24幅已保存预测和共同真值，覆盖每组全部有效测试像素'})
    export_model_parameters(out/'training')
    generate_detail_figures(out)
    report=build_report(out,Path(__file__).resolve().parent)
    print('VERIFIED ALL RASTERS; REPORT:',report,flush=True)


if __name__=='__main__':
    main()
