"""报告不能把某景/某块已完成的记录当成全测试结果。"""
import csv
import json

from svm_pipeline.report import _find_metrics, _find_confusion


def test_partial_tile_metrics_never_become_global(tmp_path):
    tile=tmp_path/'test'/'tiles'/'2_12'
    tile.mkdir(parents=True)
    (tile/'SVM-4_metrics.json').write_text(json.dumps({'per_class':[{'f1':1.0}]}),encoding='utf-8')
    with (tile/'SVM-4_confusion.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['true/predicted']+list(range(6)))
        for i in range(6):
            writer.writerow([i]+[int(i==j) for j in range(6)])
    assert _find_metrics(tmp_path,'SVM-4',[])=={}
    assert _find_confusion(tmp_path,'SVM-4') is None


def test_aggregate_metrics_require_exact_feature_identity(tmp_path):
    folder=tmp_path/'test';folder.mkdir()
    (folder/'SVM-3_metrics.json').write_text(json.dumps({'per_class':[{'f1':1.0}]}),encoding='utf-8')
    assert _find_metrics(tmp_path,'SVM-4',[])=={}
    expected={'per_class':[{'f1':0.4}]}
    (folder/'SVM-4_metrics.json').write_text(json.dumps(expected),encoding='utf-8')
    assert _find_metrics(tmp_path,'SVM-4',[])==expected
