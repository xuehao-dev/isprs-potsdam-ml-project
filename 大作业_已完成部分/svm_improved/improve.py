"""逐级训练，独立验证选定方案后，仅对选定模型进行全测试。"""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import logging
from pathlib import Path
import numpy as np
from svm_pipeline.data import write_json
from svm_pipeline.sampling import build_samples
from svm_pipeline.training import fit_models
from svm_pipeline import training
from svm_pipeline import prediction
from svm_pipeline.features import extract_features,feature_names
from svm_pipeline.metrics import confusion_from_arrays,metrics_from_confusion
import joblib

HERE=Path(__file__).resolve().parent
os.chdir(HERE)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.FileHandler(HERE/'improvement.log',encoding='utf-8'),logging.StreamHandler()])

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    training.FEATURE_SETS=['SVM-4-original','SVM-4']
    # 验证新增尺度在分块halo裁剪后与整图一致。
    rng=np.random.default_rng(42);image=rng.integers(0,256,(192,192,4),dtype=np.uint8)
    whole=extract_features(image)
    tile=extract_features(image[32:160,32:160],origin=(32,32))
    assert whole.shape[-1]==len(feature_names())==44
    np.testing.assert_allclose(whole[64:128,64:128],tile[32:96,32:96],atol=2e-5)
    results=[];validation_coords=None
    for n in (6000,12000):
        out=HERE/f'run_{n}';config=load(HERE/f'config_{n}.json')
        manifest=load(out/'data/manifest.json');split=load(out/'data/split.json')
        sample=build_samples(HERE.parent,out/'samples',manifest,split,config)
        d=np.load(sample)
        if validation_coords is not None:
            np.testing.assert_array_equal(validation_coords,d['coords_val'])
        validation_coords=d['coords_val'].copy()
        if not (out/'training/summary.json').exists():fit_models(sample,out/'training',config)
        summary=load(out/'training/summary.json')
        # 原模型在同一批新增验证点上重评，仅用于可比的验证对照。
        baseline=joblib.load(HERE.parent/'svm_baseline/outputs/training/SVM-4.joblib')
        baseline_validation=metrics_from_confusion(confusion_from_arrays(d['y_val'],baseline.predict(d['X_val'][:,:26])))
        write_json(out/'baseline_on_shared_validation.json',baseline_validation)
        for r in summary['feature_results']:
            results.append({'n':n,'feature_set':r['feature_set'],'validation_macro_f1':r['validation']['macro_f1'],'validation_miou':r['validation']['miou']})
        d.close()
        write_json(HERE/'validation_comparison.json',{'candidates':results,'test_used_for_selection':False})
    winner=max(results,key=lambda r:(r['validation_macro_f1'],r['validation_miou']))
    write_json(HERE/'selection_before_test.json',winner)
    out=HERE/f"run_{winner['n']}";config=load(HERE/f"config_{winner['n']}.json")
    selected=load(out/'training/summary.json');assert selected['selected_feature']==winner['feature_set']
    prediction.FEATURE_SETS=[winner['feature_set']]
    final=prediction.evaluate_test(HERE.parent,out,load(out/'data/manifest.json'),load(out/'data/split.json'),config)
    previous=load(HERE.parent/'svm_baseline/outputs/test/summary.json')
    write_json(HERE/'final_comparison.json',{'selection':winner,'improved_test':final,'original_test':previous,
                'note':'原测试集已在先前研究中观察过；本次候选仅按训练CV和验证选择，保留原基线，不宣称新增测试集。'})
    logging.info('COMPLETE improved full test and comparison saved')

if __name__=='__main__':main()
