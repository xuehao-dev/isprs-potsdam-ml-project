"""保留原基线，生成多尺度增强版并比较两个训练预算。"""
import json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
V=ROOT/'improved_v2'
V.mkdir(exist_ok=True)
shutil.copytree(ROOT/'svm_pipeline',V/'svm_pipeline',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for name in ['run_experiment.py','share_protocol.py','finish_results.py','package_results.py','requirements.txt']:
    shutil.copy2(ROOT/name,V/name)
f=V/'svm_pipeline/features.py'
s=f.read_text(encoding='utf-8')
s=s.replace('return list(_ALL_NAMES[:_DIMS[feature_set]])','return list(_ALL_NAMES[:_DIMS[feature_set]]) + ([f"{band}_{size}_{stat}" for size in (15,31,61) for band in ("brightness","NIR","NDVI") for stat in ("mean","std")] if feature_set=="SVM-4" else [])')
needle='        components.append(_glcm_grid(dn[..., :3], glcm_cell, glcm_levels))'
s=s.replace(needle,needle+'''
        contextual=np.stack((spectral[...,:3].mean(axis=2),nir,ndvi),axis=-1)
        for size in (15,31,61):
            mean=uniform_filter(contextual,size=(size,size,1),mode="reflect")
            variance=np.maximum(uniform_filter(contextual*contextual,size=(size,size,1),mode="reflect")-mean*mean,0)
            for channel in range(3):
                components.append(np.stack((mean[...,channel],np.sqrt(variance[...,channel])),axis=-1))
''')
f.write_text(s,encoding='utf-8')
c=json.loads((ROOT/'experiment_config.json').read_text(encoding='utf-8-sig'))
c.update(validation_per_image=10000,jobs=2,prediction_jobs=4,rbf_C=[1,10,100,1000],rbf_gamma=['scale',0.001,0.01,0.1],rationale='Multiscale candidate; shared original split; validation-only selection')
results=[]
for n in (6000,12000):
    out=V/f'budget_{n}';(out/'data').mkdir(parents=True,exist_ok=True)
    for name in ('manifest.json','split.json','split.sha256','split_index.csv'):
        shutil.copy2(ROOT/'outputs/data'/name,out/'data'/name)
    c.update(train_samples=n,learning_sizes=[600,1800,n])
    config=V/f'config_{n}.json';config.write_text(json.dumps(c,indent=2),encoding='utf-8')
    for stage in ('sample','train'):
        subprocess.run([sys.executable,'-B','run_experiment.py',stage,'--root',str(ROOT.parent),'--out',str(out),'--config',str(config)],cwd=V,check=True)
    summary=json.loads((out/'training/summary.json').read_text(encoding='utf-8'))
    best=max(summary['feature_results'],key=lambda r:r['validation']['macro_f1'])
    results.append(dict(budget=n,feature=best['feature_set'],validation_macro_f1=best['validation']['macro_f1'],out=str(out),config=str(config)))
(V/'validation_comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
winner=max(results,key=lambda r:r['validation_macro_f1'])
# 仅对验证选中的预算进行完整测试；四个预设特征组保留为消融结果。
subprocess.run([sys.executable,'-B','run_experiment.py','test','--root',str(ROOT.parent),'--out',winner['out'],'--config',winner['config']],cwd=V,check=True)
print('COMPLETE: see improved_v2/validation_comparison.json and selected budget test outputs',flush=True)
