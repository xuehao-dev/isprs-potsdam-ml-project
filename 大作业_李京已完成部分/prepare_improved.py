"""建立独立的改进实验，保留原始基线及其交付文件。"""
from pathlib import Path
import shutil
import json

root=Path(__file__).resolve().parent
src=root/'svm_baseline';dst=root/'svm_improved'
dst.mkdir(exist_ok=True)
for name in ('svm_pipeline','tests','docs'):
    target=dst/name;target.mkdir(exist_ok=True)
    for p in (src/name).glob('*'):
        if p.is_file():shutil.copy2(p,target/p.name)
for p in src.glob('*.py'):shutil.copy2(p,dst/p.name)
shutil.copy2(src/'requirements.txt',dst/'requirements.txt')
p=dst/'svm_pipeline/features.py';s=p.read_text(encoding='utf-8')
s=s.replace('_DIMS = {"SVM-1": 4, "SVM-2": 6, "SVM-3": 22, "SVM-4": 26}',
'''_MULTISCALE_NAMES = [f"{band}_{size}x{size}_{stat}" for size in (15,31,61) for stat in ("mean","std") for band in ("brightness","NIR","NDVI")]
_ALL_NAMES += _MULTISCALE_NAMES
_DIMS = {"SVM-1": 4, "SVM-2": 6, "SVM-3": 22, "SVM-4": 44}''')
needle='        components.append(_glcm_grid(dn[..., :3], glcm_cell, glcm_levels))'
assert needle in s
s=s.replace(needle,needle+'''
        # 保留原始局部特征，增加0.75/1.55/3.05米尺度上下文。
        brightness = spectral[...,0]*0.299 + spectral[...,1]*0.587 + spectral[...,2]*0.114
        context = np.stack((brightness,nir,ndvi),axis=-1)
        for size in (15,31,61):
            mean = uniform_filter(context,size=(size,size,1),mode="reflect")
            second = uniform_filter(context*context,size=(size,size,1),mode="reflect")
            components.extend((mean,np.sqrt(np.maximum(second-mean*mean,0))))''')
p.write_text(s,encoding='utf-8')
p=dst/'svm_pipeline/sampling.py';s=p.read_text(encoding='utf-8')
s=s.replace("        validation = {'coords': [], 'y': [], 'groups': []}","        rng = np.random.default_rng(settings['seed'] + 1)  # 各样本规模共用固定验证坐标\n        validation = {'coords': [], 'y': [], 'groups': []}")
p.write_text(s,encoding='utf-8')
for n in (6000,12000):
    out=dst/f'run_{n}';(out/'data').mkdir(parents=True,exist_ok=True)
    for name in ('manifest.json','split.json','split.sha256','split_index.csv'):
        shutil.copy2(src/'outputs/data'/name,out/'data'/name)
    c=json.loads((src/'experiment_config.json').read_text(encoding='utf-8'))
    c.update(train_samples=n,validation_per_image=8333,jobs=2,prediction_jobs=4,
             linear_C=[1,10,100],rbf_C=[10,100,1000],rbf_gamma=['scale',0.001,0.01,0.1],
             learning_sizes=[600,1800,n],rationale='独立改进实验：扩大样本与44维多尺度特征；固定统一验证坐标；只按训练CV和验证选型。')
    (dst/f'config_{n}.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf-8')
print(dst)
