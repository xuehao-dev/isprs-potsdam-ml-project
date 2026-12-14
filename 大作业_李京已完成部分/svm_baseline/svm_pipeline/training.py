"""只在训练影像分组交叉验证；独立均匀验证样本选择特征组。"""
import csv
import hashlib
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
from joblib import parallel_backend
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .data import write_json
from .features import FEATURE_SETS, feature_names
from .metrics import confusion_from_arrays, metrics_from_confusion, save_metrics
from .visualization import plot_search, plot_learning_curve


def write_csv(path, rows):
    if not rows:
        return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def pipeline(config, params=None):
    # 所有会学习数据分布的步骤放在 Pipeline 中，由每折的训练部分拟合。
    steps=[('constant',VarianceThreshold()),('scale',StandardScaler())]
    if config.get('pca_components') is not None:
        steps.append(('pca',PCA(n_components=config['pca_components'],svd_solver='full')))
    steps.append(('svc',SVC(cache_size=config['svc_cache_mb'],probability=False,
                            random_state=config['seed'],max_iter=-1)))
    p=Pipeline(steps)
    if params:
        p.set_params(**params)
    return p


def grouped_folds(x,y,groups,config):
    cv=StratifiedGroupKFold(n_splits=config['cv_folds'],shuffle=True,random_state=config['seed'])
    folds=list(cv.split(x,y,groups))
    for tr,va in folds:
        if set(groups[tr])&set(groups[va]):
            raise AssertionError('CV影像交叉')
        if len(np.unique(y[tr]))!=6 or len(np.unique(y[va]))!=6:
            raise ValueError('交叉验证某折缺少类别，请增大训练样本或减少折数')
    return folds


def fit_models(sample_file, out, config):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    figs=out.parent/'figures';figs.mkdir(exist_ok=True)
    d=np.load(sample_file,allow_pickle=False)
    x,y,g=d['X_train'],d['y_train'],d['groups_train']
    multiscale=config.get('multiscale', False)
    if x.shape[1] != len(feature_names('SVM-4', multiscale)):
        raise ValueError('Sample features differ from config. Run sample again.')
    folds=grouped_folds(x,y,g,config)
    write_json(out/'cv_folds.json',[
        dict(fold=i,train_images=sorted(set(g[a])),validation_images=sorted(set(g[b])),
             train_counts=np.bincount(y[a],minlength=6).tolist(),validation_counts=np.bincount(y[b],minlength=6).tolist())
        for i,(a,b) in enumerate(folds)])
    scorer=make_scorer(f1_score,average='macro',labels=list(range(6)),zero_division=0)
    grid=[{'svc__kernel':['linear'],'svc__C':config['linear_C']},
          {'svc__kernel':['rbf'],'svc__C':config['rbf_C'],'svc__gamma':config['rbf_gamma']}]
    results=[];search_rows=[]
    with threadpool_limits(limits=1),parallel_backend('threading',n_jobs=config['jobs']):
        for feature in FEATURE_SETS:
            n=len(feature_names(feature, multiscale));xx=x[:,:n]
            logging.info('SEARCH %s n=%s d=%s candidates=%s folds=%s',feature,len(y),n,
                         len(config['linear_C'])+len(config['rbf_C'])*len(config['rbf_gamma']),len(folds))
            search=GridSearchCV(pipeline(config),grid,scoring=scorer,cv=folds,n_jobs=config['jobs'],
                                refit=True,return_train_score=True,error_score='raise')
            t=time.perf_counter();search.fit(xx,y);elapsed=time.perf_counter()-t
            best=search.best_estimator_
            joblib.dump(best,out/(feature+'.joblib'),compress=3)
            pred=best.predict(d['X_val'][:,:n])
            cm=confusion_from_arrays(d['y_val'],pred)
            met=save_metrics(cm,out/'validation',feature)
            row={'feature_set':feature,'n_features':n,'n_samples':len(y),'cv_macro_f1':float(search.best_score_),
                 'best_params':search.best_params_,'validation':met,'model_path':str(out/(feature+'.joblib')),
                 'n_support':int(best.named_steps['svc'].n_support_.sum()),'fit_seconds':elapsed,
                 'feature_names':feature_names(feature, multiscale)}
            results.append(row)
            rr=search.cv_results_
            per=[]
            for i,p in enumerate(rr['params']):
                entry={'feature_set':feature,'kernel':p['svc__kernel'],'C':p['svc__C'],
                       'gamma':p.get('svc__gamma','not_applicable'),
                       'mean_test_score':float(rr['mean_test_score'][i]),'std_test_score':float(rr['std_test_score'][i]),
                       'mean_train_score':float(rr['mean_train_score'][i]),'mean_fit_time':float(rr['mean_fit_time'][i]),
                       'rank':int(rr['rank_test_score'][i])}
                for j in range(len(folds)):
                    entry[f'fold{j}_macro_f1']=float(rr[f'split{j}_test_score'][i])
                per.append(entry)
            search_rows.extend(per);write_csv(out/(feature+'_search.csv'),per)
            write_json(out/(feature+'_metadata.json'),row)
            logging.info('BEST %s params=%s CV=%.4f valF1=%.4f support=%s time=%.2fs',feature,
                         search.best_params_,search.best_score_,met['macro_f1'],row['n_support'],elapsed)
    selected=max(results,key=lambda r:(r['validation']['macro_f1'],r['validation']['miou']))
    summary={'feature_results':results,'selected_feature':selected['feature_set'],
             'selection_rule':'只按独立验证均匀样本的固定六类Macro-F1选特征组，同分按mIoU；各组参数仅由训练影像分组CV选择',
             'validation_evaluation':'每验证影像均匀抽样，不做类别平衡；最终测试全部有效像素',
             'refit_protocol':'CV选参后仅在固定训练样本上refit，验证集不合并训练；四组在测试前冻结',
             'config':config,'sample_sha256':hashlib.sha256(Path(sample_file).read_bytes()).hexdigest()}
    write_json(out/'summary.json',summary)
    write_csv(out/'search_results.csv',search_rows)
    plot_search(search_rows,figs/'hyperparameter_search.png')
    # 训练规模曲线也只用训练影像交叉验证，测试集完全不可见。
    curve=[];rng=np.random.default_rng(config['seed'])
    per_class={c:rng.permutation(np.flatnonzero(y==c)) for c in range(6)}
    for size in config['learning_sizes']:
        size=min(int(size)//6*6,len(y))
        ix=np.concatenate([per_class[c][:size//6] for c in range(6)])
        xx=x[ix,:len(selected['feature_names'])];yy=y[ix];gg=g[ix]
        ff=grouped_folds(xx,yy,gg,config);scores=[];seconds=[]
        for a,b in ff:
            p=pipeline(config,selected['best_params']);t=time.perf_counter()
            p.fit(xx[a],yy[a]);seconds.append(time.perf_counter()-t)
            scores.append(f1_score(yy[b],p.predict(xx[b]),labels=list(range(6)),average='macro',zero_division=0))
        curve.append(dict(n_samples=len(ix),cv_macro_f1=float(np.mean(scores)),cv_std=float(np.std(scores)),
                          fit_seconds=float(np.mean(seconds)),feature_set=selected['feature_set']))
    write_csv(out/'learning_curve.csv',curve);plot_learning_curve(curve,figs/'learning_curve.png')
    # 普通抽样与类别平衡抽样对照；参数沿用主实验已选值，不触碰测试集。
    controls=[]
    for weight in (None,'balanced'):
        params={**selected['best_params'],'svc__class_weight':weight};p=pipeline(config,params)
        xx=d['X_uniform'][:,:len(selected['feature_names'])];yy=d['y_uniform'];gg=d['groups_uniform']
        ff=grouped_folds(xx,yy,gg,config);sc=[]
        for a,b in ff:
            q=pipeline(config,params);q.fit(xx[a],yy[a]);sc.append(scorer(q,xx[b],yy[b]))
        t=time.perf_counter();p.fit(xx,yy);sec=time.perf_counter()-t
        met=metrics_from_confusion(confusion_from_arrays(d['y_val'],p.predict(d['X_val'][:,:xx.shape[1]])))
        controls.append(dict(sampling='uniform',class_weight=weight or 'None',n_samples=len(yy),
                             counts=np.bincount(yy,minlength=6).tolist(),cv_macro_f1=float(np.mean(sc)),
                             validation_macro_f1=met['macro_f1'],validation_miou=met['miou'],fit_seconds=sec))
    summary['sampling_controls']=controls
    summary['control_note']='辅助对照采用主实验最佳参数；不纳入最终模型选择，不宣称是独立调参后的最优普通抽样模型'
    write_json(out/'summary.json',summary);write_csv(out/'sampling_controls.csv',controls)
    export_model_parameters(out)
    return summary


def export_model_parameters(out):
    """只读已保存模型，显式记录实际gamma与全部SVC/预处理参数，便于审阅。"""
    out=Path(out);cards=[]
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    multiscale=summary.get('config', {}).get('multiscale', False)
    for feature in FEATURE_SETS:
        path=out/(feature+'.joblib');model=joblib.load(path)
        svc=model.named_steps['svc'];scaler=model.named_steps['scale']
        selector=model.named_steps['constant']
        card={'feature_set':feature,'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'svc_parameters':svc.get_params(deep=False),'effective_gamma':float(svc._gamma),
              'classes':svc.classes_.tolist(),'support_vectors_per_class':svc.n_support_.tolist(),
              'raw_feature_names':feature_names(feature, multiscale),
              'retained_feature_indices':np.flatnonzero(selector.get_support()).tolist(),
              'variance_threshold':float(selector.threshold),
              'scaler_parameters':scaler.get_params(deep=False),
              'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
              'pca_enabled':'pca' in model.named_steps}
        if 'pca' in model.named_steps:
            pca=model.named_steps['pca']
            card['pca_parameters']=pca.get_params(deep=False)
            card['pca_explained_variance_ratio']=pca.explained_variance_ratio_.tolist()
        cards.append(card)
    write_json(out/'model_parameters.json',{'models':cards,'method':'从原joblib模型只读导出；无重新拟合或权重修改'})
    return cards
