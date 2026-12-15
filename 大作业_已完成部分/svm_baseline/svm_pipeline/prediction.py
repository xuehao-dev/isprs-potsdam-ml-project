"""冻结模型的完整测试区域分块预测。测试标签仅用于累计混淆矩阵。"""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import hashlib
import json
import logging
from pathlib import Path
import time

import joblib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from threadpoolctl import threadpool_limits

from .data import COLORS, decode_labels, read_block, windows, write_json
from .features import FEATURE_SETS, extract_features, feature_names
from .fast_predict import FastSVCPredictor
from .metrics import confusion_from_arrays, save_metrics
from .training import write_csv
from .visualization import plot_confusion, plot_class_metrics, plot_feature_comparison, plot_segmentation


def evaluate_test(root, out, manifest, split, config):
    root,out=Path(root),Path(out);folder=out/'test';folder.mkdir(parents=True,exist_ok=True)
    figs=out/'figures';figs.mkdir(exist_ok=True)
    train_summary=json.loads((out/'training/summary.json').read_text(encoding='utf-8'))
    multiscale=config.get('multiscale', False)
    if train_summary.get('config', {}).get('multiscale', False) != multiscale:
        raise ValueError('Prediction features differ from trained model config')
    models={f:joblib.load(out/'training'/(f+'.joblib')) for f in FEATURE_SETS}
    engine=config.get('inference_engine','vectorized_svc')
    if engine not in ('vectorized_svc','native_svc'):
        raise ValueError('inference_engine 只能为 vectorized_svc 或 native_svc')
    predictors={f:(FastSVCPredictor(p,batch_size=config.get('inference_batch_size',2048))
                   if engine=='vectorized_svc' else p) for f,p in models.items()}
    # 在任何测试推断之前，用原训练与留出验证特征校验同一模型两种计算次序。
    parity={}
    if engine=='vectorized_svc':
        samples=np.load(out/'samples/samples.npz',allow_pickle=False)
        with threadpool_limits(limits=1):
            for f,p in models.items():
                n=len(feature_names(f, multiscale));xx=np.concatenate((samples['X_train'][:,:n],samples['X_val'][:,:n]))
                expected=p.predict(xx);actual=predictors[f].predict(xx)
                different=int(np.count_nonzero(expected!=actual))
                parity[f]={'checked_pixels':len(xx),'prediction_mismatches':different}
                if different:
                    raise AssertionError(f'{f} 向量化计算与原生SVC存在{different}处差异，拒绝测试')
                logging.info('SVC INFERENCE PARITY %s checked=%s mismatches=0',f,len(xx))
        samples.close()
    signatures={f:hashlib.sha256((out/'training'/(f+'.joblib')).read_bytes()).hexdigest() for f in FEATURE_SETS}
    source_hashes={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ('data.py','features.py','prediction.py','metrics.py','fast_predict.py')}
    data_fingerprints={r['id']:r['fingerprint'] for r in manifest['records']}
    run_key=hashlib.sha256(json.dumps({'models':signatures,'split':split,'config':config,'sources':source_hashes,
                                      'data_fingerprints':data_fingerprints,'inference_engine':engine},sort_keys=True).encode()).hexdigest()
    write_json(folder/'test_protocol.json',{'run_key':run_key,'model_hashes':signatures,
               'selected_feature_before_test':train_summary['selected_feature'],
               'selection_rule':train_summary['selection_rule'],
               'inference_engine':engine,'native_svc_parity_before_test':parity,
               'prediction_jobs':config.get('prediction_jobs',config['jobs']),
               'inference_batch_size':config.get('inference_batch_size',2048),
               'native_svc_audit_pixels_per_block':config.get('inference_audit_per_block',64) if engine=='vectorized_svc' else 0,
               'exact_deduplication':'SVM-1/SVM-2在分块内按完全相同的4个uint8波段去重计算，再按inverse还原全部像素；SVM-3/SVM-4不去重',
               'checkpoint_policy':'每10个物理块关闭并刷写GeoTIFF，再保存累计混淆矩阵和下一块编号；同一run_key可续算',
               'inference_note':'向量化模式仅将原SVC核计算和OVO系数投票重排为float64 BLAS；不近似核、不删支持向量；近零边界回退原生predict',
               'test_policy':'冻结全部模型后，四组各自覆盖所有测试影像全部有效像素；不依据测试结果重选模型或参数'})
    totals={f:np.zeros((6,6),np.int64) for f in FEATURE_SETS};tile_rows=[]
    byid={r['id']:r for r in manifest['records']};started=time.perf_counter()

    def work(image,y,origin,crop):
        feats=extract_features(image,'SVM-4',origin=origin,glcm_cell=config.get('glcm_cell',32),
                              glcm_levels=config.get('glcm_levels',16), multiscale=multiscale)[crop]
        valid=y!=255;result={}
        if valid.any():
            raw=image[crop][valid].astype(np.uint32)
            packed=(raw[:,0]<<24)|(raw[:,1]<<16)|(raw[:,2]<<8)|raw[:,3]
            _,unique_indices,inverse=np.unique(packed,return_index=True,return_inverse=True)
            del raw,packed
        for f,p in models.items():
            pred=np.full(y.shape,255,np.uint8)
            if valid.any():
                xx=feats[valid,:len(feature_names(f, multiscale))]
                # libsvm 内部使用 float64；限制单次数据规模以约束临时数组。
                input_x=xx[unique_indices] if f in ('SVM-1','SVM-2') else xx
                unique_predictions=np.empty(len(input_x),np.uint8)
                for start in range(0,len(input_x),65536):
                    unique_predictions[start:start+65536]=predictors[f].predict(input_x[start:start+65536])
                pflat=unique_predictions[inverse] if f in ('SVM-1','SVM-2') else unique_predictions
                if engine=='vectorized_svc':
                    n_check=min(config.get('inference_audit_per_block',64),len(xx))
                    indices=np.linspace(0,len(xx)-1,n_check,dtype=np.int64)
                    if not np.array_equal(p.predict(xx[indices]),pflat[indices]):
                        raise AssertionError(f'{f} 测试分块推断审计与原生SVC不一致')
                pred[valid]=pflat
            result[f]=(pred,confusion_from_arrays(y,pred))
        return result

    with rasterio.Env(GDAL_CACHEMAX=128*1024*1024,GDAL_NUM_THREADS='1'),threadpool_limits(limits=1):
        for tile_id in split['test']:
            rec=byid[tile_id];td=folder/'tiles'/tile_id;td.mkdir(parents=True,exist_ok=True)
            stamp=td/'complete.json'
            if stamp.exists():
                old=json.loads(stamp.read_text(encoding='utf-8'))
                if old.get('run_key')==run_key and all((td/(f+'.tif')).exists() for f in FEATURE_SETS):
                    for f in FEATURE_SETS:
                        totals[f]+=np.array(old['confusion'][f],np.int64)
                    tile_rows.extend(old['rows']);logging.info('RESUME TEST %s',tile_id);continue
            tile_start=time.perf_counter();cms={f:np.zeros((6,6),np.int64) for f in FEATURE_SETS}
            logging.info('TEST TILE %s started, %s pixels x 4 models',tile_id,rec['height']*rec['width'])
            with rasterio.open(root/rec['image']) as im,rasterio.open(root/rec['label']) as lab:
                allwins=list(windows(im.height,im.width,config['block']))
                checkpoint=td/'checkpoint.json';next_block=0;elapsed_base=0.0
                if checkpoint.exists() and all((td/(f+'.tif')).exists() for f in FEATURE_SETS):
                    try:
                        state=json.loads(checkpoint.read_text(encoding='utf-8'))
                        if state.get('run_key')==run_key and 0<=state['next_block']<=len(allwins):
                            loaded={f:np.asarray(state['confusion'][f],np.int64) for f in FEATURE_SETS}
                            if all(cm.shape==(6,6) and np.all(cm>=0) for cm in loaded.values()):
                                next_block=state['next_block'];cms=loaded;elapsed_base=state.get('elapsed_seconds',0.0)
                                logging.info('CHECKPOINT RESUME %s next_block=%s',tile_id,next_block)
                    except (OSError,ValueError,KeyError,TypeError):
                        logging.warning('忽略不可读取的分块checkpoint: %s',checkpoint)
                profile=im.profile.copy();profile.update(count=1,dtype='uint8',nodata=255,compress='deflate',
                    predictor=1,tiled=True,blockxsize=256,blockysize=256,photometric='palette',interleave='band')
                writers={f:(rasterio.open(td/(f+'.tif'),'r+') if next_block else rasterio.open(td/(f+'.tif'),'w',**profile)) for f in FEATURE_SETS}
                try:
                    for ds in writers.values():
                        ds.write_colormap(1,{**{i:tuple(map(int,c)) for i,c in enumerate(COLORS)},255:(128,128,128,255)})
                        ds.update_tags(class_order='impervious,building,low_vegetation,tree,car,background',run_key=run_key)
                    pending=deque();done=next_block
                    def consume(entry):
                        nonlocal done
                        win,future=entry;res=future.result()
                        for f,(pred,cm) in res.items():
                            writers[f].write(pred,1,window=win);cms[f]+=cm
                        done+=1
                        if done%10==0 or done==len(allwins):
                            # 只有刷盘成功后才发布checkpoint；中断后从下一块继续。
                            for ds in writers.values():
                                ds.close()
                            write_json(checkpoint,{'run_key':run_key,'next_block':done,
                                       'confusion':{f:cms[f].tolist() for f in FEATURE_SETS},
                                       'elapsed_seconds':elapsed_base+time.perf_counter()-tile_start})
                            if done<len(allwins):
                                for f in FEATURE_SETS:
                                    writers[f]=rasterio.open(td/(f+'.tif'),'r+')
                            logging.info('TEST %s blocks=%s/%s elapsed=%.1fs',tile_id,done,len(allwins),elapsed_base+time.perf_counter()-tile_start)
                    workers=config.get('prediction_jobs',config['jobs'])
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        for win in allwins[next_block:]:
                            x,y,origin,crop=read_block(im,lab,win,config['halo'])
                            pending.append((win,executor.submit(work,x,y,origin,crop)))
                            if len(pending)>=workers:
                                consume(pending.popleft())
                        while pending:
                            consume(pending.popleft())
                finally:
                    for ds in writers.values():
                        ds.close()
                rows=[]
                for f in FEATURE_SETS:
                    if int(cms[f].sum()) != sum(rec['class_counts']):
                        raise AssertionError(f'{tile_id}/{f} 没有覆盖全部有效像素')
                    met=save_metrics(cms[f],td,f);rows.append({'id':tile_id,'feature_set':f,**{k:met[k] for k in ('oa','kappa','macro_f1','miou','total_valid_pixels')}})
                    totals[f]+=cms[f]
                # 预览只用于排版；评价和保存的 TIFF 均为6000×6000原分辨率。
                preview=900
                rgb=np.moveaxis(im.read([1,2,3],out_shape=(3,preview,preview),resampling=Resampling.nearest),0,-1)
                truth=decode_labels(lab.read(out_shape=(lab.count,preview,preview),resampling=Resampling.nearest),tile_id=tile_id)
                for f in FEATURE_SETS:
                    with rasterio.open(td/(f+'.tif')) as ds:
                        pred=ds.read(1,out_shape=(preview,preview),resampling=Resampling.nearest)
                    plot_segmentation(rgb,truth,pred,figs/f'{f}_{tile_id}_segmentation.png',f'{f} 测试影像 {tile_id}（预览缩小，评价为全分辨率）')
            tile_rows.extend(rows)
            write_json(stamp,{'run_key':run_key,'confusion':{f:cms[f].tolist() for f in FEATURE_SETS},'rows':rows,
                             'elapsed_seconds':elapsed_base+time.perf_counter()-tile_start})
    rows=[]
    for f in FEATURE_SETS:
        met=save_metrics(totals[f],folder,f)
        expected=sum(sum(byid[i]['class_counts']) for i in split['test'])
        if met['total_valid_pixels']!=expected:
            raise AssertionError('全测试集覆盖数量不符')
        rows.append({'feature_set':f,**met})
        plot_confusion(totals[f],figs/(f+'_confusion.png'),f+' 全测试集混淆矩阵')
        plot_class_metrics(met,figs/(f+'_class_metrics.png'),f+' 全测试集类别性能')
    summary={'rows':rows,'selected_feature':train_summary['selected_feature'],'run_key':run_key,
             'full_test_images':split['test'],'evaluation':'全分辨率、全部有效像素，累计混淆矩阵后计算六类指标',
             'elapsed_seconds_this_invocation':time.perf_counter()-started}
    write_json(folder/'summary.json',summary)
    write_csv(folder/'feature_comparison.csv',[{k:r[k] for k in ('feature_set','oa','kappa','macro_f1','miou','total_valid_pixels')} for r in rows])
    write_csv(folder/'tile_metrics.csv',tile_rows)
    plot_feature_comparison(rows,figs/'feature_comparison.png')
    return summary
