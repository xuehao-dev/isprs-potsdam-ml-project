"""只读数据发现、RGB 标签解码、全像素审计与原始影像级划分。"""
import csv
import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

NAMES = ['不透水面', '建筑物', '低矮植被', '树木', '汽车', '背景/其他']
COLORS = np.array([[255,255,255],[0,0,255],[0,255,255],[0,255,0],[255,255,0],[255,0,0]], dtype=np.uint8)
SEED = 20261128


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def discover(root):
    root = Path(root).resolve()
    dirs = [p for p in root.iterdir() if p.is_dir() and p.name.lower() in ('4_ortho_rgbir', '5_labels_all')]
    if len(dirs) != 2:
        dirs = [p for p in root.rglob('*') if p.is_dir() and p.name.lower() in ('4_ortho_rgbir', '5_labels_all')]
    images = [p for p in dirs if p.name.lower() == '4_ortho_rgbir']
    labels = [p for p in dirs if p.name.lower() == '5_labels_all']
    if len(images) != 1 or len(labels) != 1:
        raise ValueError(f'数据目录不唯一或缺失: {dirs}')
    def index(folder, suffix):
        result = {}
        for p in folder.iterdir():
            if p.suffix.lower() not in ('.tif', '.tiff'):
                continue
            m = re.fullmatch(r'top_potsdam_(\d+_\d+)_' + suffix, p.stem, re.I)
            if not m or m[1] in result:
                raise ValueError(f'文件名异常或影像编号重复: {p}')
            result[m[1]] = p
        return result
    a, b = index(images[0], 'RGBIR'), index(labels[0], 'label')
    if a.keys() != b.keys():
        raise ValueError(f'影像标签不成对: 缺标签{a.keys()-b.keys()}, 缺影像{b.keys()-a.keys()}')
    if not a:
        raise ValueError('没有找到成对 TIFF')
    return [dict(id=k, image=str(a[k].relative_to(root)), label=str(b[k].relative_to(root)))
            for k in sorted(a, key=lambda x: tuple(map(int,x.split('_'))))]


def windows(height, width, block=608):
    for row in range(0, height, block):
        for col in range(0, width, block):
            yield Window(col, row, min(block,width-col), min(block,height-row))


def decode_labels(a, valid=None, tile_id=None):
    """已核实的 ISPRS 官方颜色表；背景红色是有效第六类。未知颜色报错。"""
    if a.ndim == 3 and a.shape[0] in (3,4):
        rgb = a[:3].astype(np.uint32)
        packed = (rgb[0]<<16) | (rgb[1]<<8) | rgb[2]
        out = np.full(packed.shape,255,np.uint8)
        for i, color in enumerate(COLORS.astype(np.uint32)):
            key = (color[0]<<16) | (color[1]<<8) | color[2]
            out[packed == key] = i
    elif a.ndim == 3 and a.shape[0] == 1:
        raw = a[0]
        if np.any((raw < 0) | (raw > 5)):
            raise ValueError('整数标签不属于已声明 0..5，须显式提供映射后使用')
        out = raw.astype(np.uint8)
    else:
        raise ValueError(f'不支持标签形状 {a.shape}')
    valid = np.ones(out.shape,bool) if valid is None else valid
    unknown = (out == 255) & valid
    if unknown.any() and tile_id == '6_7' and a.shape[0]>=3:
        alias=unknown & np.all(a[:3] == np.array([252,255,0])[:,None,None],axis=0)
        out[alias]=4
        unknown=(out==255)&valid
    if unknown.any() and tile_id == '4_12' and a.shape[0]>=3:
        # 仅限已完成全图颜色分析的异常文件；并非全局宽松的最近色映射。
        keys,inverse=np.unique(packed[unknown],return_inverse=True)
        colors=np.stack(((keys>>16)&255,(keys>>8)&255,keys&255),axis=1).astype(np.float32)
        distances=np.sqrt(np.sum((colors[:,None,:]-COLORS.astype(np.float32)[None,:,:])**2,axis=2))
        ordered=np.sort(distances,axis=1)
        if np.any(ordered[:,0]>80) or np.any(ordered[:,1]-ordered[:,0]<128):
            raise ValueError('4_12 出现超出已验证 max_distance=80 / min_margin=128 的颜色，拒绝解码')
        out[unknown]=distances.argmin(axis=1).astype(np.uint8)[inverse]
        unknown=(out==255)&valid
    if unknown.any():
        values, counts = np.unique(a[:3,unknown].T,axis=0,return_counts=True)
        raise ValueError(f'存在未映射的有效标签颜色/值: {list(zip(values.tolist(),counts.tolist()))[:20]}')
    out[~valid] = 255
    return out


def read_block(im, lab, win, halo=0):
    r,c,h,w = int(win.row_off),int(win.col_off),int(win.height),int(win.width)
    r0,c0=max(0,r-halo),max(0,c-halo)
    r1,c1=min(im.height,r+h+halo),min(im.width,c+w+halo)
    ext = Window(c0,r0,c1-c0,r1-r0)
    image = np.moveaxis(im.read(window=ext),0,-1)
    valid = np.all(im.read_masks(window=ext)>0,axis=0)
    valid &= np.all(np.isfinite(image),axis=2)
    if lab is None:
        return image,valid,(r0,c0),(slice(r-r0,r-r0+h),slice(c-c0,c-c0+w))
    lv = np.all(lab.read_masks(window=win)>0,axis=0)
    crop = (slice(r-r0,r-r0+h),slice(c-c0,c-c0+w))
    match=re.search(r'top_potsdam_(\d+_\d+)_label',Path(lab.name).stem,re.I)
    y = decode_labels(lab.read(window=win),lv & valid[crop],tile_id=match[1] if match else None)
    return image,y,(r0,c0),crop


def audit(root, out, exclude_ids=None):
    root,out = Path(root).resolve(),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    pairs = discover(root)
    cache = out/'audit_tiles'
    cache.mkdir(exist_ok=True)
    records=[];rejected=[]
    exclude_ids=exclude_ids or {}
    with rasterio.Env(GDAL_CACHEMAX=128*1024*1024,GDAL_NUM_THREADS='1'):
        for item in pairs:
            if item['id'] in exclude_ids:
                rejected.append({**item,'reason':exclude_ids[item['id']]})
                logging.warning('EXCLUDED %s: %s',item['id'],exclude_ids[item['id']])
                continue
            fp = {k:dict(size=(root/item[k]).stat().st_size,mtime_ns=(root/item[k]).stat().st_mtime_ns) for k in ('image','label')}
            cp = cache/(item['id']+'.json')
            if cp.exists():
                old=json.loads(cp.read_text(encoding='utf-8'))
                if old['fingerprint']==fp:
                    records.append(old);continue
            with rasterio.open(root/item['image']) as im, rasterio.open(root/item['label']) as lab:
                if im.count!=4 or im.dtypes!=('uint8',)*4:
                    raise ValueError(f'当前特征定义要求 uint8 RGBIR，实际 {im.count},{im.dtypes}')
                if (im.height,im.width)!=(lab.height,lab.width):
                    raise ValueError(f'{item["id"]} 影像标签尺寸不同')
                # ISPRS 标签常不携带地理元数据，以同编号、同尺寸建立像素对应。
                label_pixel_only = lab.crs is None and lab.transform.is_identity
                aligned = label_pixel_only or (im.transform.almost_equals(lab.transform) and im.crs==lab.crs)
                if not aligned:
                    raise ValueError(f'{item["id"]} 地理坐标不对齐')
                counts=np.zeros(6,np.int64); lo=np.full(4,255); hi=np.zeros(4); invalid=0
                for win in windows(im.height,im.width):
                    x,y,_,_=read_block(im,lab,win)
                    v=y!=255
                    counts+=np.bincount(y[v],minlength=6)
                    invalid+=int((~v).sum())
                    if v.any():
                        lo=np.minimum(lo,x[v].min(axis=0));hi=np.maximum(hi,x[v].max(axis=0))
                rec={**item,'fingerprint':fp,'height':im.height,'width':im.width,'bands':im.count,
                     'band_order':['R','G','B','NIR'],'band_order_evidence':'ISPRS 官方 RGBIR 产品说明，TIFF photometric 不足以自行确定',
                     'dtype':im.dtypes[0],'band_min':lo.tolist(),'band_max':hi.tolist(),
                     'label_bands':lab.count,'label_encoding':'RGB' if lab.count>=3 else 'integer_0_5',
                     'image_nodata':im.nodata,'label_nodata':lab.nodata,'crs':str(im.crs),
                     'transform':list(im.transform),'aligned':aligned,'label_pixel_only':label_pixel_only,
                     'alignment_basis':'same_id_same_shape' if label_pixel_only else 'matching_georeference','class_counts':counts.tolist(),
                     'invalid_pixels':invalid,'image_block_shapes':[list(s) for s in im.block_shapes],
                     'label_decoding':'nearest_palette_max80_margin128' if item['id']=='4_12' else ('explicit_252_255_0_to_car' if item['id']=='6_7' else 'strict_official_palette'),
                     'tfw_exists':(root/item['image']).with_suffix('.tfw').exists()}
                write_json(cp,rec);records.append(rec)
                logging.info('AUDIT %s counts=%s invalid=%s',item['id'],counts.tolist(),invalid)
    manifest={'root':str(root),'seed':SEED,'n_pairs_found':len(pairs),'n_pairs':len(records),
              'rejected_records':rejected,'records':records,'class_names':NAMES,
              'colors':COLORS.tolist(),'total_counts':np.sum([x['class_counts'] for x in records],axis=0).tolist(),
              'source_files_unchanged':True,'audit_method':'全部影像全部像素分块扫描；指纹由文件大小与mtime_ns构成（非内容哈希）'}
    write_json(out/'manifest.json',manifest)
    return manifest


def make_split(manifest, out, existing=None):
    out=Path(out);ids=[x['id'] for x in manifest['records']]
    target=Path(existing) if existing else out/'split.json'
    if target.exists():
        split=json.loads(target.read_text(encoding='utf-8'))
        for name in ('train','val','test'):
            if name not in split:
                raise ValueError('统一划分需包含 train,val,test 三个影像编号列表；不自动替换已有文件')
    else:
        rng=np.random.default_rng(SEED); order=list(np.array(ids)[rng.permutation(len(ids))])
        nt=max(2,round(len(ids)*0.15)); nv=max(2,round(len(ids)*0.15))
        if len(ids)-nt-nv<3:
            raise ValueError('影像太少，无法保持独立留出集及按影像交叉验证')
        split={'seed':SEED,'unit':'original_image','train':sorted(order[nt+nv:]),
               'val':sorted(order[nt:nt+nv]),'test':sorted(order[:nt]),
               'reason':f'未发现已有小组划分；约70/15/15，实际{len(ids)}景，{len(order)-nt-nv}/{nv}/{nt}。仅使用通过标签审计的原始影像；先按影像固定划分，再抽样。',
               'protocol':'保留全部六类，全部边界；有效像素由共同 TIFF mask/有限值/已知标签颜色确定；测试集全部有效像素'}
    groups=[set(split[k]) for k in ('train','val','test')]
    if any(len(split[k])!=len(set(split[k])) for k in ('train','val','test')) or any(groups[i]&groups[j] for i in range(3) for j in range(i)):
        raise ValueError('划分重复或交叉')
    if set.union(*groups)!=set(ids):
        raise ValueError('划分未恰好覆盖实际数据')
    counts={}
    byid={r['id']:r for r in manifest['records']}
    for name in ('train','val','test'):
        cc=np.sum([byid[k]['class_counts'] for k in split[name]],axis=0)
        counts[name]={'n_images':len(split[name]),'class_counts':cc.tolist(),'valid_pixels':int(cc.sum())}
        if np.any(cc==0):
            raise ValueError(f'{name} 缺少类别，需与组员明确后调整统一划分')
    split['statistics']=counts
    write_json(out/'split.json',split)
    digest=hashlib.sha256((out/'split.json').read_bytes()).hexdigest()
    (out/'split.sha256').write_text(digest+'\n',encoding='ascii')
    with (out/'split_index.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','subset','image','label',*NAMES])
        for name in ('train','val','test'):
            for key in split[name]:
                r=byid[key];w.writerow([key,name,r['image'],r['label'],*r['class_counts']])
    return split
