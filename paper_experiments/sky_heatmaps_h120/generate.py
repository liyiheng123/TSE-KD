#!/usr/bin/env python3
"""H120 scalar-regression Grad-CAM magnitude at three visual stages."""
import argparse
import csv
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HDF5_USE_FILE_LOCKING','FALSE')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import cv2
import h5py
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from solar_kd.temporal_replacements import H60TransformerTeacher,H60LMPStudent

STAGES=('early','middle','late')
LABELS={'teacher':'Teacher','supervised_student_shuffle':'Supervised student','full_kd_student_shuffle':'Distilled student'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def normalized_map(array):
    array=np.asarray(array,dtype=np.float32)
    lo,hi=float(array.min()),float(array.max())
    if hi-lo<1e-12:return np.zeros_like(array)
    return (array-lo)/(hi-lo)


def native_gradcam(activation,gradient,vit):
    if vit:
        # CLS/register tokens cannot be displayed as sky patches.
        assert activation.shape==gradient.shape and activation.shape[1]==257
        a=activation[:,1:].transpose(1,2).reshape(4,-1,16,16)
        g=gradient[:,1:].transpose(1,2).reshape(4,-1,16,16)
    else:
        a,g=activation,gradient
        assert a.ndim==4 and a.shape==g.shape and a.shape[0]==4
    weights=g.mean(dim=(-2,-1),keepdim=True)
    return (weights*a).sum(dim=1)


def overlay(rgb,heat):
    color=cv2.applyColorMap(np.round(heat*255).astype(np.uint8),cv2.COLORMAP_TURBO)[...,::-1]
    return np.clip(.60*rgb+.40*color,0,255).astype(np.uint8)


def font(size=15):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)


def render(selection,records,entries):
    out=HERE/'comparisons';out.mkdir(exist_ok=True)
    f15,f18,font_small=font(15),font(18),font(12)
    width=4*256+5*14;height=106+3*302+53
    metadata={key:{r['h5_index']:r for r in values} for key,values in records.items()}
    for row in selection:
        index=row['h5_index'];stem=f'{index:05d}';rgb=Image.open(HERE/'originals'/f'{stem}.png')
        canvas=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(canvas)
        first=metadata['teacher'][index]
        draw.text((14,9),f"H120 | Test ID {index} | Current image: {row['origin_timestamp']}",fill='#15253a',font=f18)
        draw.text((14,36),f"Target: {first['target_timestamp']} | True GHI: {first['true_Wm2']:.2f} W/m2",fill='#334155',font=f15)
        captions=['Original current image']+[LABELS[e['role']] for e in entries]
        for col,text in enumerate(captions):
            x=14+col*270;draw.text((x,65),text,fill='#15253a',font=f15)
            if col:
                pred=metadata[entries[col-1]['role']][index]['prediction_Wm2']
                draw.text((x,85),f'Prediction {pred:.2f} W/m2',fill='#526173',font=font_small)
        for s,stage in enumerate(STAGES):
            y=108+s*302;canvas.paste(rgb,(14,y))
            draw.text((14,y+260),stage.capitalize()+' visual stage',fill='#15253a',font=f15)
            for col,entry in enumerate(entries,1):
                path=HERE/'overlays'/entry['role']/stage/f'{stem}.png'
                canvas.paste(Image.open(path),(14+col*270,y))
                desc=metadata[entry['role']][index]['layers'][stage]['layer']
                draw.text((14+col*270,y+261),desc.replace('image_encoder.',''),fill='#334155',font=font_small)
        y=height-38
        bar=np.linspace(0,1,256)[None].repeat(13,axis=0).astype(np.float32)
        color=cv2.applyColorMap((bar*255).astype(np.uint8),cv2.COLORMAP_TURBO)[...,::-1]
        canvas.paste(Image.fromarray(color),(14,y))
        draw.text((282,y-2),'Relative |Grad-CAM|: low to high; each map normalized separately',fill='#334155',font=font_small)
        draw.text((14,height-19),'Magnitude indicates local sensitivity to the +120min prediction; not cloud segmentation or a causal proof.',fill='#526173',font=font_small)
        canvas.save(out/f'{stem}_three_stages.png',optimize=True)
    # Six scenes spaced through the fixed selection, independent of model gain.
    preview_rows=np.linspace(0,len(selection)-1,6,dtype=int)
    canvas=Image.new('RGB',(4*256,6*288+40),'white');draw=ImageDraw.Draw(canvas)
    for col,title in enumerate(['Original']+[LABELS[e['role']] for e in entries]):draw.text((col*256+5,8),title,fill='black',font=f15)
    for k,pos in enumerate(preview_rows):
        row=selection[pos];stem=f"{row['h5_index']:05d}";y=40+k*288
        paths=[HERE/'originals'/f'{stem}.png']+[HERE/'overlays'/e['role']/'late'/f'{stem}.png' for e in entries]
        for col,path in enumerate(paths):canvas.paste(Image.open(path),(col*256,y))
        draw.text((5,y+259),f"ID{row['h5_index']} {row['origin_timestamp']} | Late visual stage | +120min target",fill='black',font=font_small)
    canvas.save(HERE/'preview_6_samples.png',optimize=True)
    cards=[]
    for row in selection:
        i=row['h5_index'];path=f'comparisons/{i:05d}_three_stages.png'
        cards.append(f'<article data-search="{i} {html.escape(row["origin_timestamp"])}"><h2>#{row["selection_id"]:03d} · Test ID {i} · {row["origin_timestamp"]}</h2><a href="{path}" target="_blank"><img src="{path}" loading="lazy" alt="Three-stage teacher and student heatmap comparison"></a></article>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>120min 多云天空热力图</title><style>body{font:16px system-ui;background:#edf2f7;color:#162538;margin:0 auto;max-width:1180px;padding:24px}header{background:#fff;padding:24px;border-radius:12px}h1{font-size:26px}p{line-height:1.7}input{font:inherit;padding:10px;width:90%;border:1px solid #ccd5e0;border-radius:6px}article{background:#fff;margin:20px 0;border-radius:10px;padding:14px}h2{font-size:16px}img{width:100%;height:auto}a{color:#175cb7}</style><header><h1>120 min：100张多云天空图像热力图</h1><p>同一批测试样本：原图、监督教师、随机采样监督学生、完整蒸馏学生；每张包含浅/中/深三个视觉层。颜色表示回归Grad-CAM幅值的相对大小，各图单独归一化；不是云分割，也不能仅凭相似热力图证明蒸馏机理。</p><p>展示的是当前时刻图像，预测使用全部4帧历史图像及GHI。样本按图像外观筛选并目视复核，没有实测云量标签；未按预测误差或热力图效果筛选。</p><p><a href="selection.csv">样本清单CSV</a> · <a href="predictions_and_cam_audit.csv">预测与梯度核验CSV</a> · <a href="README.md">方法说明</a> · <a href="preview_6_samples.png">六样本预览</a></p><input id="query" placeholder="按测试ID或日期搜索，例如 3484、2016-04"><p id="count">共100个样本；点击图片查看原尺寸。</p></header>'''+''.join(cards)+'''<script>document.getElementById('query').addEventListener('input',e=>{let n=0;document.querySelectorAll('article').forEach(a=>{let show=a.dataset.search.includes(e.target.value.trim());a.hidden=!show;if(show)n++});document.getElementById('count').textContent=`显示 ${n} / 100 个样本`})</script></html>'''
    (HERE/'index.html').write_text(page)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=100);args=parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.manual_seed(20261117)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.mha.set_fastpath_enabled(False);torch.use_deterministic_algorithms(True)
    device=torch.device('cuda:0');selection=json.loads((HERE/'selection.json').read_text())[:args.limit]
    entries=[e for e in json.loads((ROOT/'retained_models.json').read_text()) if e['horizon_min']==120]
    assert [e['role'] for e in entries]==['teacher','supervised_student_shuffle','full_kd_student_shuffle']
    cfg=json.loads((ROOT/'paper_experiments/single_horizon_transfer_h120/protocol.json').read_text())
    pixels=[];ghis=[]
    (HERE/'originals').mkdir(exist_ok=True)
    with h5py.File(cfg['dataset'],'r',locking=False) as h:
        for row in selection:
            index=row['h5_index'];assert index in cfg['splits']['test']['indices']
            bgr=h['test/image_log'][index];ghi=h['test/irradiance_log'][index].astype(np.float32)
            pixels.append(bgr);ghis.append(ghi)
            Image.fromarray(bgr[0,...,::-1].copy()).save(HERE/'originals'/f'{index:05d}.png')
    records={};all_audits=[];start=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    for entry in entries:
        role=entry['role'];teacher=role=='teacher'
        folder=ROOT/entry['run_directory'];settings=dict(cfg['teacher_model' if teacher else 'student_model']);settings.pop('model_type',None);settings['pretrained_backbone']=False
        path=ROOT/entry['best_checkpoint'];assert sha(path)==entry['best_sha256']
        model=(H60TransformerTeacher if teacher else H60LMPStudent)(**settings)
        saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['horizons_min']==[120]
        model.load_state_dict(saved['model_state_dict'],strict=True);del saved
        model=model.to(device).eval().requires_grad_(False)
        if teacher:
            layers={s:(f'image_encoder.blocks.{n}.norm1',model.image_encoder.blocks[n].norm1) for s,n in zip(STAGES,(3,7,11))}
        else:
            layers={s:(f'image_encoder.{n}',model.image_encoder[n]) for s,n in zip(STAGES,(3,8,12))}
        activations={};handles=[]
        for stage,(_,module) in layers.items():
            def hook(module,inputs,output,key=stage):activations[key]=output
            handles.append(module.register_forward_hook(hook))
        with np.load(folder/'test_predictions.npz') as z:
            stored={int(i):(float(p),float(y)) for i,p,y in zip(z['indices'],z['prediction'].reshape(-1),z['target'].reshape(-1))}
        model_records=[]
        for n,(row,bgr,ghi) in enumerate(zip(selection,pixels,ghis),1):
            index=row['h5_index'];stem=f'{index:05d}';rgb=bgr[0,...,::-1].copy()
            x=torch.from_numpy(np.ascontiguousarray(bgr[::-1].transpose(0,3,1,2))).unsqueeze(0).to(device).float().mul(1/255)
            z=torch.from_numpy(np.ascontiguousarray(ghi[::-1])).unsqueeze(0).to(device)
            with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                prediction,_=model(x,z);baseline=float(prediction[0,0])
            activations.clear()
            if teacher:model.freeze_backbone=False
            x=x.detach().requires_grad_(True)
            with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
                prediction,_=model(x,z)
                assert all(activations[s].requires_grad for s in STAGES)
                grads=torch.autograd.grad(prediction[0,0],[activations[s] for s in STAGES])
            if teacher:model.freeze_backbone=True
            value=float(prediction.detach()[0,0]);assert abs(value-baseline)<.01
            previous,true=stored[index];assert np.isclose(value,previous,rtol=1e-3,atol=.1),f'Checkpoint prediction mismatch {role}/{index}: {value} vs {previous}'
            native={};layer_records={}
            for stage,gradient in zip(STAGES,grads[:3]):
                activation=activations[stage]
                assert torch.isfinite(gradient).all() and torch.isfinite(activation).all()
                signed=native_gradcam(activation.detach(),gradient.detach(),teacher).float().cpu().numpy()
                current=signed[-1];up=F.interpolate(torch.from_numpy(current)[None,None],size=(256,256),mode='bilinear',align_corners=False)[0,0].numpy()
                magnitude=normalized_map(np.abs(up));positive=normalized_map(np.maximum(up,0))
                assert np.isfinite(magnitude).all()
                native[stage+'_signed_all_frames']=signed
                native[stage+'_magnitude_current']=magnitude.astype(np.float16)
                native[stage+'_positive_current']=positive.astype(np.float16)
                dest=HERE/'overlays'/role/stage;dest.mkdir(parents=True,exist_ok=True)
                Image.fromarray(overlay(rgb,magnitude)).save(dest/f'{stem}.png',optimize=True)
                layer_records[stage]=dict(layer=layers[stage][0],activation_shape=list(activation.shape),
                    gradient_abs_sum=float(gradient.abs().sum()),current_frame_gradient_abs_sum=float(gradient[-1].abs().sum()),
                    signed_min=float(current.min()),signed_max=float(current.max()),flat_map=bool(np.ptp(magnitude)==0))
            raw=HERE/'raw_cam'/role;raw.mkdir(parents=True,exist_ok=True);np.savez_compressed(raw/f'{stem}.npz',**native)
            feature_grad=float(grads[0][-1].abs().sum());assert feature_grad>0
            record=dict(h5_index=index,origin_timestamp=row['origin_timestamp'],target_timestamp=str(np.datetime64(row['origin_timestamp'])+np.timedelta64(120,'m')),
                prediction_Wm2=value,reference_forward_Wm2=baseline,stored_prediction_Wm2=previous,true_Wm2=true,
                max_prediction_deviation_Wm2=abs(value-previous),current_frame_feature_gradient_abs_sum=feature_grad,layers=layer_records)
            model_records.append(record)
            all_audits.append(dict(model=role,h5_index=index,prediction_Wm2=value,stored_prediction_Wm2=previous,true_Wm2=true,
                deviation_Wm2=abs(value-previous),current_frame_feature_gradient_abs_sum=feature_grad))
            activations.clear();del prediction,grads,x,z
            if n%20==0:print(f'CAM {role}: {n}/{len(selection)}',flush=True)
        for h in handles:h.remove()
        assert sha(path)==entry['best_sha256']
        records[role]=model_records;save_json(HERE/f'{role}_cam_audit.json',dict(checkpoint=str(path),checkpoint_sha256=entry['best_sha256'],layers={s:name for s,(name,_) in layers.items()},records=model_records))
        del model;torch.cuda.empty_cache()
    with (HERE/'predictions_and_cam_audit.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_audits[0]));writer.writeheader();writer.writerows(all_audits)
    render(selection,records,entries)
    assert len(list((HERE/'comparisons').glob('*.png')))==len(selection)
    audit=dict(passed=True,started=start,finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),samples=len(selection),dates=len({r['origin_timestamp'][:10] for r in selection}),
        models=3,layers_per_model=3,overlays_generated=len(selection)*9,
        method='Absolute magnitude of scalar-regression Grad-CAM before ReLU; signed all-history maps and positive current-frame maps retained in NPZ',
        prediction_target='raw GHI(t+120) scalar; all4 historical images/GHI as input; display newest historical image at t',
        formula='alpha_k=spatial_mean(d yhat_120 / d A_k); signed_CAM=sum_k(alpha_k*A_k); display=minmax(abs(bilinear_upsample(current_frame_signed_CAM)))',
        teacher_gradient_path='eval model; all parameters requires_gradFalse; temporarily disable freeze_backbone no_grad wrapper; input requires_gradTrue; restore flag afterward; no optimizer/weight update',
        normalization='Each image/model/layer independently normalized; relative within-map magnitude, not comparable absolute importance across models',
        numerical_note='Gradient visualization uses math SDPA and disables opaque MHA inference fastpath; compared with stored fastpath batch predictions at rtol1e-3/atol0.1Wm2; gradient-enabled prediction also matches the same decomposed no-gradient forward within0.01Wm2',
        weather_selection='Image-color/texture candidate screening and assistant visual review; no meteorological labels; no forecast-error/CAM selection',
        max_prediction_deviation_Wm2=max(r['deviation_Wm2'] for r in all_audits),
        positive_feature_gradients_verified=True,checkpoint_hashes_unchanged=True,
        references=['https://arxiv.org/abs/1610.02391','https://github.com/jacobgil/pytorch-grad-cam/blob/master/tutorials/vision_transformers.md'])
    save_json(HERE/'audit.json',audit)
    print('COMPLETE '+json.dumps(audit,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
