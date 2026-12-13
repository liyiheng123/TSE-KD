#!/usr/bin/env python3
"""Measure retained checkpoints sequentially on one GPU; no training."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HDF5_USE_FILE_LOCKING','FALSE')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import h5py
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from solar_kd.temporal_replacements import H60TransformerTeacher,H60LMPStudent

LABELS={'teacher':'监督教师','supervised_student_shuffle':'随机采样监督学生','full_kd_student_shuffle':'随机采样完整蒸馏学生'}


def save_json(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--single-iterations',type=int,default=100)
    parser.add_argument('--batch-iterations',type=int,default=20)
    args=parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.manual_seed(2026)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    device=torch.device('cuda:0');props=torch.cuda.get_device_properties(device)
    catalog=json.loads((ROOT/'retained_models.json').read_text())
    first=ROOT/catalog[0]['run_directory'];cfg=json.loads((first.parent.parent/'protocol.json').read_text())
    with h5py.File(cfg['dataset'],'r',locking=False) as f:
        ix=np.asarray(cfg['splits']['test']['indices'][:128])
        pixels=f['test/image_log'][:int(ix[-1])+1][ix]
        ghi=f['test/irradiance_log'][:int(ix[-1])+1][ix].astype(np.float32)
    # Match loader/move: chronological history, original BGR, FP32 [0,1].
    images=torch.from_numpy(np.ascontiguousarray(pixels[:,::-1].transpose(0,1,4,2,3))).to(device=device,dtype=torch.float32).div_(255)
    history=torch.from_numpy(np.ascontiguousarray(ghi[:,::-1])).to(device)
    torch.cuda.synchronize()
    environment=dict(started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=props.name,total_memory_bytes=props.total_memory,
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),
        gpu_driver=subprocess.check_output(['nvidia-smi','--query-gpu=index,driver_version','--format=csv,noheader'],text=True).strip(),
        precision='FP32; autocast off; TF32 off',mode='eval + torch.inference_mode',
        batch_sizes=[1,128],warmup_iterations_per_batch=args.warmup,rounds=args.rounds,
        iterations_per_round=dict(batch1=args.single_iterations,batch128=args.batch_iterations),
        timing='CUDA events per forward; synchronization after each measured round; wall-clock round throughput also recorded',
        included='full model forward including teacher resize256->224, image normalization, four-frame visual encoder, both temporal branches, fusion, residual head',
        excluded='HDF5 I/O, CPU preprocessing, H2D transfer, input scaling /255, checkpoint loading, distillation losses/projectors',
        input_source=dict(dataset=cfg['dataset'],split='test',h5_indices=ix.tolist(),images_shape=list(images.shape),history_shape=list(history.shape)),
        model_comparison='Nine checkpoints on the same single GPU, same inputs/settings; no claim of deployment end-to-end latency or speedup on other hardware')
    rows,raw_rounds=[],[]
    for entry in catalog:
        folder=ROOT/entry['run_directory'];role='teacher' if entry['role']=='teacher' else 'student'
        settings=dict(json.loads((folder.parent.parent/'protocol.json').read_text())[role+'_model'])
        settings.pop('model_type',None);settings['pretrained_backbone']=False
        model=(H60TransformerTeacher if role=='teacher' else H60LMPStudent)(**settings)
        checkpoint=torch.load(ROOT/entry['best_checkpoint'],map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True);del checkpoint
        model=model.eval().to(device)
        parameters=sum(p.numel() for p in model.parameters())
        for batch in (1,128):
            x,z=images[:batch],history[:batch]
            iterations=args.single_iterations if batch==1 else args.batch_iterations
            durations=[];wall_rates=[];round_medians=[]
            with torch.inference_mode():
                for _ in range(args.warmup):prediction,_=model(x,z)
                assert prediction.shape==(batch,1) and torch.isfinite(prediction).all()
                torch.cuda.synchronize()
                for repeat in range(args.rounds):
                    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(iterations)]
                    torch.cuda.synchronize();begin=time.perf_counter()
                    for start,end in events:
                        start.record();prediction,_=model(x,z);end.record()
                    torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                    values=[start.elapsed_time(end) for start,end in events]
                    durations.extend(values);wall_rates.append(iterations*batch/elapsed)
                    round_medians.append(float(np.median(values)))
                    raw_rounds.append(dict(horizon_min=entry['horizon_min'],role=entry['role'],batch_size=batch,
                        repeat=repeat+1,CUDA_forward_ms=values,wall_elapsed_seconds=elapsed,wall_samples_per_second=wall_rates[-1]))
            mean=float(np.mean(durations));median=float(np.median(durations))
            row=dict(horizon_min=entry['horizon_min'],role=entry['role'],model=LABELS[entry['role']],parameters=parameters,
                batch_size=batch,precision='FP32',CUDA_mean_batch_latency_ms=mean,CUDA_median_batch_latency_ms=median,
                CUDA_p95_batch_latency_ms=float(np.quantile(durations,.95)),CUDA_amortized_ms_per_sample=mean/batch,
                CUDA_samples_per_second=1000*batch/mean,wall_samples_per_second=float(np.mean(wall_rates)),
                round_median_min_ms=float(min(round_medians)),round_median_max_ms=float(max(round_medians)),
                best_checkpoint=entry['best_checkpoint'])
            rows.append(row)
            save_json(HERE/'inference_benchmark.json',dict(status='running',environment=environment,rows=rows,rounds=raw_rounds))
            print('BENCHMARK '+json.dumps(row,ensure_ascii=False),flush=True)
        del model,prediction
        torch.cuda.empty_cache()
    environment['finished']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    save_json(HERE/'inference_benchmark.json',dict(status='completed',environment=environment,rows=rows,rounds=raw_rounds))
    with (HERE/'inference_benchmark.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 当前九个模型的推理速度实测','','同一张GPU，FP32，关闭TF32，eval + inference_mode。输入为4帧256×256图像及4个GHI历史值；教师在模型内缩放至224×224，学生保留256×256。','',
        '仅计模型前向，包含模型内部缩放/归一化；不含磁盘I/O、CPU准备、CPU→GPU拷贝和蒸馏模块。每个模型/批大小先预热20次，测3轮：batch1每轮100次，batch128每轮20次。',
        '', '| 时距 | 模型 | batch1中位延迟 (ms) | batch1 P95 (ms) | batch128平均批延迟 (ms) | batch128吞吐量 (样本/s) |', '|---|---|---:|---:|---:|---:|']
    for entry in catalog:
        same=[r for r in rows if r['horizon_min']==entry['horizon_min'] and r['role']==entry['role']]
        a=next(r for r in same if r['batch_size']==1);b=next(r for r in same if r['batch_size']==128)
        lines.append(f"| {entry['horizon_min']}min | {a['model']} | {a['CUDA_median_batch_latency_ms']:.3f} | {a['CUDA_p95_batch_latency_ms']:.3f} | {b['CUDA_mean_batch_latency_ms']:.3f} | {b['CUDA_samples_per_second']:.1f} |")
    lines+=['',f"硬件：{props.name}，物理GPU{environment['physical_gpu']}；PyTorch {torch.__version__}，CUDA {torch.version.cuda}。",'',
        'CUDA吞吐量=批大小÷平均GPU批延迟；整轮墙钟吞吐量另存CSV/JSON。batch128的摊销单样本时间不能当作batch1在线延迟。',
        '同类模型在30/60/120min下结构相同，监督/蒸馏学生结构相同；小幅测速差异可能来自运行波动，不能认定权重训练方式改变了速度。参数压缩比例也不等于延迟加速比例。']
    (HERE/'inference_benchmark.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE: inference_benchmark.csv/json/md',flush=True)


if __name__=='__main__':main()
