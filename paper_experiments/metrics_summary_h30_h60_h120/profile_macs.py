#!/usr/bin/env python3
"""Forward convolution/matmul MACs; reuse measured batch1 FP32 latency."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from solar_kd.temporal_replacements import H60TransformerTeacher,H60LMPStudent


def main():
    torch.set_num_threads(2);torch.manual_seed(2026)
    catalog=json.loads((ROOT/'retained_models.json').read_text())
    measured=json.loads((HERE/'inference_benchmark.json').read_text())
    parameters=json.loads((HERE/'model_parameters.json').read_text())['models']
    assert measured['status']=='completed'
    x=torch.rand(1,4,3,256,256);z=torch.tensor([[400.,420.,430.,450.]])
    macs={};details={}
    was_fastpath=torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        for role in ('teacher','student'):
            entry=next(e for e in catalog if (e['role']=='teacher')==(role=='teacher'))
            folder=ROOT/entry['run_directory']
            cfg=json.loads((folder.parent.parent/'protocol.json').read_text())
            settings=dict(cfg[role+'_model']);settings.pop('model_type',None);settings['pretrained_backbone']=False
            model=(H60TransformerTeacher if role=='teacher' else H60LMPStudent)(**settings).eval()
            checkpoint=torch.load(ROOT/entry['best_checkpoint'],map_location='cpu',weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'],strict=True);del checkpoint
            # Math SDPA exposes both attention matmuls to the FLOP counter;
            # opaque inference Transformer fastpaths are disabled for counting.
            with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
                with FlopCounterMode(display=False) as counter:
                    prediction,_=model(x,z)
            assert prediction.shape==(1,1) and torch.isfinite(prediction).all()
            counts=counter.get_flop_counts()
            global_counts={str(op):int(value) for op,value in counts['Global'].items()}
            allowed={'aten.mm','aten.addmm','aten.bmm','aten.baddbmm','aten.convolution','aten._convolution'}
            assert set(global_counts)<=allowed,global_counts
            assert any('bmm' in op for op in global_counts) if role=='teacher' else True
            total=int(counter.get_total_flops());assert total%2==0
            macs[role]=total//2
            details[role]=dict(parameters=sum(p.numel() for p in model.parameters()),MACs=total//2,
                counted_FLOPs=total,operator_FLOPs=global_counts,
                top_level_module_MACs={name:int(sum(counts.get('H60TransformerTeacher.'+name if role=='teacher' else 'H60LMPStudent.'+name,{}).values())//2) for name,_ in model.named_children()})
            print(role,json.dumps(details[role]),flush=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(was_fastpath)
    rows=[]
    for entry in catalog:
        role='teacher' if entry['role']=='teacher' else 'student'
        row=next(r for r in measured['rows'] if r['horizon_min']==entry['horizon_min'] and r['role']==entry['role'] and r['batch_size']==1)
        count=next(r for r in parameters if r['horizon_min']==entry['horizon_min'] and r['role']==entry['role'])
        assert row['parameters']==count['total_parameters']==details[role]['parameters']
        rows.append(dict(horizon_min=entry['horizon_min'],role=entry['role'],model=row['model'],
            parameters_M=row['parameters']/1e6,MACs=macs[role],GMACs=macs[role]/1e9,
            batch1_median_latency_ms=row['CUDA_median_batch_latency_ms']))
    with (HERE/'model_complexity.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    metadata=dict(rows=rows,profile_details=details,MAC_definition='One multiply-accumulate = 2 counted FLOPs; conv, dense and attention matrix products only; excludes bias adds, normalization, activation, pooling, resizing and other elementwise operations',
        input_shapes=dict(images=[1,4,3,256,256],GHI=[1,4]),teacher_image_resolution=[224,224],student_image_resolution=[256,256],
        counting='PyTorch FlopCounterMode; math SDPA + disabled MHA inference fastpath for visible attention products; no backward',
        structural_equivalence='MACs profiled once per architecture; same model topology across30/60/120 and both student training variants',
        latency_environment=measured['environment'],source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'model_complexity.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    lines=['# 总参数量、MACs与推理延迟','','| 时距 | 模型 | 总参数量 (M) | MACs (G/样本) | 推理延迟 (ms/样本) |','|---|---|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['horizon_min']}min | {r['model']} | {r['parameters_M']:.3f} | {r['GMACs']:.3f} | {r['batch1_median_latency_ms']:.3f} |")
    lines+=['','参数量计入冻结DINOv2，不计仅训练时使用的OT投影器。1M=10^6参数，1G MACs=10^9次乘加；按1MAC≈2FLOPs换算。',
        '每个样本为4帧256×256图像和4个GHI值；教师内部缩放到224×224，学生保持256×256。MACs计卷积、线性投影、两次注意力矩阵乘法及两时序分支/融合/预测头，不计逐元素算子、池化、归一化与插值等。',
        '推理延迟沿用同一RTX4090（GPU4）FP32、关闭TF32、batch1的300次前向中位数；含模型内预处理，不含磁盘读取、CPU准备和CPU→GPU拷贝。',
        '为完整统计注意力MACs，仅在计数时使用数学SDPA并关闭MHA不透明快速路径；延迟来自原实际推理路径，不是该计数路径。MACs由对应架构统计，同结构的三个时距/两种学生训练方式复用同一数值。']
    (HERE/'model_complexity.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
