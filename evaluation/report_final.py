"""Generate an auditable Chinese report from a completed frozen test run.
Run from project root: python -B -m evaluation.report_final
Only reads completed result JSON and training histories; no model loading.
"""
from pathlib import Path
import argparse
import csv
import io
import json
import math
import hashlib
import tempfile

ROOT = Path(__file__).resolve().parent.parent
SCANS = ('054','058','062','063','071','079','093','095','098')
NAMES = ('A','B','C')
TRAIN = {'A': 'exp_yolo9', 'BC': 'exp_yolo3', 'B': 'exp_resnet18', 'C': 'exp_deit_tiny'}
EXPECTED = {'kind':'MEASURED_MODEL','split':'test','full_split':True,'images':450,
            'total_split_images':450,'imgsz':960,'fixed_detector_conf':.25,
            'AP_detection_conf_floor':.001,'geometry_iou':.5,'nms_iou':.7,
            'max_detections_per_image':30}

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def validate(root, folder):
    status = read_json(folder/'status.json')
    data = read_json(folder/'results.json')
    require(status['state']=='completed', 'Only a completed run can be reported')
    cfg = data['config']
    require(cfg == status['config'], 'Result/status configurations differ')
    require(all(cfg.get(k)==v for k,v in EXPECTED.items()), 'Not the full frozen measured test protocol')
    require(set(data['models'])==set(NAMES), 'Three pipelines required')
    prov = cfg['checkpoint_provenance']
    mf = folder.parent/'frozen_test_manifest.json'
    require(hashlib.sha256(mf.read_bytes()).hexdigest()==prov['manifest_sha256'],
            'Frozen manifest hash differs')
    require(read_json(mf)==prov['manifest'], 'Manifest differs from results')
    manifest = prov['manifest']['checkpoints']
    require(set(manifest)==set(TRAIN) and set(cfg['checkpoints'])==set(TRAIN),
            'Four checkpoints required')
    training = {}
    for k, name in TRAIN.items():
        info = manifest[k]
        require(cfg['checkpoints'][k]['sha256']==info['sha256'], 'Checkpoint hash mismatch: '+k)
        rel = Path(info['path'])
        expected = Path('training')/'runs'/name/('weights/best.pt' if k in ('A','BC') else 'best.pt')
        require(rel==expected, 'Unexpected checkpoint path: '+str(rel))
        run = root/'training'/'runs'/name
        marker = run/'scrubrelay_run.json'
        require(hashlib.sha256(marker.read_bytes()).hexdigest()==info['marker_sha256'],
                'Training marker changed: '+k)
        m = read_json(marker)
        require(m==info['training'] and m.get('status')=='complete'
                and m.get('dataset')=='prepared_centered_20261223', 'Incomplete training: '+k)
        if k in ('A','BC'):
            with (run/'results.csv').open(encoding='utf-8-sig',newline='') as f:
                h=[{a.strip():b.strip() for a,b in row.items()} for row in csv.DictReader(f)]
            epochs=[int(row['epoch']) for row in h]
            require(epochs==list(range(1,len(h)+1)) and 1<=len(h)<=50, 'Invalid detector epoch history: '+k)
        else:
            h=read_json(run/'history.json')
            require([row['epoch'] for row in h]==list(range(1,len(h)+1))
                   and len(h)==m['epochs_trained'] and 1<=len(h)<=30, 'Invalid classifier history: '+k)
            require(max(row['val_accuracy'] for row in h)==m['best_val_accuracy'], 'Best validation history mismatch: '+k)
        training[k]=(m,h)
    counts=[]
    for n,m in data['models'].items():
        op=m['operating']
        require(op['frames']==450, 'Wrong frame count: '+n)
        require(set(op['per_class_operating'])==set(SCANS) and set(m['AP']['by_class'])==set(SCANS), 'Wrong classes')
        require(sum(x['gt'] for x in op['per_class_operating'].values())==op['gt'], 'Class support mismatch')
        require(sum(x['gt'] for x in m['strata']['gt_visible_area'].values())==op['gt'], 'Size support mismatch')
        counts.append(op['gt'])
    require(len(set(counts))==1 and counts[0]>0, 'Inconsistent GT totals')
    require(data['models']['B']['operating']['localization_geometry']==
            data['models']['C']['operating']['localization_geometry'], 'B/C shared geometry differs')
    return data,training

def display(x, unit):
    if x is None:
        return '—'
    if isinstance(x,(int,float)) and not math.isfinite(x):
        raise ValueError('Non-finite metric')
    if unit=='ratio':
        return f'{100*x:.2f}%'
    if unit=='count':
        return str(int(x))
    return f'{x:.3f}'

def render(data, training):
    lines=['# ScrubRelay 正式测试报告','',
           '仅汇总已完成、预先冻结权重与参数的 450 张测试图；三方案共享测试场景。','',
           'A：九分类 YOLO26n-seg；B：三分类 YOLO26n-seg + ResNet18；C：与 B 共享前端 + DeiT-Tiny。','',
           '固定检测置信度 0.25、几何匹配 IoU 0.5；AP 使用 0.001 排名阈值及原始像素掩膜。比例均以百分数显示；— 表示无样本或未定义。','']
    rows=[]
    def section(title,scope,group,items):
        lines.extend(['## '+title,'','| 指标 | A | B | C |','|---|---:|---:|---:|'])
        for label,metric,unit,values in items:
            lines.append('| '+label+' | '+' | '.join(display(values[n],unit) for n in NAMES)+' |')
            for n,v in values.items():
                rows.append((n,scope,group,metric,unit,v))
        lines.append('')
    def values(getter):
        return {n:getter(data['models'][n],n) for n in NAMES}
    fields=[('真值器械数','gt','count'),('保留预测数','pred','count'),('正确类别匹配数','correct','count'),
            ('几何匹配数','matched','count'),('错类别数','wrong','count'),('漏检数','miss','count'),
            ('未匹配预测数','unmatched_pred','count'),('主要端到端成功率','e2e_success_rate','ratio'),
            ('精确率','precision','ratio'),('F1','f1','ratio'),('Macro F1','macro_f1','ratio'),
            ('几何召回率','geometry_recall','ratio'),('匹配后分类正确率','classification_given_match','ratio'),
            ('额外预测惩罚后的准确率','e2e_union_accuracy','ratio'),('匹配掩膜平均 IoU','matched_mask_mean_iou','ratio')]
    items=[(l,k,u,values(lambda m,n:m['operating'][k])) for l,k,u in fields]
    items += [(l,k,'ratio',values(lambda m,n:m['AP'][k])) for l,k in [('Mask AP50','mask_AP50'),('Mask AP50:95','mask_AP50_95')]]
    section('总体成绩','overall','all',items)
    for scan in SCANS:
        section('器械 '+scan,'class',scan,[(l,k,u,values(lambda m,n:m['operating']['per_class_operating'][scan][k]))
                    for l,k,u in [('真值数','gt','count'),('正确类别召回率','recall','ratio'),('精确率','precision','ratio'),('F1','f1','ratio'),('几何召回率','geometry_recall','ratio')]]
                +[(l,k,'ratio',values(lambda m,n:m['AP']['by_class'][scan][k])) for l,k in [('Mask AP50','AP50'),('Mask AP50:95','AP50_95')]])
    sizes={'small':'小（<1024 像素）','medium':'中（1024–9215 像素）','large':'大（≥9216 像素）'}
    for size,label in sizes.items():
        section('器械可见面积：'+label,'size',size,[(l,k,u,values(lambda m,n:m['strata']['gt_visible_area'][size][k]))
                for l,k,u in [('真值数','gt','count'),('正确类别召回率','correct_class_recall','ratio'),('几何召回率','geometry_recall','ratio'),('匹配平均 IoU','mean_matched_iou','ratio')]])
    for group in data['models']['A']['strata']['frame_groups']:
        section('场景分组：'+group,'scene',group,[(l,k,u,values(lambda m,n:m['strata']['frame_groups'][group][k]))
                for l,k,u in [('场景数','frames','count'),('真值数','gt','count'),('端到端成功率','e2e_success_rate','ratio'),('精确率','precision','ratio'),('F1','f1','ratio')]])
    for key,title in [('localization_geometry','几何匹配定位'),('localization_correct_class','正确类别定位')]:
        section(title,'localization',key,[(l,k,u,values(lambda m,n:m['operating'][key][k]))
            for l,k,u in [('有效定位数','count','count'),('全体真值覆盖率','coverage','ratio'),('条件平均误差 mm','mae_mm','mm'),
                            ('条件均方根误差 mm','rmse_mm','mm'),('条件中位误差 mm','median_mm','mm'),('条件 P95 误差 mm','p95_mm','mm')]])
    lat=data['latency']
    items=[('热启动计时帧数','warm_count','count',values(lambda m,n:lat['summary'][n]['warm_count'])),
           ('首次调用总耗时 ms（不含加载）','first_pipeline_ms','ms',values(lambda m,n:lat['summary'][n]['first_call']['pipeline_ms']))]
    for name,label in [('pipeline_ms','整条流水线'),('detector_ms','检测'),('crop_ms','裁剪'),('classifier_ms','细分类'),('xyz_ms','定位')]:
        for stat,sl in [('mean','平均'),('median','中位'),('p95','P95')]:
            items.append((label+sl+' ms',name+'_'+stat,'ms',values(lambda m,n:(lat['summary'][n]['warm'][name] or {}).get(stat))))
    section('推理延迟（CUDA 同步；不含磁盘读取）','latency','warm',items)
    lines += ['## 分类器真值裁剪独立审计（不是端到端成绩）','','|方案|真值裁剪数|全九类准确率|已知真实粗类别时的准确率|','|---|---:|---:|---:|']
    for n,v in data['classifier_GT_crop_oracle_audit'].items():
        lines.append('| '+n+' | '+str(v['crops'])+' | '+display(v['global_accuracy'],'ratio')+' | '+display(v['true_coarse_gated_accuracy'],'ratio')+' |')
        for k in ('global_accuracy','true_coarse_gated_accuracy','crops'):
            rows.append((n,'GT_crop','all',k,'count' if k=='crops' else 'ratio',v[k]))
    lines+=['','## 配对场景自助抽样 95% 区间','','差值为后方案减前方案，比例指标差值用百分点；MAE 单位 mm。区间包含零不等于证明两者等价。','',
             '| 配对 | 指标 | 估计 | 95% 区间 |','|---|---|---:|---|']
    boot=data['paired_frame_bootstrap']
    for pair,metric_map in boot['paired_differences'].items():
        for k in ('e2e_success_rate','f1','macro_f1','localization_geometry_coverage','localization_geometry_mae_mm'):
            v=metric_map[k]; u='mm' if k.endswith('_mm') else 'ratio'; ci=v['ci95']
            lines.append('| '+pair+' | '+k+' | '+display(v['estimate'],u)+' | '+('—' if ci is None else ' ~ '.join(display(x,u) for x in ci))+' |')
            for stat,x in [('estimate',v['estimate']),('ci95_lower',ci[0] if ci else None),('ci95_upper',ci[-1] if ci else None)]:
                rows.append((pair,'paired_ci','all',k+'_'+stat,u,x))
    lines+=['','## 训练过程（验证集，非测试成绩）','','| 模型 | 实际训练轮数 | 验证集历史最好值 | 末轮验证值 |','|---|---:|---|---|']
    history=[]
    for k,(marker,h) in training.items():
        if k in ('A','BC'):
            key='metrics/mAP50-95(M)'
            v=[float(x[key]) for x in h]
            label='Mask mAP50:95'
            for row in h:
                for f in ('train/box_loss','train/seg_loss','train/cls_loss','val/box_loss','val/seg_loss','val/cls_loss','metrics/mAP50(M)',key):
                    history.append((k,int(row['epoch']),f,float(row[f])))
        else:
            v=[x['val_accuracy'] for x in h]; label='分类准确率'
            for row in h:
                for f in ('train_loss','train_accuracy','val_loss','val_accuracy','seconds'):
                    history.append((k,row['epoch'],f,row[f]))
        lines.append(f'| {TRAIN[k]} | {len(h)} | {label} {display(max(v),"ratio")} | {display(v[-1],"ratio")} |')
    lines+=['','检测器的历史最好指标不一定对应选定 checkpoint；续训后 CSV 时间字段可能重置，不把末轮 time 当作全部壁钟耗时。','',
            '## 结论边界','',
            '- 仅为同九种扫描样本的闭集合成场景对照；不能声称真实手术室、未见器械或不同厂家的泛化能力。',
            '- B/C 的几何前端共享，细分类差异须与端到端结果及真值裁剪审计一起观察。',
            '- 可见面积依据真实掩膜像素；空桶不计为零分；重叠标记表示场景生成意图，不是实测遮挡率。',
            '- 定位是模拟深度下的可见表面中心，不是物体质心或抓取姿态；误差只统计有效匹配，必须同时比较覆盖率。',
            '- 单次固定训练种子；场景配对区间反映测试样本变化，不是多次模型训练方差；不据测试集调参。',
            '- 延迟见 benchmark.json：批量 1 场景、ROI 批量分类、热启动同步 GPU，首次调用不是独立进程启动。',
            '- 失败案例详见 failures.csv、per_instance.csv、各方案 confusion_*.csv 和 previews/。20 mm 是筛查阈值而非临床容限。','']
    return '\n'.join(lines),rows,history

def csv_body(header,rows):
    out=io.StringIO(newline='')
    w=csv.writer(out);w.writerow(header);w.writerows(rows)
    return out.getvalue()

def generate(root, folder):
    data,training=validate(root,folder)
    md,metrics,hist=render(data,training)
    outputs={'REPORT.md':md,
             'report_metrics.csv':csv_body(('pipeline','scope','group','metric','unit','value'),metrics),
             'report_training.csv':csv_body(('model','epoch','metric','value'),hist)}
    require(not any((folder/name).exists() for name in outputs),'Report already exists; refusing overwrite')
    for name,body in outputs.items():
        with (folder/name).open('x',encoding='utf-8-sig',newline='') as f:
            f.write(body)
    return sorted(outputs)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    folder=ROOT/'evaluation'/'runs'/'final_abc'
    print(', '.join(generate(ROOT,folder)))

if __name__=='__main__':
    main()
