"""Fixed fold0/seed11 deployment probe. No selection by final-test quality."""
import json
import re
import shutil
import time
import traceback

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from common import ROOT,save_json,save_csv,metrics
from sequence_features import DEST,SCFG,FEATURES
from sequence_train import TRAIN,TinySequence,transform_camera,probabilities


class ExportSequence(nn.Module):
    """GlobalAveragePool is exactly the temporal mean used while training."""
    def __init__(self,model):
        super().__init__()
        self.net=nn.Sequential(model.conv,nn.AdaptiveAvgPool1d(1),nn.Flatten(),model.head)

    def forward(self,x): return self.net(x)


def main():
    torch.set_num_threads(SCFG['cpu_threads'])
    dest=DEST/'deployment';dest.mkdir(exist_ok=True)
    cache=np.load(DEST/'sequences.npz'); y=cache['labels'];groups=cache['subjects']
    split=json.loads((TRAIN/'splits.json').read_text())[0]
    tr,va,te=[np.array(split[k+'_indices']) for k in ['train','validation','test']]
    ci=tr[np.linspace(0,len(tr)-1,min(128,len(tr)),dtype=int)]
    np.save(dest/'calibration_indices.npy',ci)
    support=(ROOT/'references/ESP-DL_operator_support_state.md').read_text(encoding='utf-8')
    supported=set(re.findall(r'^\| (\w+)\[',support,re.M))
    results=[]
    for name in ['A_seq','C_seq']:
        saved=torch.load(TRAIN/f'{name}_fold0_seed11.pt',map_location='cpu',weights_only=False)
        x=torch.tensor(transform_camera(cache['camera'],saved['normalizer_mean'],saved['normalizer_std']))
        model=TinySequence();model.load_state_dict(saved['state_dict']);model.eval()
        exported=ExportSequence(model).eval();sample=x[ci[:1]]
        path=dest/f'{name}.onnx'
        torch.onnx.export(exported,sample,str(path),input_names=['camera_sequence'],output_names=['logits'],
                          opset_version=18,dynamo=False)
        graph=onnx.load(path);onnx.checker.check_model(graph)
        ops=sorted({n.op_type for n in graph.graph.node})
        ort_session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
        # Parity on all 486 real windows, no use of test scores for graph decisions.
        logits=np.concatenate([ort_session.run(None,{'camera_sequence':x[i:i+1].numpy()})[0] for i in range(len(x))])
        op=torch.tensor(logits).softmax(-1)[:,1].numpy();fp=probabilities(model,x)
        assert abs(op-fp).max()<1e-5
        with torch.no_grad():
            for _ in range(10):model(sample)
            times=[]
            for _ in range(100):
                t=time.perf_counter();model(sample);times.append((time.perf_counter()-t)*1000)
        r=dict(model=name,fold=0,seed=11,parameters=sum(p.numel() for p in model.parameters()),
            onnx_bytes=path.stat().st_size,operators=ops,unsupported_in_reviewed_table=sorted(set(ops)-supported),
            onnx_max_probability_abs_diff=float(abs(op-fp).max()),
            float_metrics=metrics(y[te],fp[te]>=saved['threshold']),threshold=saved['threshold'],
            cpu_timing_ms=dict(median=float(np.median(times)),p95=float(np.quantile(times,.95)),iterations=100,warmup=10),
            measured_platform='Windows laptop CPU; PyTorch float32; 4 threads; precomputed normalized input',
            excludes='capture, detector, landmarks, geometry, normalization, waiting for 30s history',
            input_shape=list(sample.shape),input_float32_bytes=sample.numel()*sample.element_size(),
            raw_value_float32_bytes=150*len(FEATURES)*4,raw_mask_bool_bytes=150*len(FEATURES),
            board_tested=False,board_latency_ms=None,board_peak_ram_bytes=None,
            model_peak_working_ram_bytes=None,full_system_peak_ram_bytes=None)
        try:
            from esp_ppq.api import espdl_quantize_onnx
            from esp_ppq.executor import TorchExecutor
            if r['unsupported_in_reviewed_table']:raise RuntimeError('Unreviewed ONNX operators')
            inp=dest/f'{name}_quantizer_input.onnx';shutil.copyfile(path,inp)
            loader=DataLoader(TensorDataset(x[ci]),batch_size=1,shuffle=False)
            q=espdl_quantize_onnx(onnx_import_file=str(inp),espdl_export_file=str(dest/f'{name}.espdl'),
                calib_dataloader=loader,calib_steps=len(ci),input_shape=list(sample.shape),inputs=[sample],
                target='esp32p4',quant_type='w8a8',collate_fn=lambda b:b[0],device='cpu',
                error_report=True,export_test_values=True,verbose=0)
            ex=TorchExecutor(graph=q,device='cpu')
            with torch.no_grad():
                qp=np.array([float(ex.forward(x[i:i+1])[0].softmax(-1)[0,1]) for i in te])
            r.update(espdl_status='exported_and_cpu_simulated',espdl_bytes=(dest/f'{name}.espdl').stat().st_size,
                calibration_windows=len(ci),calibration_subjects=sorted(map(int,set(groups[ci]))),
                int8_metrics=metrics(y[te],qp>=saved['threshold']),
                int8_probability_mean_abs_diff=float(abs(qp-fp[te]).mean()),
                int8_probability_max_abs_diff=float(abs(qp-fp[te]).max()),
                changed_predictions=int(np.sum((qp>=saved['threshold'])!=(fp[te]>=saved['threshold']))))
            torch.save(q,dest/f'{name}_ppq_graph.pt')
            save_csv(dest/f'{name}_int8_predictions.csv',[dict(index=int(i),label=int(y[i]),
                float_probability=float(fp[i]),int8_probability=float(p)) for i,p in zip(te,qp)])
            info=(dest/f'{name}.info').read_text(encoding='utf-8')
            match=re.search(r'%camera_sequence\[INT8, ([0-9x]+)\], exponents: \[(-?\d+)\]',info)
            if not match:raise RuntimeError('Cannot read actual ESPDL input layout/exponent')
            shape=list(map(int,match.group(1).split('x')));exponent=int(match.group(2))
            save_json(dest/f'{name}_inference_contract.json',dict(
                raw_features=FEATURES,window_seconds=30,sampling_hz=5,samples=150,
                temporal_rule='Latest past frame; age <=0.1s; full history; same missingness/window gates as extraction',
                normalizer_mean=saved['normalizer_mean'].tolist(),normalizer_std=saved['normalizer_std'].tolist(),
                missing_rule='missing mask=1; replace missing value by training mean -> normalized zero',
                source_channel_order=FEATURES+[k+'_missing' for k in FEATURES],
                onnx_shape=[1,4,150],onnx_layout='NCT; T oldest to newest; channels = 2 normalized EAR + 2 missing flags',
                espdl_input_shape=shape,espdl_input_exponent=exponent,
                espdl_input_layout='NCT' if shape==[1,4,150] else 'NTC' if shape==[1,150,4] else 'inspect_info',
                quantize='q=clip(round_half_to_even(real_input / 2**input_exponent),-128,127)',
                output='2 quantized logits low/high; dequantize by output exponent, softmax, threshold',
                threshold=saved['threshold'],requires_eeg=False,board_verified=False))
        except Exception as ex:
            r.update(espdl_status='blocked',error=f'{type(ex).__name__}: {ex}')
            (dest/f'{name}_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        results.append(r);save_json(dest/'results.json',results)
        print(json.dumps(r,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
