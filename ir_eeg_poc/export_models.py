"""Static ONNX and actual ESP-PPQ esp32p4 w8a8 export, CPU evaluation.
Representative fold/seed fixed before looking at test results.
"""
import argparse, traceback, shutil, re
import torch, onnx, onnxruntime as ort
from torch.utils.data import DataLoader, TensorDataset
from common import *
from models import TinyCamera
from train import probabilities

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    torch.set_num_threads(CFG['cpu_threads']); start=time.perf_counter()
    source=OUT/('smoke_training' if args.smoke else 'training')
    dest=OUT/('smoke_export' if args.smoke else 'deployment'); dest.mkdir(exist_ok=True)
    cache=np.load(OUT/('windows_smoke.npz' if args.smoke else 'windows.npz'))
    x=torch.from_numpy(cache['images'].astype('float32')/255); y=cache['labels']; groups=cache['subjects']
    split=json.loads((source/'splits.json').read_text())[0]; tr=np.array(split['train_indices']); va=np.array(split['validation_indices']); te=np.array(split['test_indices'])
    # Uniform deterministic sampling across train windows, no val/test calibration.
    ci=tr[np.linspace(0,len(tr)-1,min(128,len(tr)),dtype=int)]
    np.save(dest/'calibration_indices.npy',ci); np.save(dest/'input_train_example.npy',x[ci[0]:ci[0]+1].numpy())
    results=[]
    for name in ['A','C']:
        t=time.perf_counter(); seed=CFG['training_seeds'][0]; ckpt=source/f'{name}_fold0_seed{seed}.pt'
        saved=torch.load(ckpt,map_location='cpu',weights_only=False)
        model=TinyCamera(saved['mean'],saved['std']); model.load_state_dict(saved['state_dict']); model.eval()
        path=dest/f'{name}.onnx'; sample=x[ci[0]:ci[0]+1]
        torch.onnx.export(model,sample,str(path),input_names=['frames'],output_names=['logits'],opset_version=18,dynamo=False)
        graph=onnx.load(path); onnx.checker.check_model(graph)
        ops=sorted({n.op_type for n in graph.graph.node}); supported={'Sub','Div','Conv','Relu','GlobalAveragePool','Flatten','Gemm','Constant','Identity','Reshape'}
        unknown=sorted(set(ops)-supported)
        session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']); logits=[]
        for i in te: logits.append(session.run(None,{'frames':x[i:i+1].numpy()})[0][0])
        logits=np.array(logits); prob=torch.from_numpy(logits).softmax(-1)[:,1].numpy(); original=probabilities(model,x[te])
        r=dict(model=name,fold=0,seed=seed,window_seconds=CFG['window_seconds'],threshold=saved['threshold'],
               parameters=sum(p.numel() for p in model.parameters()),onnx_bytes=path.stat().st_size,
               onnx_opset=18,onnx_operators=ops,unsupported_against_reviewed_table=unknown,
               onnx_probability_max_abs_diff=float(abs(prob-original).max()),float_metrics=metrics(y[te],prob>=saved['threshold']),
               target='esp32p4',quant_type='w8a8',calibration_windows=len(ci),calibration_subjects=sorted(map(int,set(groups[ci]))),
               board_tested=False,board_latency_ms=None,board_peak_ram_bytes=None,face_detector_tested_on_board=False)
        save_json(dest/f'{name}_inference_contract.json',dict(input_shape=[1,CFG['frames_per_window'],CFG['image_size'],CFG['image_size']],
            onnx_layout='NCHW',pixel_range=[0.,1.],image_conversion='grayscale uint8 / 255; mean/std embedded in graph',
            frame_offsets_seconds=((np.arange(CFG['frames_per_window'])+.5)*CFG['window_seconds']/CFG['frames_per_window']).tolist(),
            output='2 logits low/high; softmax externally; high if probability >= threshold',threshold=saved['threshold'],
            crop_mode=CFG['crop_mode'],crop_expansion=1.25,observe_seconds=CFG['window_seconds'],
            espdl_layout_note='Inspect .info input shape; ESP exporter normally changes Conv tensors to NHWC. Do not feed NCHW into a NHWC board tensor.'))
        with torch.no_grad():
            for _ in range(10): model(sample)
            times=[]
            for _ in range(100):
                t0=time.perf_counter(); model(sample); times.append((time.perf_counter()-t0)*1000)
        r['cpu_float_single_window_ms']=dict(median=float(np.median(times)),p95=float(np.quantile(times,.95)),iterations=100,
                                          excludes='capture,face_detection,crop,resize,waiting_for_5s_window')
        try:
            if unknown: raise RuntimeError('Operator support requires review: '+str(unknown))
            from esp_ppq.api import espdl_quantize_onnx
            from esp_ppq.executor import TorchExecutor
            candidates=[]; profile_checks=[]; float_val=probabilities(model,x[va])
            for profile in CFG['deployment_profiles']:
                pd=dest/profile; pd.mkdir(exist_ok=True)
                external=profile=='external_normalization'
                px=(x-saved['mean'])/saved['std'] if external else x
                pm=model.net if external else model
                pp=pd/f'{name}.onnx'
                torch.onnx.export(pm,px[ci[0]:ci[0]+1],str(pp),input_names=['frames'],output_names=['logits'],opset_version=18,dynamo=False)
                onnx.checker.check_model(onnx.load(pp))
                ps=ort.InferenceSession(str(pp),providers=['CPUExecutionProvider'])
                pl=np.concatenate([ps.run(None,{'frames':px[i:i+1].numpy()})[0] for i in va])
                ppb=torch.from_numpy(pl).softmax(-1)[:,1].numpy(); pdiff=float(abs(ppb-float_val).max())
                if pdiff>1e-5: raise RuntimeError(f'{profile}: ONNX parity failed {pdiff}')
                profile_checks.append(dict(profile=profile,onnx_validation_max_probability_diff=pdiff,
                                           operators=sorted({n.op_type for n in onnx.load(pp).graph.node})))
                # ESP-PPQ modifies its import file; preserve the source ONNX.
                import_file=pd/f'{name}_quantizer_input.onnx'; shutil.copyfile(pp,import_file)
                loader=DataLoader(TensorDataset(px[ci]),batch_size=1,shuffle=False)
                q=espdl_quantize_onnx(onnx_import_file=str(import_file),espdl_export_file=str(pd/f'{name}.espdl'),
                    calib_dataloader=loader,calib_steps=len(ci),input_shape=list(sample.shape),inputs=[px[ci[0]:ci[0]+1]],
                    target='esp32p4',quant_type='w8a8',collate_fn=lambda batch:batch[0],device='cpu',
                    error_report=True,export_test_values=True,verbose=0)
                ex=TorchExecutor(graph=q,device='cpu')
                with torch.no_grad():
                    vp=np.array([float(ex.forward(px[i:i+1])[0].softmax(-1)[0,1]) for i in va])
                mae=float(abs(vp-float_val).mean())
                torch.save(q,pd/f'{name}_ppq_graph.pt')
                candidates.append((mae,profile,q,px))
            candidates.sort(key=lambda v:(v[0],v[1])); mae,profile,quant,px=candidates[0]
            r['deployment_profile']=profile
            r['profile_validation_comparison']=[dict(profile=v[1],probability_mae=v[0]) for v in candidates]
            r['profile_selection']='minimum_validation_probability_mae; no test labels used'
            r['profile_onnx_checks']=profile_checks
            selected=dest/profile
            for extension in ['espdl','info','json']:
                shutil.copyfile(selected/f'{name}.{extension}',dest/f'{name}.{extension}')
            contract=json.loads((dest/f'{name}_inference_contract.json').read_text())
            contract.update(dict(deployment_profile=profile,train_mean=saved['mean'],train_std=saved['std'],
                                 board_preprocess='z=(gray_uint8/255 - train_mean)/train_std; quantize z with input exponent' if profile=='external_normalization' else 'gray_uint8/255; quantize with input exponent',
                                 selected_onnx=str((selected/f'{name}.onnx').relative_to(ROOT))))
            contract['root_onnx_pixel_range']=contract.pop('pixel_range')
            contract['selected_onnx_input_values']='(gray/255 - train_mean)/train_std' if profile=='external_normalization' else 'gray/255'
            text_info=(dest/f'{name}.info').read_text(encoding='utf-8')
            match=re.search(r'%frames\[INT8, ([0-9x]+)\], exponents: \[(-?\d+)\]',text_info)
            if not match: raise RuntimeError('Cannot inspect ESP-DL INT8 input contract')
            actual_shape=list(map(int,match.group(1).split('x'))); exponent=int(match.group(2))
            contract.update(dict(espdl_input_shape=actual_shape,espdl_input_dtype='int8',espdl_input_exponent=exponent,
                espdl_input_layout='NCHW' if actual_shape==[1,CFG['frames_per_window'],CFG['image_size'],CFG['image_size']] else 'NHWC' if actual_shape==[1,CFG['image_size'],CFG['image_size'],CFG['frames_per_window']] else 'inspect_info',
                espdl_input_quantization='clip(np.rint(real_input / 2**exponent), -128, 127)'))
            converted_ops=sorted(set(re.findall(r'= (\w+)\[',text_info)))
            r['espdl_operators']=converted_ops
            if set(converted_ops)-supported-{'Transpose'}: raise RuntimeError('Unreviewed ESPDL operators')
            save_json(dest/f'{name}_inference_contract.json',contract)
            r['selected_deployment_onnx_bytes']=(selected/f'{name}.onnx').stat().st_size
            executor=TorchExecutor(graph=quant,device='cpu'); probs=[]
            with torch.no_grad():
                for i in te:
                    out=executor.forward(px[i:i+1])[0]; probs.append(float(out.softmax(-1)[0,1]))
            probs=np.array(probs); pred=probs>=saved['threshold']
            r.update(dict(espdl_status='exported_and_cpu_simulated',espdl_bytes=(dest/f'{name}.espdl').stat().st_size,
                          int8_metrics=metrics(y[te],pred),int8_probability_mean_abs_diff=float(abs(probs-prob).mean()),
                          int8_probability_max_abs_diff=float(abs(probs-prob).max()),
                          changed_predictions=int(np.sum(pred!=(prob>=saved['threshold'])))))
            save_csv(dest/f'{name}_int8_predictions.csv',[dict(index=int(i),subject=int(groups[i]),label=int(y[i]),
                float_probability=float(fp),int8_probability=float(qp),float_prediction=int(fp>=saved['threshold']),int8_prediction=int(qp>=saved['threshold']))
                for i,fp,qp in zip(te,prob,probs)])
            torch.save(quant,dest/f'{name}_ppq_graph.pt')
        except Exception as ex:
            r.update(dict(espdl_status='blocked',error=f'{type(ex).__name__}: {ex}'))
            (dest/f'{name}_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            print(r['error'],flush=True)
        r['seconds']=time.perf_counter()-t; results.append(r); save_json(dest/'results.json',results)
        print(json.dumps(r,ensure_ascii=False),flush=True)
    if not args.smoke:
        report('05_trien_khai.md',f'''# Bước 5 — Kiểm tra triển khai\n\nĐầu vào: checkpoint A/C của fold 0, seed {CFG['training_seeds'][0]}, chọn sẵn làm ví dụ chuyển đổi, không chọn theo điểm test. Xuất ONNX static batch=1, opset 18, kiểm tra cấu trúc bằng onnx.checker, chạy ONNX Runtime trên test fold 0 và so với PyTorch.\n\nKết quả thực: xem `outputs/deployment/results.json`, tóm tắt dưới đây.\n\n```json\n{json.dumps(results,indent=2,ensure_ascii=False)}\n```\n\nĐã gọi ESP-PPQ thật với target esp32p4, w8a8 (trọng số và activation 8-bit), CPU; calibration chỉ lấy cửa sổ train. Export test input/output từ ảnh train thật. Khi thành công, đánh giá lại bằng TorchExecutor của ESP-PPQ trên chính test fold 0, giữ nguyên ngưỡng từ validation float. Đây là mô phỏng lượng tử hóa trên laptop, chưa đo/chứng minh firmware trên chip cho cùng kết quả. Chưa chuyển đổi tất cả checkpoint của 3 folds/2 seeds.\n\nCác phép toán được đối chiếu bảng hỗ trợ chính thức ESP-DL; chuyển đổi thực còn kiểm tra ràng buộc graph. File .espdl có cấu trúc và padding nên kích thước không đơn giản bằng số tham số × 1 byte. Kích thước tệp là flash/storage, khác RAM chạy: còn activation, input 5 ảnh, scratch buffer, planner, camera buffer, detector, runtime/RTOS. Không dùng kích thước tệp làm số đo RAM. `.info` và contract ghi layout để kiểm tra trước khi cấp input trên board.\n\nCửa sổ quan sát {CFG['window_seconds']} giây là thời gian thu dữ liệu. `cpu_float_single_window_ms` chỉ là thời gian tính CNN trên CPU sau khi ảnh đã có sẵn, không phải thời gian ESP32-P4; không gồm camera/tìm mặt. Chưa có số đo P4, không suy từ thông số CPU laptop. Nhãn KSS theo phiên không cho biết thời điểm buồn ngủ bắt đầu, nên không thể đo độ trễ phát hiện onset.\n\nChưa xác nhận board P4/camera trong phiên này; chưa có ESP-IDF ở PATH. Bước firmware/camera/đo latency/RAM thực đang bị chặn bởi thiết bị/toolchain. `deployment/README.md` có quy trình tiếp tục và mẫu CSV đo board; các ô chưa đo để trống. Không có cloud/dashboard trong bản thử nghiệm.\n''')
        p=ROOT/'reports'/'05_trien_khai.md'
        p.write_text(p.read_text(encoding='utf-8')+'\nHai đường chuyển đổi có cùng trọng số và cùng phép chuẩn hóa: nằm trong ONNX hoặc tính bên ngoài trước input. Cả hai được calibration bằng train; chọn đường có sai lệch xác suất trung bình nhỏ nhất trên validation, rồi mới đánh giá test. Không thay threshold theo test. Contract của file .espdl được chọn có thể khác root ONNX: dùng selected_onnx và board_preprocess trong contract. Mean/std không được fit lại. Đây là lựa chọn cho triển khai, không thay mô hình A/C hoặc ngân sách huấn luyện.\n',encoding='utf-8')
    print('export_seconds',time.perf_counter()-start,flush=True)

if __name__=='__main__': main()
