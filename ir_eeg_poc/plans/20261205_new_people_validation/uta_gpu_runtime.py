"""Batched FP32 PFLD execution. Classifier weights and feature rules stay fixed."""
import hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def batch_model_bytes(path):
    import onnx
    model=onnx.load(str(path))
    # Keep learned weights and FP32 ops. Replace hard-coded [1,-1] flattening
    # with [0,-1]: ONNX Reshape copies the input batch dimension for a zero.
    for value in [*model.graph.input,*model.graph.output]:
        value.type.tensor_type.shape.dim[0].dim_param='batch'
    del model.graph.value_info[:]
    reshapes=[node for node in model.graph.node if node.op_type=='Reshape']
    constants={node.output[0]:node for node in model.graph.node if node.op_type=='Constant'}
    initializers={value.name:value for value in model.graph.initializer}
    for name in {node.input[1] for node in reshapes}:
        tensor=initializers.get(name)
        if tensor is None:tensor=next(a.t for a in constants[name].attribute if a.name=='value')
        if not np.array_equal(onnx.numpy_helper.to_array(tensor),[1,-1]):
            raise ValueError('Unexpected PFLD reshape; batch conversion needs review')
        if any(n.op_type!='Reshape' for n in model.graph.node if name in n.input):
            raise ValueError('Batch reshape constant has another consumer')
        tensor.CopyFrom(onnx.numpy_helper.from_array(np.array([0,-1],dtype=np.int64),name=tensor.name))
    onnx.checker.check_model(model)
    return model.SerializeToString()


def pfld_session(path,device='cpu',device_id=0,profile=False):
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    options.enable_profiling=profile
    if device=='cuda':
        if hasattr(ort,'preload_dlls'):ort.preload_dlls(directory='')
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDA unavailable. Select a Kaggle GPU and install onnxruntime-gpu.')
        providers=[('CUDAExecutionProvider',{'device_id':str(device_id),'use_tf32':'0',
                     'cudnn_conv_algo_search':'DEFAULT','gpu_mem_limit':str(2*1024**3)}),
                   'CPUExecutionProvider']
    elif device in ['cpu','cpu-batch']:providers=['CPUExecutionProvider']
    else:raise ValueError('Unknown device')
    payload=str(path) if device=='cpu' else batch_model_bytes(path)
    session=ort.InferenceSession(payload,options,providers=providers)
    if device=='cuda' and session.get_providers()[0]!='CUDAExecutionProvider':
        raise RuntimeError('GPU initialization failed; refusing a silent CPU run')
    session.disable_fallback()
    return session


def run_batch(session,crops):
    x=np.ascontiguousarray(np.stack(crops),dtype=np.float32)
    y=session.run(None,{session.get_inputs()[0].name:x})[0]
    if y.shape!=(len(crops),136) or not np.isfinite(y).all():
        raise ValueError(f'Invalid batched PFLD output {y.shape}')
    return y.reshape(-1,68,2)
