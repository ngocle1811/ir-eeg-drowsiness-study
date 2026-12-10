"""Numerical checks only: synthetic inputs, no labels, optimizer or training."""
from pathlib import Path
import json
import numpy as np
import torch
from massoz_models import ROOT, convert_eye, read_eye_checkpoint, MassozInspiredForecast120, SigmoidPooling, normalize_eye

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def reference_eye(x,checkpoint):
    """Independent float64 NumPy implementation of checkpoint inference math."""
    x=x.astype(np.float64)
    for m in checkpoint.modules:
        kind=m.torch_typename().decode()
        if kind=="nn.SpatialConvolution":
            z=np.pad(x,((0,0),(0,0),(m.padH,m.padH),(m.padW,m.padW)))
            views=np.lib.stride_tricks.sliding_window_view(z,(m.kH,m.kW),axis=(-2,-1))
            views=views[:,:,::m.dH,::m.dW]
            x=np.einsum("nchwkl,ockl->nohw",views,m.weight.astype(np.float64),optimize=True)
            x+=m.bias[None,:,None,None]
        elif kind=="nn.ReLU":
            x=np.maximum(x,0)
        elif kind=="nn.SpatialBatchNormalization":
            x=(x-m.running_mean[None,:,None,None])/np.sqrt(m.running_var[None,:,None,None]+m.eps)
            x=x*m.weight[None,:,None,None]+m.bias[None,:,None,None]
        elif kind=="nn.SpatialMaxPooling":
            assert m.padH==m.padW==0 and not m.ceil_mode
            views=np.lib.stride_tricks.sliding_window_view(x,(m.kH,m.kW),axis=(-2,-1))
            x=views[:,:,::m.dH,::m.dW].max((-2,-1))
        elif kind=="nn.Max":
            axis=m.dimension-1+(x.ndim==m.nInputDims+1)
            x=x.max(axis=axis)
        elif kind=="nn.Linear":
            x=x@m.weight.astype(np.float64).T+m.bias
        else:
            raise ValueError(kind)
    return x


def main():
    rng=np.random.default_rng(123)
    x=rng.uniform(-.5,.5,(3,1,24,24)).astype(np.float32)
    checkpoint=read_eye_checkpoint();model=convert_eye(checkpoint)
    with torch.inference_mode():
        output=model(torch.from_numpy(x)).numpy()
        singles=np.concatenate([model(torch.from_numpy(row[None])).numpy() for row in x])
    ref=reference_eye(x,checkpoint)
    np.testing.assert_allclose(output,ref,rtol=2e-4,atol=2e-4)
    np.testing.assert_allclose(output,singles,rtol=1e-5,atol=1e-5)
    try:
        normalize_eye(np.zeros((1,24,24),np.uint8),None)
    except ValueError:
        missing_mean_blocked=True
    else:
        raise AssertionError("Unverified input normalization was silently accepted")
    # Independently integrate constant and ramp inputs over the paper's 1-based index.
    pooling=[]
    for t0 in (50,150,300):
        layer=SigmoidPooling(600,t0,1.5)
        t=np.arange(1,601);w=1/(1+np.exp(np.clip(-1.5*(t-(600-t0)),-700,700)));w/=w.sum()
        signal=np.stack([np.ones(600),np.arange(600)]).astype(np.float32)[None]
        actual=layer(torch.from_numpy(signal)).numpy()
        expected=(signal*w).sum(-1)
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-5)
        pooling.append(float(np.max(np.abs(actual-expected))))
    torch.manual_seed(106)
    net=MassozInspiredForecast120().eval()
    z=torch.randn(2,2,3600,requires_grad=True)
    score=net(z)
    assert score.shape==(2,) and torch.isfinite(score).all()
    score.sum().backward()
    assert torch.isfinite(z.grad).all()
    assert z.grad[:,:,:1800].abs().sum()>0 and z.grad[:,:,1800:].abs().sum()>0
    report=dict(
        passed=True,eye_checkpoint_numpy_reference_max_abs=float(np.max(abs(output-ref))),
        eye_batch_vs_single_max_abs=float(np.max(abs(output-singles))),
        pooling_max_abs=pooling,forecast_parameters=sum(p.numel() for p in net.parameters()),
        temporal_shape_and_gradient_passed=True,missing_pixel_mean_blocks_preprocessing=missing_mean_blocked,
        native_torch7_parity=False,real_image_extractor_validated=False,
        training_executed=False,scope="Numerical port checks; not validation of original image preprocessing or published sequence timestamps."
    )
    (ROOT/"port_verification.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__=="__main__":
    main()

