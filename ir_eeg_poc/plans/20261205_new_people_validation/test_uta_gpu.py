"""Real ONNX batch equivalence and strict CUDA failures; no study metrics."""
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import onnx
from uta_gpu_runtime import batch_model_bytes,pfld_session,run_batch

MODEL=Path(__file__).resolve().parent.parent/'20261203_phong_kaggle_full_v2/models/pfld_pruned16.onnx'


class GpuChecks(unittest.TestCase):
    def test_learned_weights_unchanged_and_real_batch_matches_single(self):
        original=onnx.load(str(MODEL));batched=onnx.load_from_string(batch_model_bytes(MODEL))
        a={v.name:onnx.numpy_helper.to_array(v) for v in original.graph.initializer}
        b={v.name:onnx.numpy_helper.to_array(v) for v in batched.graph.initializer}
        self.assertEqual(set(a),set(b))
        changed=[name for name in a if not np.array_equal(a[name],b[name])]
        self.assertEqual(changed,['391']);np.testing.assert_array_equal(b['391'],[0,-1])
        cpu=pfld_session(MODEL);batch=pfld_session(MODEL,'cpu-batch')
        x=np.random.default_rng(7).random((33,3,112,112),dtype=np.float32)
        for count in [1,2,32,33]:
            expected=np.concatenate([cpu.run(None,{'input':v[None]})[0] for v in x[:count]])
            np.testing.assert_array_equal(run_batch(batch,list(x[:count])).reshape(count,136),expected)

    def test_unavailable_cuda_cannot_silently_run_cpu(self):
        with patch('uta_gpu_runtime.ort.get_available_providers',return_value=['CPUExecutionProvider']),\
             patch('uta_gpu_runtime.ort.preload_dlls',create=True):
            with self.assertRaisesRegex(RuntimeError,'CUDA unavailable'):pfld_session(MODEL,'cuda')

    def test_original_model_rejects_multi_image_batch(self):
        cpu=pfld_session(MODEL)
        with self.assertRaises(Exception):run_batch(cpu,[np.zeros((3,112,112),np.float32)]*2)


if __name__=='__main__':unittest.main()
