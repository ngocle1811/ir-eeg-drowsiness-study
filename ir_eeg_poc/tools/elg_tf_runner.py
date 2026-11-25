"""Run the pretrained ELG computation graph without rewriting its neural layers.

The training .meta graph is pruned to its heatmap output. Its data queue is
replaced by an NHWC placeholder. All required variables are restored from the
original checkpoint; the original soft-argmax method is executed from source.
"""
import ast
import copy
import types

import numpy as np
import tensorflow as tf

from .run_elg_eye_20261115 import RESEARCH,OUT,read,write,sha

tf.compat.v1.disable_eager_execution()
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
CHECKPOINT=RESEARCH/'weights/ELG_i60x36_f60x36_n32_m2/checkpoints/hourglass/model-4672654'
HM='hourglass/hg_2/after/hmap/conv/BiasAdd'
INPUT='UnityEyes/UnityEyes/StagingArea_get'


class Runner:
    def __init__(self,reference=False,batch_size=2):
        original=tf.compat.v1.MetaGraphDef();original.ParseFromString(CHECKPOINT.with_suffix('.meta').read_bytes())
        self.reader=tf.train.load_checkpoint(str(CHECKPOINT));weights=self.reader.get_variable_to_shape_map()
        gd=tf.compat.v1.GraphDef();gd.CopyFrom(original.graph_def)
        for n in gd.node:
            n.device=''
            if '_output_shapes' in n.attr:del n.attr['_output_shapes']
            if n.name==INPUT:
                n.op='Placeholder';n.ClearField('input');n.ClearField('attr')
                n.attr['dtype'].type=tf.float32.as_datatype_enum
                n.attr['shape'].shape.CopyFrom(tf.TensorShape([batch_size,36,60,1]).as_proto())
            if reference and n.name in ['argsoftmax/Shape','argsoftmax/Shape_1']:
                shape=tf.make_ndarray(n.attr['value'].tensor).copy()
                assert shape.tolist()==[32,18,2160]
                shape[0]=batch_size
                n.attr['value'].tensor.CopyFrom(tf.make_tensor_proto(shape,dtype=tf.int32))
        self.reference=reference;self.batch_size=batch_size
        targets=['argsoftmax/stack'] if reference else [HM]
        gd=tf.compat.v1.graph_util.extract_sub_graph(gd,targets)
        self.graph=tf.Graph()
        with self.graph.as_default():
            tf.import_graph_def(gd,name='')
            self.input=self.graph.get_tensor_by_name(INPUT+':0')
            self.batch_statistics=self.graph.get_tensor_by_name('Placeholder_1:0')
            self.heatmaps=self.graph.get_tensor_by_name(HM+':0')
            if reference:
                self.points=self.graph.get_tensor_by_name('argsoftmax/stack:0')
            else:
                source=RESEARCH/'sources/src/models/elg.py'
                tree=ast.parse(source.read_text(encoding='utf-8'))
                cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ELG')
                fn=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_calculate_landmarks'))
                module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
                namespace=dict(np=np,tf=tf.compat.v1)
                exec(compile(module,str(source),'exec'),namespace)
                obj=types.SimpleNamespace(_data_format='NHWC',_softargmax_coords=None,_hg_num_landmarks=18)
                with tf.name_scope('adapter'):
                    self.points=namespace['_calculate_landmarks'](obj,self.heatmaps)
            self.restored=[];assigns=[]
            for n in gd.node:
                if n.op=='VariableV2':
                    if n.name not in weights:raise ValueError('Required model variable missing: '+n.name)
                    variable=self.graph.get_tensor_by_name(n.name+':0')
                    value=self.reader.get_tensor(n.name)
                    assigns.append(tf.compat.v1.assign(variable,value));self.restored.append((n.name,value))
            self.assigns=tf.group(*assigns)
        config=tf.compat.v1.ConfigProto(intra_op_parallelism_threads=2,inter_op_parallelism_threads=1,device_count={'GPU':0})
        self.session=tf.compat.v1.Session(graph=self.graph,config=config)
        self.session.run(self.assigns)
        restored_arrays=self.session.run([self.graph.get_tensor_by_name(n+':0') for n,_ in self.restored])
        assert all(np.array_equal(a,b) for a,(_,b) in zip(restored_arrays,self.restored))
        self.graphdef=gd

    def infer(self,eyes):
        x=np.asarray(eyes,dtype=np.float32)
        if self.batch_size==32:
            assert x.shape==(2,36,60,1)
            x=np.tile(x,(16,1,1,1))
        points,heatmaps=self.session.run([self.points,self.heatmaps],{self.input:x,self.batch_statistics:True})
        return points[:2],heatmaps[:2]

    def close(self):self.session.close()


def probe():
    current=Runner();reference=Runner(reference=True)
    stress=Runner(reference=True,batch_size=32)
    probes=[]
    rng=np.random.default_rng(531)
    for name,x in [('ramp',np.linspace(-1,1,2*36*60).reshape(2,36,60,1)),('noise',rng.uniform(-1,1,(2,36,60,1))),('constant',np.zeros((2,36,60,1)))]:
        a,h=current.infer(x);b,hb=reference.infer(x)
        record=dict(name=name,max_heatmap_abs_difference=float(np.max(np.abs(h-hb))),max_coordinate_abs_difference_input_px=float(np.max(np.abs(a-b))),shape=list(a.shape),finite=bool(np.isfinite(a).all()))
        c,hc=stress.infer(x)
        record['batch32_duplicate_pair_coordinate_difference_input_px']=float(np.max(np.abs(a-c)))
        record['batch32_duplicate_pair_heatmap_difference']=float(np.max(np.abs(h-hc)))
        assert record['finite'] and record['max_coordinate_abs_difference_input_px']<.05,record
        probes.append(record)
    result=dict(tensorflow=tf.__version__,mode='original pretrained graph operations; no rewritten neural layers or weight conversion',
        graph_nodes=len(current.graphdef.node),checkpoint_variables=len(current.restored),all_restored_arrays_equal_to_checkpoint=True,
        omitted='training gradients, optimizer, data queues, radius head (not used for eyelid positions)',
        batch_change='Both primary and reference use two current-frame eyes as original demo; reference saved softargmax shape constants32 changed to2. Extra batch32 duplicated-pair stress probe reported separately; not an equivalence test at the same execution setting.',
        softargmax='Original method loaded from pinned source via AST; beta100 and +0.5 pixel-center convention retained.',
        probes=probes,coordinate_tolerance_input_px=.05,source_sha256=sha(RESEARCH/'sources/src/models/elg.py'),checkpoint_index_sha256=sha(CHECKPOINT.with_suffix('.index')))
    write(OUT/'model_technical_probe.json',result)
    (OUT/'models/elg_heatmaps_graph.pb').write_bytes(current.graphdef.SerializeToString())
    print('TECHNICAL',result,flush=True);current.close();reference.close();stress.close()


if __name__=='__main__':probe()
