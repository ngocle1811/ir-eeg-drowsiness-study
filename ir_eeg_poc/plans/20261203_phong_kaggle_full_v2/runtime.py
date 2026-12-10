"""Load unchanged logistic helper definitions, without unused PyTorch/MIL imports."""
import ast,sys,types
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,f1_score

HELPERS=['to_class','normalize','_std','fit_predict_lr','loso','score']
def install_train():
    if 'train' in sys.modules:return
    import features
    path=Path(__file__).parent/'original/train.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    definitions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in HELPERS]
    assert {n.name for n in definitions}==set(HELPERS)
    m=types.ModuleType('train');m.__file__=str(path)
    m.__dict__.update(np=np,spearmanr=spearmanr,LogisticRegression=LogisticRegression,balanced_accuracy_score=balanced_accuracy_score,f1_score=f1_score)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(path),'exec'),m.__dict__)
    sys.modules['train']=m
