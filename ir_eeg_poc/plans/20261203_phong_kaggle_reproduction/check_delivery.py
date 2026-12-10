import ast,hashlib,io,json,zipfile,tempfile,shutil
from pathlib import Path
import runner
P=Path(__file__).resolve().parent
nb=json.loads((P/'PHONG_KSS_KAGGLE.ipynb').read_text(encoding='utf-8'))
code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
for c in code:compile(c,'<cell>','exec')
tree=ast.parse(code[0]);bootstrap=ast.Module(body=tree.body[:-2],type_ignores=[]);scope={}
exec(compile(bootstrap,'<bootstrap>','exec'),scope)
raw=(P/'phong_kaggle_payload.zip').read_bytes()
assert hashlib.sha256(raw).hexdigest()==scope['EXPECTED_ZIP_SHA']
assert (P/'PHONG_KSS_KAGGLE.ipynb').stat().st_size<900000
assert 'BUNDLE_B64' not in code[0]
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    names=z.namelist();assert len(names)==13 and len(set(names))==len(names)
    for name in names:
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert z.read(name)==(P/name).read_bytes()
with tempfile.TemporaryDirectory(prefix='phong_notebook_') as td:
    td=Path(td);inp=td/'zip_input';inp.mkdir();shutil.copyfile(P/'phong_kaggle_payload.zip',inp/'phong_kaggle_payload.zip')
    loaded=scope['load_bundle'](inp,td/'from_zip')
    assert (loaded/'runner.py').read_bytes()==(P/'runner.py').read_bytes()
    expanded=td/'expanded_input';expanded.mkdir()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:z.extractall(expanded/'dataset')
    loaded=scope['load_bundle'](expanded,td/'from_expanded')
    assert (loaded/'models/pfld_supplied.onnx').read_bytes()==(P/'models/pfld_supplied.onnx').read_bytes()
    (expanded/'dataset/models/pfld_supplied.onnx').write_bytes(b'broken')
    try:scope['load_bundle'](expanded,td/'corrupt_output')
    except RuntimeError:pass
    else:raise AssertionError('Phải bác bỏ mô hình bị hỏng')
    try:scope['load_bundle'](td/'absent',td/'missing_output')
    except RuntimeError:pass
    else:raise AssertionError('Phải báo thiếu Input')
runner.verify_source();runner.check_grid()
assert runner.valid_feature('D:/test_cam/ir_eeg_poc/outputs/phong_extract_rebuild_20261203/features/1-1.npz')
assert not runner.valid_feature('D:/not-a-file.npz')
try:
    import nbformat
    nbformat.validate(nb)
    schema='passed'
except ModuleNotFoundError:schema='nbformat unavailable; JSON structure and cell syntax checked'
result=dict(notebook_bytes=(P/'PHONG_KSS_KAGGLE.ipynb').stat().st_size,notebook_under_1MB=True,notebook_cells=len(nb['cells']),code_cells=len(code),payload_bytes=len(raw),payload_sha256=hashlib.sha256(raw).hexdigest(),zip_loader_passed=True,expanded_loader_passed=True,corrupt_input_rejected=True,missing_input_rejected=True,all_13_members_match_disk=True,source_model_hashes=True,ordered_grids_match_original=True,real_feature_1_1_readable=True,preflight_36_sessions='passed separately on local DROZY',notebook_schema=schema,gpu_execution='not tested; no Kaggle GPU run performed')
(P/'PACKAGE_CHECK.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
