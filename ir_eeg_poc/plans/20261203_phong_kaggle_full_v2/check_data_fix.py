import json,tempfile,zipfile
from pathlib import Path
from data_input import REQUIRED,resolve_data
P=Path(__file__).parent
with tempfile.TemporaryDirectory(prefix='drozy_input_check_') as td:
    td=Path(td);inp=td/'input';inp.mkdir();work=td/'working'
    try:resolve_data([inp],work)
    except RuntimeError as e:assert '181' in str(e) and (work/'DROZY_INPUT_CHECK.json').exists()
    else:raise AssertionError('Missing dataset must be detected')
    archive=inp/'some_dataset.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for name in REQUIRED:z.writestr('nested/DROZY/'+name,b'fixture')
    root=Path(resolve_data([inp],work));assert all((root/n).read_bytes()==b'fixture' for n in REQUIRED)
    assert resolve_data([inp],work)==str(root)
    assert resolve_data([root],work)==str(root)
    assert resolve_data([],work,str(root))==str(root)
    archive.unlink()
    with zipfile.ZipFile(archive,'w') as z:z.writestr('DROZY/KSS.txt',b'fixture')
    try:resolve_data([inp],td/'missing_parts')
    except RuntimeError:pass
    else:raise AssertionError('Incomplete ZIP should be rejected')
nb=json.loads((P/'PHONG_FULL_V2_DATAFIX.ipynb').read_text(encoding='utf-8'))
for c in nb['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'<cell>','exec')
report=dict(missing_input_diagnostic=True,nested_zip_extraction=True,cached_restart=True,expanded_directory=True,explicit_root=True,incomplete_zip_rejected=True,notebook_bytes=(P/'PHONG_FULL_V2_DATAFIX.ipynb').stat().st_size,gpu_verified_by_user_log='Both PFLD and YuNet CUDAExecutionProvider in latest Kaggle smoke log; full training not run')
(P/'DATAFIX_TESTS.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
