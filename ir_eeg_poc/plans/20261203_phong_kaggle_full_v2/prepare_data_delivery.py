import json,zipfile,hashlib,time
from pathlib import Path
from data_input import REQUIRED
P=Path(__file__).parent;ROOT=Path('D:/test_cam/ir_eeg_poc/data/DROZY')
DEST=Path('D:/test_cam/ir_eeg_poc/outputs/kaggle_drozy_input_20261203');DEST.mkdir(exist_ok=True)
files=REQUIRED+['README.md','DROZY-LicenseAgreement-20180718.pdf']
assert all((ROOT/n).is_file() for n in files)
path=DEST/'DROZY_KSS_INPUT.zip';part=path.with_suffix('.zip.part');records=[];start=time.time()
with zipfile.ZipFile(part,'w',allowZip64=True) as z:
    for i,name in enumerate(files,1):
        p=ROOT/name;compression=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED
        z.write(p,'DROZY/'+name,compress_type=compression,compresslevel=1 if compression==zipfile.ZIP_DEFLATED else None)
        records.append(dict(path=name,bytes=p.stat().st_size))
        if i%20==0:print('PACK',i,'/',len(files),'seconds',round(time.time()-start),flush=True)
part.replace(path)
with zipfile.ZipFile(path) as z:
    assert set('DROZY/'+n for n in files)==set(z.namelist());bad=z.testzip();assert bad is None,bad
manifest=dict(file=str(path),bytes=path.stat().st_size,required_files=len(REQUIRED),included_files=len(files),crc_all_members_passed=True,files=records)
(DEST/'DATA_PACKAGE_CHECK.json').write_text(json.dumps(manifest,indent=2));print('DONE',path,path.stat().st_size,flush=True)
