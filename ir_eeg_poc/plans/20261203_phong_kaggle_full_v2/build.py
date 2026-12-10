import hashlib,json,shutil,zipfile,io,py_compile
from pathlib import Path
P=Path(__file__).parent;OLD=P.parent/'20261203_phong_kaggle_reproduction'
for d in ['original','models']:(P/d).mkdir(exist_ok=True)
for f in (OLD/'original').glob('*.py'):shutil.copyfile(f,P/'original'/f.name)
shutil.copyfile('C:/Users/ADMIN/Downloads/pfld_pruned16.onnx',P/'models/pfld_pruned16.onnx')
for n in ['open_closed_eye_logits.onnx','face_detection_yunet_2023mar.onnx']:shutil.copyfile(OLD/'models'/n,P/'models'/n)
# Wrapper only: original source files remain byte-for-byte unchanged.
s=(OLD/'runner.py').read_text(encoding='utf-8')
s=s.replace('    import torch\n    torch.set_num_threads(1)','    from runtime import install_train\n    install_train()')
s=s.replace('    return expected',"    for name,digest in expected.get('wrapper_sha256',{}).items():\n        if sha(HERE/name)!=digest:raise RuntimeError(f'Wrapper changed: {name}')\n    return expected")
a=s.index('def extract_one(task):');b=s.index('def verify_source():',a)
s=s[:a]+'''def extract_one(task):
    from accelerated import extract_one as run
    return run(task)

'''+s[b:]
s=s.replace("Original source and training protocol; supplied PFLD and eye model identity versus Phong original files unverified. Library versions of original run unknown. GPU arithmetic may differ slightly.","Original source and training protocol; PFLD pruned16 supplied by friend. Eye model identity and library versions versus original run unverified; GPU arithmetic may differ slightly.")
s=s.replace('Chưa xác nhận trọng số PFLD/mắt trùng máy Phong; phiên bản thư viện gốc chưa biết.','Đã dùng PFLD pruned16 bạn Phong cung cấp; trọng số mắt và phiên bản thư viện gốc chưa đối chiếu.')
(P/'legacy_runner.py').write_text(s,encoding='utf-8')
requirements='numpy==1.26.4\nscipy==1.13.1\nscikit-learn==1.5.2\nopencv-python-headless==4.10.0.84\nonnxruntime-gpu==1.23.2\npyedflib==0.1.42\n'
(P/'requirements.txt').write_text(requirements)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=dict(version='full-v2-pruned16-py311',commit='49b6bbe7af103aac383b3a7d609eb7e997941aec',files_sha256={p.name:sha(p) for p in (P/'original').glob('*.py')},models_sha256={p.name:sha(p) for p in (P/'models').glob('*.onnx')},wrapper_sha256={n:sha(P/n) for n in ['runtime.py','accelerated.py','study.py','legacy_runner.py','launch.py']},pfld_origin='friend supplied C:/Users/ADMIN/Downloads/pfld_pruned16.onnx',runtime='Python3.11; no torch import: exact AST definitions of logistic helpers only',scope='Original two-score replication plus 26 controlled branches. Does not rerun historical MRL CNN/ResNet image or PVT studies.')
(P/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
files=[P/n for n in ['runtime.py','accelerated.py','study.py','legacy_runner.py','launch.py','requirements.txt','source_manifest.json']]+list((P/'original').glob('*.py'))+list((P/'models').glob('*.onnx'))
raw=io.BytesIO()
with zipfile.ZipFile(raw,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f,str(f.relative_to(P)).replace('\\','/'))
payload=P/'PHONG_FULL_V2.zip';payload.write_bytes(raw.getvalue())
hashes={str(f.relative_to(P)).replace('\\','/'):sha(f) for f in files}
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None))
md('''# Phong KSS — bản đầy đủ V2, PFLD pruned16, môi trường Python 3.11

1. Import notebook này. **Upload PHONG_FULL_V2.zip** vào Input và thêm **dataset DROZY đã giải nén**.
2. Bật **Internet** và **GPU T4/P100**. Run All.
3. Khi xong tải `PHONG_RESULTS_V2.zip` gửi kiểm tra; giữ `PHONG_FEATURES_V2.zip` để tránh trích lại video.

Gói cũ không dùng cho bản này. Notebook dưới 1 MB, dùng PFLD pruned16 do Phong cung cấp; tự tạo Python 3.11 riêng dù Kaggle dùng Python 3.13. Không sửa thư viện Python chính của Kaggle, không cần PyTorch cho các phép hồi quy.

**GPU:** PFLD và YuNet dùng ONNX Runtime; YuNet được so hộp mặt với OpenCV gốc trên ba khung đầu mỗi phiên, sai khác quá 0,5 pixel sẽ dùng OpenCV CPU. Nếu CUDA không khởi tạo được sẽ dùng CPU và ghi rõ, thời gian có thể lâu hơn. Đọc video, mô hình mắt nhỏ, tính EEG/PVT và các mô hình trò chạy CPU. Tất cả chấm cùng 36 phiên, 14 người. Chưa có lượt chạy thực tế trên Kaggle GPU tại thời điểm bàn giao; lỗi mạng hoặc thiếu dữ liệu vẫn có thể xảy ra và sẽ có log.

**Nghiên cứu:** tái hiện 0,844/0,894 theo mã gốc; thêm đối chứng camera/EEG/PVT, làm mềm nhãn, trò 10/13/19 đặc trưng, mạng nhỏ/lớn cùng 10 đầu vào và bỏ nhóm đầu. Không phải chạy lại toàn bộ CNN/ResNet ảnh MRL hoặc thí nghiệm PVT lịch sử. Xem RESEARCH_PLAN.json và NGHIEN_CUU.txt trong kết quả.
''')
code('''from pathlib import Path
import hashlib,json,zipfile,shutil
EXPECTED = __HASHES__
INPUT=Path('/kaggle/input'); PACKAGE=Path('/kaggle/working/phong_full_v2_package')
zips=sorted(INPUT.rglob('PHONG_FULL_V2.zip')) if INPUT.exists() else []
zips=[p for p in zips if hashlib.sha256(p.read_bytes()).hexdigest()==__ZIPHASH__]
expanded=sorted(INPUT.rglob('source_manifest.json')) if INPUT.exists() else []
roots=[p.parent for p in expanded if all((p.parent/n).is_file() and hashlib.sha256((p.parent/n).read_bytes()).hexdigest()==h for n,h in EXPECTED.items())]
if not zips and not roots:
    raise RuntimeError('Upload PHONG_FULL_V2.zip mới vào Input. Gói cũ phong_kaggle_payload.zip không phải bản này.')
PACKAGE.mkdir(parents=True,exist_ok=True)
if zips:
    with zipfile.ZipFile(zips[0]) as z: z.extractall(PACKAGE)
else:
    for name in EXPECTED:
        dest=PACKAGE/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(roots[0]/name,dest)
for name,h in EXPECTED.items():assert hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest()==h,name
print('Gói V2 hợp lệ; PFLD pruned16:',EXPECTED['models/pfld_pruned16.onnx'])
'''.replace('__HASHES__',repr(hashes)).replace('__ZIPHASH__',repr(sha(payload))))
md('''## 1. Tạo môi trường riêng và kiểm tra ngay trước khi đọc video

Bước này tải Python 3.11 và thư viện tương thích. Cần Internet. Nó chỉ cài gói nhị phân có sẵn, không ngồi biên dịch thư viện cũ trên Python 3.13. Nếu lỗi, xem `/kaggle/working/PHONG_SETUP_V2.log`; dòng cuối traceback không phải nguyên nhân chi tiết.
''')
code('''import os,sys,subprocess,site,glob
WORK=Path('/kaggle/working'); LOG=WORK/'PHONG_SETUP_V2.log'
BOOT=WORK/'phong_uv_bootstrap'; VENV=WORK/'phong_py311_v2'
UVENV=dict(os.environ,PYTHONPATH=str(BOOT),UV_PYTHON_INSTALL_DIR=str(WORK/'phong_python'),UV_CACHE_DIR=str(WORK/'phong_uv_cache'),UV_HTTP_TIMEOUT='30',UV_HTTP_RETRIES='1',PYTHONIOENCODING='utf-8')
def setup_command(command,env,timeout=600):
    print('SETUP:', ' '.join(map(str,command)),flush=True)
    with LOG.open('a',encoding='utf-8') as log:
        p=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        try:
            output,_=p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill();output,_=p.communicate();log.write(output);raise RuntimeError('Cài đặt quá thời gian; kiểm tra Internet. Xem PHONG_SETUP_V2.log.')
        log.write(output);print(output[-12000:])
        if p.returncode:raise RuntimeError('Cài đặt không thành công; nguyên nhân trong các dòng phía trên và PHONG_SETUP_V2.log. Kiểm tra Internet được bật ở Save Version.')
if not (BOOT/'uv').exists():
    setup_command([sys.executable,'-m','pip','install','--target',str(BOOT),'uv==0.12.0','--only-binary=:all:','--timeout','15','--retries','1'],UVENV,180)
if not (VENV/'bin/python').exists():
    setup_command([sys.executable,'-m','uv','venv','--python','3.11','--managed-python',str(VENV)],UVENV,300)
PY=str(VENV/'bin/python')
reqhash=hashlib.sha256((PACKAGE/'requirements.txt').read_bytes()).hexdigest()
marker=VENV/'installed_requirements.sha256'
if not marker.exists() or marker.read_text()!=reqhash:
    setup_command([sys.executable,'-m','uv','pip','install','--python',PY,'--only-binary',':all:','-r',str(PACKAGE/'requirements.txt')],UVENV,600)
    marker.write_text(reqhash)
# CUDA libraries already present in the Kaggle image can be shared across Python versions.
libs=[]
for base in site.getsitepackages():
    libs += glob.glob(str(Path(base)/'nvidia/*/lib')) + glob.glob(str(Path(base)/'torch/lib'))
libs += ['/usr/local/cuda/lib64']
ENV=dict(os.environ,PYTHONPATH=str(PACKAGE),PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LD_LIBRARY_PATH=':'.join(libs+[os.environ.get('LD_LIBRARY_PATH','')]))
OUT=WORK/'phong_results_pruned16_full_v2'
setup_command([PY,str(PACKAGE/'launch.py'),'--smoke','--out',str(OUT)],ENV,120)
print('Môi trường và ba mô hình đã chạy thử. Xem startup_check.json để biết có dùng GPU thật không.')
''')
md('''## 2. Chọn dữ liệu và chế độ

Giữ `FULL_STUDY=True` để làm đủ nghiên cứu. Nếu chỉ cần hai điểm gốc, đổi thành False. `FEATURES_ROOT` chỉ điền khi có features gốc của Phong; không trộn cache tạo từ PFLD cũ. Bản này dùng OUT mới riêng. Khi thiếu dữ liệu, kiểm tra đầu vào sẽ dừng trước khi chạy hàng giờ.
''')
code('''DATA_ROOT=''
FEATURES_ROOT=''
FULL_STUDY=True
CPU_ONLY=False        # True nếu chủ động muốn CPU; mặc định thử GPU và tự dự phòng CPU
TRAIN_JOBS=2
if not DATA_ROOT:
    roots=[Path('/kaggle/input'),Path('/kaggle/working/DROZY')]
    candidates=sorted({p.parent for root in roots if root.exists() for p in root.rglob('KSS.txt') if (p.parent/'pvt-rt').exists()})
    if len(candidates)!=1:raise RuntimeError('Chọn DATA_ROOT là thư mục chứa KSS.txt. Các thư mục thấy được: '+str(candidates))
    DATA_ROOT=str(candidates[0])
CMD=[PY,'-u',str(PACKAGE/'launch.py'),'--data',DATA_ROOT,'--out',str(OUT),'--jobs',str(TRAIN_JOBS)]
if FEATURES_ROOT:CMD+=['--features',FEATURES_ROOT]
if CPU_ONLY:CMD+=['--cpu']
if not FULL_STUDY:CMD+=['--replication-only']
subprocess.run(CMD+['--preflight-only'],env=ENV,check=True)
print('Đủ dữ liệu; bắt đầu bằng ô tiếp theo.')
''')
md('''## 3. Chạy và giữ kết quả

`VIDEO_PROGRESS` báo tiến độ đọc video; `EXTRACT` là phiên trích xong; `FOLD` là vòng tái hiện; `STUDY_FOLD` là vòng nghiên cứu. Tệp xong được giữ để tiếp tục trong cùng phiên Kaggle. Save Version giữ outputs cho phiên sau; một phiên Kaggle mới không tự có cache cũ.
''')
code('''import time
OUT.mkdir(parents=True,exist_ok=True)
try:
    with (OUT/'run.log').open('a',encoding='utf-8') as log:
        process=subprocess.Popen(CMD,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
        for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        rc=process.wait()
    if rc:raise RuntimeError('Dừng với mã '+str(rc)+'. Tải ZIP kết quả có run.log để kiểm tra.')
finally:
    dest=WORK/'phong_summary_v2';dest.mkdir(exist_ok=True)
    for path in OUT.rglob('*'):
        if path.is_file() and path.suffix in ['.json','.csv','.txt','.log']:
            to=dest/path.relative_to(OUT);to.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,to)
    if LOG.exists():shutil.copyfile(LOG,dest/LOG.name)
    shutil.copyfile(PACKAGE/'source_manifest.json',dest/'source_manifest.json')
    shutil.make_archive(str(WORK/'PHONG_RESULTS_V2'),'zip',dest)
    if (OUT/'features').exists():shutil.make_archive(str(WORK/'PHONG_FEATURES_V2'),'zip',OUT/'features')
    print('Đã đóng gói các tệp đã xong; ZIP features có thể chưa đủ nếu chạy lỗi.')
''')
code('''from IPython.display import display,FileLink
for name in ['KET_QUA.txt','NGHIEN_CUU.txt']:
    if (OUT/name).exists():print((OUT/name).read_text())
for name in ['PHONG_RESULTS_V2.zip','PHONG_FEATURES_V2.zip','PHONG_SETUP_V2.log']:
    path=WORK/name
    if path.exists():display(FileLink(str(path)))
''')
for i,c in enumerate(cells):c['id']=f'phong-full-v2-{i}'
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'),language_info=dict(name='python')),cells=cells)
dest=P/'PHONG_FULL_V2.ipynb';dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8');assert dest.stat().st_size<900000
for f in [p for p in P.glob('*.py')]+list((P/'original').glob('*.py')):py_compile.compile(str(f),doraise=True)
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),'<cell>','exec')
print('BUILT',dest.stat().st_size,'bytes notebook;',payload.stat().st_size,'bytes zip')
