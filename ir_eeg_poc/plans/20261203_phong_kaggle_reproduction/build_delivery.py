import base64,hashlib,json,shutil,zipfile,io,sys,py_compile
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=Path('D:/test_cam')
(P/'original').mkdir(exist_ok=True);(P/'models').mkdir(exist_ok=True)
source=ROOT/'tmp_kss_audit_20261202/retry_original'
for name in ['extract.py','features.py','privileged.py','train.py','distill.py','distill2.py','verify.py']:
    shutil.copyfile(source/name,P/'original'/name)
assets={'pfld_supplied.onnx':Path('D:/pfld.onnx'),'open_closed_eye_logits.onnx':Path('C:/Users/ADMIN/Downloads/open_closed_eye_logits.onnx'),'face_detection_yunet_2023mar.onnx':ROOT/'ir_eeg_poc/outputs/phong_extract_rebuild_20261203/models/face_detection_yunet_2023mar.onnx'}
for name,src in assets.items():shutil.copyfile(src,P/'models'/name)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=dict(commit='49b6bbe7af103aac383b3a7d609eb7e997941aec',repository='https://github.com/Bui-Nguyen-Phong/driver-drowsiness-detection/tree/kss-training',files_sha256={p.name:sha(p) for p in sorted((P/'original').glob('*.py'))},models_sha256={p.name:sha(p) for p in sorted((P/'models').glob('*.onnx'))},identity_note='PFLD/eye weights not verified against original Phong run. Downloaded official YuNet 2023mar. GPU numeric differences possible.')
(P/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
requirements='numpy==1.26.4\nscipy==1.13.1\nscikit-learn==1.5.2\nopencv-python-headless==4.10.0.84\nonnxruntime-gpu==1.20.1\npyedflib==0.1.40\n'
(P/'requirements-kaggle.txt').write_text(requirements)
files=[P/'runner.py',P/'source_manifest.json',P/'requirements-kaggle.txt',*(P/'original').glob('*.py'),*(P/'models').glob('*.onnx')]
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f,str(f.relative_to(P)))
raw=buffer.getvalue();(P/'phong_kaggle_payload.zip').write_bytes(raw)
digest=hashlib.sha256(raw).hexdigest()
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),execution_count=None,outputs=[]))
md('''# Kiểm tra 84,4% và 89,4% của Phong trên Kaggle

**Cách dùng:** Import notebook này; Upload gói `phong_kaggle_payload.zip` vào Input; Add Input dataset DROZY; Settings → GPU và Internet; Run All.

Notebook nhỏ, mã và 3 mô hình nằm trong gói ZIP riêng để tránh giới hạn dung lượng mã của Kaggle. Bấm **Upload** ở khung Input, tạo một dataset riêng tư từ `phong_kaggle_payload.zip` và gắn vào notebook. Chương trình nhận được cả ZIP còn nguyên hoặc thư mục Kaggle đã giải nén. Thêm riêng dataset DROZY: `KSS.txt`, `videos_i8`, `timestamps`, `annotations-auto`, `psg`, `pvt-rt` trong cùng thư mục. Gói ZIP mô hình không chứa dữ liệu DROZY. Nếu DROZY còn trong ZIP, giải nén nó vào `/kaggle/working/DROZY` trước bước tìm dữ liệu.

Chấm **36 phiên của 14 người**, KSS ≤5 / ≥6; giữ nguyên cách hiệu chỉnh nền, chọn cấu hình, chia người và trọng số của mã Phong. 84,4%/89,4% là **độ đúng cân bằng**: trung bình tỷ lệ nhận đúng hai nhóm, không phải phần trăm từng khung video.

**Giới hạn:** mô hình PFLD do người dùng cung cấp và mô hình mắt chưa được xác nhận trùng trọng số Phong dùng; phiên bản thư viện gốc chưa biết. Gói kiểm tra kết quả với mã gốc và đầu vào đang có. GPU hỗ trợ PFLD, còn YuNet/đọc video và thầy–trò chạy CPU. Không hứa thời gian chạy cụ thể. Không chạy kiểm định hoán vị 20 lần trong lượt kiểm tra hai số này.
''')
bootstrap='''from pathlib import Path
import hashlib, zipfile, shutil
EXPECTED_ZIP_SHA = __ZIP_SHA__
EXPECTED_FILES = __FILE_HASHES__

def load_bundle(input_root, package):
    input_root, package = Path(input_root), Path(package)
    archives = sorted(input_root.rglob('phong_kaggle_payload.zip')) if input_root.exists() else []
    expanded = sorted(input_root.rglob('source_manifest.json')) if input_root.exists() else []
    archive = next((p for p in archives if hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED_ZIP_SHA), None)
    root = next((p.parent for p in expanded if all((p.parent/n).is_file() and hashlib.sha256((p.parent/n).read_bytes()).hexdigest() == h for n,h in EXPECTED_FILES.items())), None)
    if archive is None and root is None:
        raise RuntimeError('Chưa tìm thấy gói đúng phiên bản. Upload phong_kaggle_payload.zip vào Input, hoặc Add Input dataset đã chứa gói đó. Đây là gói mã/mô hình riêng, ngoài dataset DROZY.')
    package.mkdir(parents=True, exist_ok=True)
    if archive is not None:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if Path(name).is_absolute() or '..' in Path(name).parts:
                    raise RuntimeError('Đường dẫn ZIP không hợp lệ')
            z.extractall(package)
    else:
        for name in EXPECTED_FILES:
            dest = package/name; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(root/name,dest)
    for name, expected in EXPECTED_FILES.items():
        assert hashlib.sha256((package/name).read_bytes()).hexdigest() == expected, f'Tệp bị đổi/hỏng: {name}'
    return package

PACKAGE = load_bundle('/kaggle/input', '/kaggle/working/phong_package')
print('Đã nạp gói mã và mô hình:', PACKAGE)
'''
bootstrap=bootstrap.replace('__ZIP_SHA__',repr(digest)).replace('__FILE_HASHES__',repr({str(f.relative_to(P)).replace('\\','/'):sha(f) for f in files}))
code(bootstrap)
md('''## 1. Cài thư viện

Cài vào thư mục riêng. Bước này cần Internet. Môi trường này được ghi lại trong kết quả; chưa biết có giống phiên bản trên máy Phong không.
''')
code('''import os, sys, subprocess
DEPS = Path('/kaggle/working/phong_deps')
marker = DEPS / '.installed_phong_v1'
if not marker.exists():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(DEPS),
                    '-r', str(PACKAGE / 'requirements-kaggle.txt'), '--upgrade', '--no-warn-conflicts'], check=True)
    marker.write_text('ok')
ENV = dict(os.environ, PYTHONPATH=str(DEPS), PYTHONIOENCODING='utf-8',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
subprocess.run([sys.executable, '-c',
    "import torch, onnxruntime as o; print('GPU:', torch.cuda.is_available()); print('ORT providers:', o.get_available_providers()); assert torch.cuda.is_available(), 'Bật GPU trong Settings'; assert 'CUDAExecutionProvider' in o.get_available_providers()"], env=ENV, check=True)
''')
md('''## 2. Chọn dữ liệu

Để trống `DATA_ROOT` để tự tìm. Nếu có nhiều bộ DROZY, điền đúng đường dẫn thư mục chứa `KSS.txt`.

Nếu sau này có thư mục `features` gốc của Phong, điền `FEATURES_ROOT`: chương trình sẽ dùng nó và bỏ qua các video đã có đặc trưng. Nếu không, để trống để trích lại đủ 36 phiên. Giữ `OUT` để tiếp tục các phiên/vòng đã xong trong cùng phiên Kaggle; khi thay đầu vào hoặc mô hình, dùng thư mục `OUT` mới. Kaggle mới không tự giữ `/kaggle/working` của phiên cũ.
''')
code('''DATA_ROOT = ''       # Ví dụ: /kaggle/input/datasets/ten-ban/drozy/DROZY
FEATURES_ROOT = ''   # Tùy chọn: thư mục .npz gốc Phong đã dùng
OUT = Path('/kaggle/working/phong_kss_results')
TRAIN_JOBS = 2       # Số người được kiểm tra song song trên CPU
EXTRACT_JOBS = 1     # Một tiến trình để tránh tranh GPU

if not DATA_ROOT:
    roots = [Path('/kaggle/input'), Path('/kaggle/working/DROZY')]
    candidates = sorted({p.parent for root in roots if root.exists() for p in root.rglob('KSS.txt')})
    candidates = [p for p in candidates if (p/'pvt-rt').exists() or FEATURES_ROOT]
    if len(candidates) != 1:
        raise RuntimeError(f'Cần chọn DATA_ROOT. Tìm được: {[str(p) for p in candidates]}. Hãy Add Input dataset DROZY đã giải nén.')
    DATA_ROOT = str(candidates[0])
print('DROZY:', DATA_ROOT)
base_command = [sys.executable, '-u', str(PACKAGE/'runner.py'), '--data', DATA_ROOT,
                '--out', str(OUT), '--jobs', str(TRAIN_JOBS), '--extract-jobs', str(EXTRACT_JOBS)]
if FEATURES_ROOT:
    base_command += ['--features', FEATURES_ROOT]
subprocess.run(base_command + ['--stage', 'preflight'], env=ENV, check=True)
''')
md('''## 3. Chạy và lưu kết quả

Trích từng phiên xong sẽ có dòng `EXTRACT`. Sau đó mỗi người kiểm tra xong có dòng `FOLD`. Mã nguồn gốc không in tiến độ theo khung video nên một phiên có thể chờ lâu mới có dòng tiếp theo. Đừng dựa vào mức sử dụng GPU thấp để kết luận chương trình bị treo: nhiều bước dùng CPU.

Luôn đóng gói tệp đã hoàn tất, kể cả khi có lỗi. `phong_results.zip` là gói nhỏ để gửi kiểm tra; `phong_features.zip` chứa dữ liệu trích để tránh làm lại. Nếu còn thiếu phiên, ZIP đặc trưng chỉ là bản chưa đủ.
''')
code('''import shutil, json
OUT.mkdir(parents=True, exist_ok=True)
log_path = OUT/'run.log'
try:
    with log_path.open('a', encoding='utf-8') as log:
        process = subprocess.Popen(base_command + ['--stage', 'all'], env=ENV,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line); log.flush()
        returncode = process.wait()
    if returncode:
        raise RuntimeError(f'Chương trình dừng với mã {returncode}; tải phong_results.zip để xem run.log.')
finally:
    summary_dir = Path('/kaggle/working/phong_result_summary')
    summary_dir.mkdir(exist_ok=True)
    for path in OUT.rglob('*'):
        if path.is_file() and path.suffix in ('.json','.csv','.txt','.log'):
            dest = summary_dir/path.relative_to(OUT); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(path,dest)
    for name in ['runner.py','source_manifest.json','requirements-kaggle.txt']:
        shutil.copyfile(PACKAGE/name, summary_dir/name)
    shutil.make_archive('/kaggle/working/phong_results','zip',summary_dir)
    if (OUT/'features').exists():
        shutil.make_archive('/kaggle/working/phong_features','zip',OUT/'features')
    print('Đã lưu /kaggle/working/phong_results.zip và phong_features.zip nếu có dữ liệu.')
''')
md('''## 4. Đọc kết quả và tải về

Cột `matches_reported_3_decimals` cho biết điểm có khớp 0,844 / 0,894 khi làm tròn ba chữ số không. Đọc `KET_QUA.txt` để biết giới hạn. Gửi lại **phong_results.zip** để điều tra từng phiên; giữ **phong_features.zip** để không phải trích lại. Nếu kết quả khác, không tự đổi ngưỡng hoặc cấu hình để ép trùng hai số.
''')
code('''from IPython.display import display, FileLink
import pandas as pd
if (OUT/'metrics.json').exists():
    display(pd.DataFrame(json.loads((OUT/'metrics.json').read_text())))
    print((OUT/'KET_QUA.txt').read_text())
else:
    print('Chưa có điểm cuối. Xem run.log trong ZIP kết quả.')
for filename in ['phong_results.zip','phong_features.zip']:
    path=Path('/kaggle/working')/filename
    if path.exists(): display(FileLink(str(path)))
''')
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.10')),cells=cells)
for i,c in enumerate(cells):c['id']=f'phong-{i:02d}'
dest=P/'PHONG_KSS_KAGGLE.ipynb';dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
assert dest.stat().st_size<900000,'Notebook vượt ngân sách dung lượng'
shutil.copyfile(dest,P/'PHONG_KSS_KAGGLE_NHO.ipynb')
for p in [P/'runner.py',P/'build_delivery.py',*(P/'original').glob('*.py')]:py_compile.compile(str(p),doraise=True)
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),'<notebook-cell>','exec')
print('Created',dest,'bytes',dest.stat().st_size,'payload',len(raw) if 'raw' in globals() else buffer.getbuffer().nbytes)
