import json
from pathlib import Path
P=Path(__file__).parent
nb=json.loads((P/'PHONG_FULL_V2.ipynb').read_text(encoding='utf-8'))
resolver=(P/'data_input.py').read_text(encoding='utf-8')
for cell in nb['cells']:
    src=''.join(cell['source'])
    if cell['cell_type']=='code' and src.startswith("DATA_ROOT=''"):
        a=src.index('if not DATA_ROOT:');b=src.index('CMD=',a)
        src=src[:a]+resolver+"\nDATA_ROOT=resolve_data(['/kaggle/input','/kaggle/working/DROZY'],WORK,DATA_ROOT)\nprint('DROZY hợp lệ:',DATA_ROOT)\n"+src[b:]
        cell['source']=src.splitlines(True)
    if cell['cell_type']=='markdown' and '## 2.' in src:
        cell['source']=['## 2. Kiểm tra dữ liệu DROZY trước khi chạy\n\nUpload **DROZY_KSS_INPUT.zip** vào Input, ngoài gói mã PHONG_FULL_V2.zip. Bộ đọc nhận ZIP hoặc thư mục đã giải nén; kiểm đủ 181 tệp cho 36 phiên. Nếu đã có dataset DROZY đầy đủ thì dùng trực tiếp. Không cần đoán đường dẫn. Khi không tìm thấy dữ liệu, xem DROZY_INPUT_CHECK.json để biết các Input thực tế.\n\nGiữ FULL_STUDY=True. Không dùng features được trích bằng PFLD cũ.\n']
nb['cells'][0]['source'].insert(0,'**BẢN SỬA NHẬN DỮ LIỆU:** dùng cùng PHONG_FULL_V2.zip đã tải; thêm DROZY_KSS_INPUT.zip vào Input. Log lần mới đã xác nhận GPU hoạt động.\n\n')
for cell in nb['cells']:
    if cell['cell_type']=='code':compile(''.join(cell['source']),'<cell>','exec')
out=P/'PHONG_FULL_V2_DATAFIX.ipynb';out.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8');assert out.stat().st_size<900000
print('NOTEBOOK',out,out.stat().st_size)
