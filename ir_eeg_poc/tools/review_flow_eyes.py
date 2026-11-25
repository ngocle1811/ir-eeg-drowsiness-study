"""Local, sequential review of a synthetic clip; no training labels assigned."""
import argparse, csv, hashlib, importlib.util, json, shutil
from pathlib import Path
import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('output'); a=p.parse_args()
    src=Path(a.video); out=Path(a.output); out.mkdir(parents=True, exist_ok=False)
    crops=out/'crops'; crops.mkdir(); (out/'context').mkdir(); (out/'sheets').mkdir()
    spec=importlib.util.spec_from_file_location('reference',ROOT/'outputs/dmd_continuation_20261106_run01/code/yunet_reference.py')
    ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    model=ROOT/'outputs/research_execution_20261105/dmd/eye_pilot_03'/ref.MODEL
    assert ref.h(model)==ref.MODEL_SHA
    cv2.setNumThreads(1)
    det=cv2.FaceDetectorYN.create(str(model),'',(640,360),.90,.30,5000)
    records=[]; tiles=[]; arrays=[]
    with av.open(str(src)) as con:
        s=con.streams.video[0]; s.codec_context.thread_count=1
        rate=float(s.average_rate)
        for i,f in enumerate(con.decode(s)):
            assert not f.is_corrupt and f.pts is not None
            im=f.to_ndarray(format='bgr24'); assert im.shape[:2]==(720,1280)
            _,faces=det.detect(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA))
            r=ref.crop_record(faces,im,{'frame_index':i,'pts':f.pts,'time_base':str(f.time_base),'seconds':float(f.pts*f.time_base),'labels_from_source':''},crops,f'f{i:04d}')
            records.append(r); pair=[]
            for e in r['eye_crops']:
                arr=cv2.imread(str(crops/e['normalized_file']),cv2.IMREAD_GRAYSCALE)
                assert arr.shape==(16,32); pair.append(arr)
            arrays.append(np.stack(pair) if len(pair)==2 else np.zeros((2,16,32),np.uint8))
            context=im.copy()
            for e in r['eye_crops']:
                x0,y0,x1,y1=e['box_source_xyxy_halfopen']; cv2.rectangle(context,(x0,y0),(x1-1,y1-1),(0,255,0),2)
            cv2.imwrite(str(out/'context'/f'f{i:04d}.jpg'),context)
            tile=Image.new('RGB',(680,160),'#eeeeee'); d=ImageDraw.Draw(tile)
            tile.paste(Image.fromarray(cv2.cvtColor(context,cv2.COLOR_BGR2RGB)).resize((256,144)),(0,16))
            d.text((4,1),f'frame {i:03d} | {r["seconds"]:.3f}s',fill='black')
            for j,e in enumerate(r['eye_crops']):
                x=266+j*207
                d.text((x,2),'image-left' if j==0 else 'image-right',fill='black')
                native=Image.open(crops/e['raw_file']).convert('RGB'); native.thumbnail((195,60)); tile.paste(native,(x,20))
                small=Image.open(crops/e['normalized_file']).convert('RGB')
                tile.paste(small,(x,87));tile.paste(small.resize((128,64),Image.Resampling.NEAREST),(x+48,87))
            tiles.append(tile)
    for start in range(0,len(tiles),20):
        page=Image.new('RGB',(1360,1600),'white')
        for j,t in enumerate(tiles[start:start+20]):page.paste(t,((j%2)*680,(j//2)*160))
        page.save(out/'sheets'/f'page_{start//20+1:02d}.jpg',quality=95)
    np.save(out/'eyes_gray_32x16.npy',np.stack(arrays))
    (out/'records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={'source':str(src),'sha256':ref.h(src),'frames':len(records),'fps':rate,'duration_seconds':len(records)/rate,'frames_with_two_eye_crops':sum(len(r['eye_crops'])==2 for r in records),'model_sha256':ref.h(model),'contract':'YuNet prototype .90*d by .45*d; gray INTER_AREA 32x16; NOT identical to E4A 68-point landmark contract','human_review_completed':False,'training_labels_assigned':False,'eye_order':['right_eye_as_api','left_eye_as_api'],'source_type':'Google Flow synthetic RGB, not measured IR'}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'human_review.csv').open('w',newline='',encoding='utf-8-sig') as fh:
        w=csv.writer(fh);w.writerow(['frame_index','seconds','eye_as_api','native_state','model_crop_state','crop_ok','reviewer','notes'])
        for r in records:
            for e in r['eye_crops']:w.writerow([r['frame_index'],r['seconds'],e['name'],'','','','',''])
    shutil.copy2(src,out/'source.mp4')
    html='''<!doctype html><meta charset="utf-8"><title>Kiểm tra mắt Flow</title><style>body{background:#171a20;color:#eee;font:18px system-ui;max-width:1400px;margin:24px auto}img{width:100%}video{width:640px;max-width:100%}</style><h1>Kiểm tra mắt trong video Flow</h1><p>Ảnh trái: khung gốc có hộp cắt. Mỗi mắt: vùng cắt gốc, ảnh xám 32 × 16 ở kích thước thật và phóng 4 lần bằng cách lặp pixel (không thêm chi tiết). image-left/right là phía trên màn hình.</p><p>Cắt bằng YuNet thử nghiệm; chưa phải đúng quy tắc 68 điểm của E4A. Chưa có nhãn người duyệt.</p><video controls src="source.mp4"></video>'''
    for k in range((len(tiles)+19)//20):html+=f'<h2>Khung {k*20}–{min(len(tiles)-1,k*20+19)}</h2><img src="sheets/page_{k+1:02d}.jpg">'
    (out/'XEM_KIEM_TRA.html').write_text(html,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__': main()
