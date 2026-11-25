"""Save Codex observations and five short sampled previews for correction."""
import csv,json
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs/eye_fast_review_20261117_run01'
rows=json.loads((out/'priority_rows.json').read_text())
with np.load(ROOT/'outputs/eye_learning_20261117_run02/current_O_final/data.npz') as z:
    a={k:z[k] for k in ['eye_images','actual_times','frame_indices']}
first=[240,239,179,232,238]
specific={240:'Tay che vùng mắt trong một phần đoạn; khung toàn cảnh 417,04 giây xác nhận tay ở trước mắt. Phần che phải là chưa quan sát được, không tự là nhắm.',
239:'Mắt hẹp/khép trong nhiều mẫu, vùng mắt rất ít chi tiết. Cần xác nhận phần thực sự nhắm và phần chưa rõ; chưa chốt thời lượng.',
179:'Nhiều mẫu mở, xen các mẫu khép/hẹp; toàn cảnh có đổi hướng nhìn. Chưa đủ để quy toàn bộ đoạn thành mắt nhắm hoặc kết luận nhãn O1 sai.',
232:'Mắt có vẻ mở trong 25 mẫu đã xem; chưa thấy nhắm kéo dài trong các mẫu. Không loại trừ chớp giữa hai mẫu và không tự đổi O1.',
238:'Nhiều lần hẹp/khép xen mở trong ảnh mẫu; cần xem diễn biến để phân biệt chớp với khép lâu. Chưa đo mốc nhắm.'}
observations=[]
for ordinal,r in enumerate(rows):
    i=int(r['index']);r=dict(r)
    r.update(machine_observation=specific.get(i,'Phần lớn mẫu thấy mắt mở, có mẫu hẹp/khép xen kẽ; chưa thấy bằng chứng đủ để gán cả đoạn là nhắm kéo dài. Cần giữ riêng nhãn O1 với trạng thái mắt.'),
      evidence=f'eyes_{ordinal//4+1}.jpg',review_scope='25 sampled eye pairs in final5s, 5Hz; not full-rate event timing',
      human_decision='',human_correction='',human_confirmed=False,first_batch=i in first)
    observations.append(r)
    if i not in first:continue
    cap=cv2.VideoCapture(str(ROOT/'data/DROZY/videos_i8'/f"{r['source_key']}.mp4"))
    writer=cv2.VideoWriter(str(out/f'review_{i}_sampled5Hz.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(512,520))
    for k in range(125,150):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(a['frame_indices'][i,k]));ok,frame=cap.read();assert ok
        frame=cv2.resize(frame,(512,424));panel=np.zeros((520,512,3),np.uint8);panel[:424]=frame
        pair=np.concatenate(a['eye_images'][i,k],axis=1)
        if pair.max()<=1:pair=pair*255
        tile=cv2.resize(pair.astype('uint8'),(256,64),interpolation=cv2.INTER_NEAREST)
        panel[424:488,128:384]=cv2.cvtColor(tile,cv2.COLOR_GRAY2BGR)
        cv2.putText(panel,f"{i} source {a['actual_times'][i,k]:.2f}s frame {a['frame_indices'][i,k]} sampled5Hz",(5,510),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
        writer.write(panel)
    writer.release();cap.release()
(out/'machine_observations.json').write_text(json.dumps(observations,ensure_ascii=False,indent=2),'utf8')
with (out/'BAN_CHI_CAN_SUA.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(observations[0]));w.writeheader();w.writerows(sorted(observations,key=lambda r:(not r['first_batch'],int(r['index']))))
lines=['# Chỉ xác nhận hoặc sửa nhận xét có sẵn','',
'Tôi đã xem 700 cặp ảnh mẫu (28 đoạn × 25 mẫu), ở nhịp 5 lần/giây. Đã đối chiếu thêm 15 khung toàn cảnh của 5 đoạn đại diện. Đây là duyệt sơ bộ đầu vào thật của mô hình; chưa đo chính xác chớp ngắn hoặc mốc nhắm.', '',
'Bắt đầu bằng 5 đoạn dưới, tổng 25 giây phát mẫu. Bạn chỉ cần trả lời: `240: đồng ý; 239: sửa ...; ...` hoặc ghi chưa rõ. Không cần tự điền CSV. Các clip có toàn cảnh và ảnh mắt; mốc hiển thị là thời gian nguồn. Video xem nhanh dùng 5 mẫu/giây nên không dùng để đo chớp ngắn.', '']
for i in first:
    r=next(r for r in observations if int(r['index'])==i)
    lines += [f"- **{i} — {r['source_key']}, {r['start']}–{r['end']} giây:** {r['machine_observation']} [Xem đoạn](review_{i}_sampled5Hz.mp4)"]
lines+=['','[Ảnh toàn cảnh đối chiếu](full_context.jpg). [Nhận xét sẵn cho cả 28 đoạn](BAN_CHI_CAN_SUA.csv).', '',
'28 cửa sổ 5 giây được gom thành 16 khoảng liền nhau, tổng 140 giây nguồn. Chỉ mở rộng kiểm nếu 5 đoạn đầu cho thấy nhận xét máy sai hoặc còn mâu thuẫn. Nếu cần đo sự kiện ngắn, trợ lý sẽ trích đủ khung nguồn riêng quanh sự kiện đó. Không yêu cầu bạn duyệt từng khung của toàn bộ kho.', '',
'Đây là đề xuất của trợ lý; các ô xác nhận người thật đang trống. Nhãn O gốc giữ nguyên. Những đoạn chưa nhìn rõ không được đổi thành mắt nhắm.']
(out/'XEM_VA_SUA.md').write_text('\n'.join(lines),'utf8')
print('Saved 28 proposals and 5 sampled previews')
