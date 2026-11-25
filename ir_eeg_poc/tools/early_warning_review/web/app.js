'use strict';
let state, current, baseline='', busy=false, stopAt=null, mode='target', mediaGeneration=0;
const $=id=>document.getElementById(id), video=$('video');
const descriptions={missing_immediate_O2_neighbor_resolve_onset_or_singleton:'Ô trống sát O2: cần xác định khởi đầu, kết thúc hoặc O2 đứng riêng.',existing_user_flag_source_quality:'Đoạn đã có O2 nhưng anh/chị đã gắn cờ video giật; cần xem lại chất lượng.'};
const clock=t=>`${Math.floor(t/60).toString().padStart(2,'0')}:${(t%60).toFixed(1).padStart(4,'0')}`;
const formValue=()=>({label:document.querySelector('input[name="label"]:checked')?.value||null,note:$('note').value,unknown_reason:$('unknownReason').value,viewed:$('viewed').checked});
const dirty=()=>JSON.stringify(formValue())!==baseline;
function syncDirty(){$('dirty').hidden=!dirty();$('unknownBox').hidden=formValue().label!=='unknown';}
function message(text,kind=''){ $('message').textContent=text;$('message').className=kind; }
function progress(){const done=Object.values(state.records).filter(r=>r.status==='completed').length;$('progress').textContent=`Đã quyết định ${done} / ${state.queue.length} ô`;}
function renderList(){
  const filter=$('filter').value, list=$('queue');list.replaceChildren();
  for(const q of state.queue){
    const r=state.records[q.queue_id],done=r?.status==='completed';
    if(filter==='pending'&&done||filter==='completed'&&!done||['1','2','3'].includes(filter)&&q.priority!==filter)continue;
    const button=document.createElement('button');button.type='button';button.className='queue-item'+(q.queue_id===current?.queue_id?' active':'');button.dataset.id=q.queue_id;
    const title=document.createElement('strong');title.textContent=`${done?'✓ ':''}${q.queue_id} · ${q.session_id} · ${clock(+q.start_seconds)}–${clock(+q.end_seconds)}`;
    const sub=document.createElement('span');sub.textContent=`Ưu tiên ${q.priority} · ${done?'Đã quyết định '+(r.label==='unknown'?'chưa xác định':r.label):r?'Đã lưu nhận xét · chưa hoàn tất':'Chưa duyệt'}`;
    button.append(title,sub);button.onclick=()=>select(q.queue_id);list.append(button);
  }progress();
}
function setForm(record){
  document.querySelectorAll('input[name="label"]').forEach(x=>x.checked=x.value===(record?.label||''));
  $('note').value=record?.note||'';$('unknownReason').value=record?.unknown_reason||'';$('viewed').checked=record?.viewed||false;
  baseline=JSON.stringify(formValue());syncDirty();
}
function setBusy(value){busy=value;['saveNote','saveComplete','saveNext'].forEach(id=>$(id).disabled=value);}
async function select(qid,skipPrompt=false){
  if(busy)return;
  if(current?.queue_id===qid)return;
  if(!skipPrompt&&current&&dirty()&&!confirm('Nhận xét hoặc mức vừa chọn chưa được lưu. Bỏ phần chưa lưu để đổi đoạn?'))return;
  video.pause();stopAt=null;
  current=state.queue.find(x=>x.queue_id===qid);localStorage.setItem('plan01_review_'+state.meta.queue_sha256,qid);
  const q=current,r=state.records[qid];
  $('priority').textContent=`Ưu tiên ${q.priority} · Người ${q.subject_id}`;
  $('itemTitle').textContent=`${q.queue_id} · Phiên ${q.session_id} / nguồn ${q.source_key}`;
  $('interval').textContent=`Chỉ chấm [${q.start_seconds}, ${q.end_seconds}) giây nguồn · ${clock(+q.start_seconds)}–${clock(+q.end_seconds)}`;
  $('itemState').textContent=r?.status==='completed'?'Đã lưu quyết định':r?'Nhận xét đã lưu':'Chưa duyệt';
  $('reason').textContent=descriptions[q.reason]||(q.reason.startsWith('random_')?'Mẫu kiểm O0/O1 ngoài vùng đã biết O2: kiểm nguy cơ bỏ sót.':'Bổ sung đúng ô trống để hoàn thiện một khoảng tương lai của người 2.');
  $('oldLabel').textContent=q.existing_label?`Nhãn gốc để đối chiếu: ${q.existing_label}`:'Nhãn gốc: chưa chấm — chưa biết, không phải O0';
  const original=state.meta.original_records[qid];$('oldNote').textContent=original?.notes?`Nhận xét gốc: ${original.notes}`:'';
  $('mediaError').hidden=true;$('history').textContent='';setForm(r);renderList();
  message(r?`Đã có bản lưu số ${r.revision}. ${r.status==='completed'?'Quyết định đã hoàn tất.':'Chưa hoàn tất quyết định mức O.'}`:'Chưa có quyết định mới cho mục này.');
  const source=`/media/${q.session_id}.mp4`,generation=++mediaGeneration;
  function ready(){if(generation!==mediaGeneration)return;video.currentTime=Math.max(0,+q.player_start_seconds);$('playMode').textContent='Bấm xem đoạn; video sẽ tự dừng ở cuối khoảng đã chọn.';}
  if(video.getAttribute('src')!==source){video.src=source;video.load();video.onloadedmetadata=ready;}else ready();
}
async function play(context){
  if(!current)return;
  const q=current,offset=state.meta.sessions[q.session_id].source_offset_seconds;
  const start=context?+q.context_start_seconds:+q.start_seconds,end=context?+q.context_end_seconds:+q.end_seconds;
  mode=context?'context':'target';stopAt=end-offset;
  if(video.readyState<1)await new Promise((resolve,reject)=>{video.addEventListener('loadedmetadata',resolve,{once:true});video.addEventListener('error',reject,{once:true});});
  video.currentTime=Math.max(0,start-offset);video.playbackRate=+$('speed').value;
  $('playMode').textContent=context?`Đang xem bối cảnh [${start}, ${end}) giây. Chỉ quyết định nhãn cho [${q.start_seconds}, ${q.end_seconds}).`:`Đang xem đúng đoạn mục tiêu [${start}, ${end}) giây nguồn.`;
  try{await video.play();}catch{message('Chưa phát được video. Bấm lại nút phát hoặc kiểm tệp video.','error');}
}
function tick(){
  if(current&&video.readyState>=1){const offset=state.meta.sessions[current.session_id].source_offset_seconds;const t=video.currentTime+offset;const inside=t>=+current.start_seconds&&t<+current.end_seconds;
    $('clock').textContent=`Giây nguồn: ${t.toFixed(3)} · ${inside?'TRONG đoạn mục tiêu':'ngoài đoạn mục tiêu'}`;
    if(stopAt!==null&&!video.paused&&video.currentTime>=stopAt){video.pause();stopAt=null;}
  }requestAnimationFrame(tick);
}
async function save(complete,next){
  if(!current||busy)return;
  const qid=current.queue_id,values=formValue();
  if(complete&&!values.label)return message('Chọn O0/O1/O2 hoặc Chưa xác định. Có thể dùng nút Lưu nhận xét khi chưa quyết định mức.','error');
  if(complete&&values.label==='unknown'&&!values.unknown_reason.trim()&&!values.note.trim())return message('Ghi lý do chưa xác định để lần sau biết vì sao còn thiếu.','error');
  setBusy(true);message('Đang lưu xuống máy…');
  try{
    const response=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-App-Token':state.token},body:JSON.stringify({...values,queue_id:qid,complete,expected_revision:state.records[qid]?.revision||0})});
    const result=await response.json();if(!response.ok)throw Error(result.error||'Chưa lưu được.');
    state.records[qid]=result.record;baseline=JSON.stringify(formValue());syncDirty();renderList();
    const done=result.record.status==='completed';$('itemState').textContent=done?'Đã lưu quyết định':'Nhận xét đã lưu';message(done?'Đã lưu quyết định thành công.':'Đã lưu nhận xét / bản đang chọn. Mục này chưa được tính hoàn tất.','success');
    if(next){setBusy(false);const index=state.queue.findIndex(q=>q.queue_id===qid);const order=[...state.queue.slice(index+1),...state.queue.slice(0,index)];const pending=order.find(q=>state.records[q.queue_id]?.status!=='completed');
      if(pending){await select(pending.queue_id,true);message(`Đã lưu ${qid}. Đang mở ${pending.queue_id} chưa duyệt.`,'success');}
      else message('Đã lưu đủ quyết định cho toàn bộ hàng đợi. Anh/chị có thể xuất kết quả và lịch sử.','success');
    }
  }catch(error){message(`${error.message} Bản đang nhập vẫn ở đây.`,'error');}finally{setBusy(false);}
}
$('form').addEventListener('submit',e=>e.preventDefault());$('form').addEventListener('input',syncDirty);$('form').addEventListener('change',syncDirty);
$('filter').onchange=renderList;$('playTarget').onclick=()=>play(false);$('playContext').onclick=()=>play(true);
$('speed').onchange=()=>video.playbackRate=+$('speed').value;
$('saveNote').onclick=()=>save(false,false);$('saveComplete').onclick=()=>save(true,false);$('saveNext').onclick=()=>save(true,true);
$('historyButton').onclick=async()=>{try{const response=await fetch('/api/history?queue_id='+encodeURIComponent(current.queue_id));if(!response.ok)throw Error('Không tải được.');const history=await response.json();$('history').textContent=history.length?JSON.stringify(history,null,2):'Mục này chưa có bản lưu.';}catch(e){message(e.message,'error');}};
video.onerror=()=>{$('mediaError').textContent='Không mở được video bản xem. Nhận xét đang nhập vẫn được giữ; kiểm đường dẫn video hoặc mở lại ứng dụng.';$('mediaError').hidden=false;};
window.addEventListener('beforeunload',e=>{if(current&&dirty()){e.preventDefault();e.returnValue='';}});
(async()=>{try{const response=await fetch('/api/state');if(!response.ok)throw Error('Không đọc được danh sách.');state=await response.json();$('testBanner').hidden=!state.test_mode;$('storage').textContent=`Kho lưu riêng: ${state.work_directory}\\review_decisions.sqlite3. Mỗi lần lưu tạo một phiên bản, không ghi đè lịch sử.`;const remembered=localStorage.getItem('plan01_review_'+state.meta.queue_sha256);await select(state.queue.some(q=>q.queue_id===remembered)?remembered:state.queue.find(q=>state.records[q.queue_id]?.status!=='completed')?.queue_id||state.queue[0].queue_id);requestAnimationFrame(tick);}catch(e){$('itemTitle').textContent='Chưa mở được dữ liệu';message(e.message,'error');}})();
