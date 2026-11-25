/* Reuse session renewal; keep drafts on conflict, reload and clip changes. */
(() => {
  const $ = id => document.getElementById(id);
  const form = $('content-form');
  const visibilityLabel = document.createElement('label');
  visibilityLabel.textContent = 'Độ nhìn rõ cặp mắt';
  const visibilitySelect = document.createElement('select'); visibilitySelect.name = 'visibility';
  for (const [value,text] of [['unknown','Chưa xác nhận'],['visible','Hai mắt nhìn rõ'],['partially_visible','Chỉ một phần / một mắt nhìn rõ'],['occluded','Không quan sát được mắt']]) {
    const option = document.createElement('option'); option.value = value; option.textContent = text; visibilitySelect.append(option);
  }
  visibilityLabel.append(visibilitySelect); form.elements.state.parentElement.after(visibilityLabel);
  const conflictPanel = document.createElement('div');
  conflictPanel.hidden = true;
  const latestNote = document.createElement('p');
  const rebase = document.createElement('button');
  rebase.type = 'button'; rebase.textContent = 'Đã đối chiếu bản mới · giữ nháp để lưu tiếp';
  conflictPanel.append(latestNote, rebase); form.append(conflictPanel);
  let selected = null, detail = null, rows = [], outputsViewed = false;
  let frameViews = [];
  const key = id => `comparison-draft:${window.WB_RUN}:${id}`;
  const decisionLabel = value => ({accepted_by_human:'Người duyệt đồng ý',needs_review:'Cần xem tiếp',partial_accept:'Dùng một phần',rejected:'Loại',usable:'Dùng được',unusable:'Không dùng được',unknown:'Chưa rõ',ok:'Có đầu vào',missing_face:'Không thấy mặt',crop_error:'Cắt ảnh lỗi',invalid_points:'Điểm lỗi',missing_output:'Chưa có đầu ra'}[value] || value);
  function status(text) { $('comparison-status').textContent = text; }
  function draft() {
    if (!selected) return;
    const data = Object.fromEntries(new FormData(form));
    data.viewed = form.elements.viewed.checked;
    data.confirmed = form.elements.confirmed.checked;
    data.version = Number(form.dataset.version);
    data.outputsViewed = outputsViewed;
    localStorage.setItem(key(selected), JSON.stringify(data));
  }
  form.addEventListener('input', draft);
  async function request(url, body) {
    const response = await window.workbenchFetch(url, body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || 'Chưa lưu được; nháp vẫn được giữ.');
    return result;
  }
  async function refresh() {
    rows = (await request('/api/comparison')).rows;
    const clips = [...new Map(rows.map(r => [r.clip_id, r])).values()].sort((a,b) => {
      const priority = r => !r.content_review ? 0 : r.input_reviews.length ? 1 : 2;
      return priority(a)-priority(b);
    });
    $('clip-list').replaceChildren();
    for (const r of clips) {
      const button = document.createElement('button'); button.className = 'secondary';
      button.textContent = r.clip_id + ' · ' + (r.content_annotation?.confirmed ? 'đã có nhãn đoạn' : r.content_review ? 'đã có nhận xét; cần nhãn đoạn' : 'cần xem nội dung');
      button.onclick = () => select(r.clip_id).catch(e => status(e.message));
      $('clip-list').append(button);
    }
    status(`${clips.length} clip; giữ cả đầu ra thiếu trong danh mục chung.`);
  }
  async function select(id, saveDraft = true) {
    if (saveDraft) draft();
    const next = await request('/api/comparison/detail/' + encodeURIComponent(id));
    selected = id; detail = next;
    frameViews = [];
    conflictPanel.hidden = true;
    const row = detail.rows[0], annotation = row.content_annotation;
    $('clip-detail').hidden = false;
    $('clip-title').textContent = id;
    $('source-video').src = '/media/clip/' + encodeURIComponent(id);
    $('source-review').textContent = 'Nhận xét nguồn đã lưu: ' + (row.content_review?.note ?? 'chưa có') + ' · Quyết định: ' + decisionLabel(row.content_review?.decision ?? 'chưa có');
    form.reset();
    form.dataset.version = annotation?.version || 0;
    const saved = JSON.parse(localStorage.getItem(key(id)) || 'null');
    const data = saved || annotation || {};
    outputsViewed = Boolean(saved?.outputsViewed || annotation?.assisted_by?.includes('model_outputs_viewed'));
    for (const field of ['note','reviewer_id','start','end','state','visibility']) if (data[field] !== undefined) form.elements[field].value = data[field];
    for (const field of ['viewed','confirmed']) form.elements[field].checked = Boolean(data[field]);
    if (saved) form.dataset.version = saved.version; // stale drafts must conflict, never silently overwrite
    $('branch-detail').hidden = true;
    $('branch-detail').replaceChildren();
    if (saved) status('Đã khôi phục nháp của clip này.');
  }
  $('show-branches').onclick = () => {
    outputsViewed = true; draft();
    frameViews = [];
    const target = $('branch-detail'); target.hidden = false; target.replaceChildren();
    for (const row of detail.rows) {
      const card = document.createElement('section'); card.className = 'branch';
      card.dataset.pipelineId = row.pipeline_id || '';
      const title = document.createElement('h3'); title.textContent = row.branch === 'image' ? 'Luồng ảnh' : 'Luồng tọa độ'; card.append(title);
      const info = document.createElement('p'); info.textContent = (row.crop_version === 'unknown' ? 'Chưa biết cách cắt' : row.crop_version) + ' · ' + row.missing.join('; '); card.append(info);
      if (row.equivalence_status === 'unverified_esp') { const p = document.createElement('p'); p.textContent = 'Cấu hình tham khảo trên máy tính · chưa xác nhận tương đương bản ESP. Điểm bám thành công chưa xác nhận mắt nhìn rõ.'; card.append(p); }
      for (const review of row.input_reviews) {
        const p = document.createElement('p'); p.textContent = 'Kiểm đầu vào: ' + decisionLabel(review.decision) + ' · khung ' + (review.scope.frame_indices || []).join(', ') + ' · ' + review.note; card.append(p);
      }
      for (const eid of row.extraction_ids) {
        const extraction = detail.extractions.find(e => e.id === eid);
        const sampledFrames = extraction.frames.length > 6;
        const frameTarget = document.createElement('div'); card.append(frameTarget);
        let currentFrames = extraction.frames;
        const drawFrames = () => {
          frameTarget.replaceChildren();
          for (const frame of currentFrames) {
          const holder = document.createElement('div'); holder.className = 'input-pair';
          holder.dataset.frameIndex = frame.frame_index;
          const caption = document.createElement('p'); caption.textContent = `Khung ${frame.frame_index} · giây phát ${frame.capture_seconds.toFixed(3)} · giây nguồn ${(frame.source_seconds ?? frame.capture_seconds).toFixed(3)} · ${decisionLabel(frame.status)} · ${frame.reason || ''}`; holder.append(caption);
          const seek = document.createElement('button'); seek.type = 'button'; seek.textContent = 'Tua nguồn tới khung này'; seek.onclick = () => { $('source-video').currentTime = frame.capture_seconds; }; holder.append(seek);
          const source = document.createElement('img'); source.src = `/frame/clip/${selected}?index=${frame.frame_index}`; source.alt = 'Ảnh nguồn cùng khung'; source.style.width = '256px'; holder.append(source);
          (frame.input_images || []).forEach((_, eye) => { const img = document.createElement('img'); img.src = `/comparison-input/${eid}/${frame.frame_index}/${eye}`; img.alt = `Ảnh thực đưa vào mô hình, vị trí ${eye}`; holder.append(img); });
          if (frame.points && frame.coordinate_system === 'source_pixels') {const overlay = document.createElement('img'); overlay.src = `/comparison-overlay/${eid}/${frame.frame_index}`; overlay.alt = 'Điểm vẽ trên ảnh gốc cùng khung'; overlay.style.width = '256px'; holder.append(overlay);}
          if (frame.pair_closed_score !== undefined) {const p = document.createElement('p'); p.textContent = 'Điểm máy nghiêng về nhắm (0–1), chưa là nhãn: ' + frame.pair_closed_score.toFixed(4); holder.append(p);}
          if (frame.eye_ratios) {const p = document.createElement('p'); p.textContent = 'EAR, tỷ số độ mở mí trên bề ngang mắt · nhóm 36–41 / 42–47 · ' + frame.eye_ratios.map(v => v === null ? 'thiếu' : v.toFixed(4)).join(' / ') + '. Chưa có ngưỡng phân loại PFLD.'; holder.append(p);}
          if (frame.visibility) {const p = document.createElement('p'); p.textContent = 'Độ nhìn rõ theo nhãn · ' + (frame.visibility === 'unknown' ? 'chưa xác nhận' : frame.visibility); holder.append(p);}
          const humanLabel = row.content_annotation?.confirmed && row.content_annotation.eye_labels.find(l => l.start <= frame.capture_seconds && frame.capture_seconds < l.end);
          if (humanLabel) {const p = document.createElement('p'); p.textContent = 'Nhãn đoạn người duyệt đã lưu · ' + humanLabel.state + ' · độ nhìn rõ ' + (humanLabel.visibility || 'chưa ghi'); holder.append(p);}
          frameTarget.append(holder);
          }
        };
        if (sampledFrames) {
          const range = document.createElement('input'); range.type = 'range'; range.min = '0'; range.max = String(extraction.frames.length - 1); range.value = '0'; range.setAttribute('aria-label','Khung ' + row.branch); card.prepend(range);
          const update = index => { range.value = String(index); currentFrames = [extraction.frames[index]]; drawFrames(); };
          range.oninput = () => { const f = extraction.frames[Number(range.value)]; $('source-video').currentTime = f.capture_seconds; update(Number(range.value)); };
          frameViews.push(() => {
            const t = $('source-video').currentTime;
            let index = extraction.frames.findIndex(f => f.capture_seconds > t + 1e-5) - 1;
            if (index === -2) index = extraction.frames.length - 1;
            index = Math.max(0,index);
            if (currentFrames.length !== 1 || currentFrames[0] !== extraction.frames[index]) update(index);
          });
          update(0);
        } else drawFrames();
        const check = document.createElement('button'); check.textContent = 'Xác nhận chỉ các ảnh mẫu đang hiển thị dùng được';
        const sampled = extraction.frames.filter(f=>f.status==='ok').map(f=>f.frame_index).sort((a,b)=>a-b);
        const alreadyReviewed = row.input_reviews.some(r=>r.decision==='usable' && r.confirmed &&
          JSON.stringify([...(r.scope.frame_indices || [])].sort((a,b)=>a-b))===JSON.stringify(sampled) &&
          (r.extraction_versions || []).some(v=>v.id===eid && v.frames_sha256===extraction.frames_sha256));
        if (alreadyReviewed) {check.disabled = true; check.textContent = 'Đã xác nhận các ảnh mẫu này · không cần duyệt lại';}
        check.onclick = async () => {
          try {
            const scope = {frame_indices:currentFrames.filter(f => f.status === 'ok').map(f => f.frame_index)};
            const old = row.input_reviews.find(r => JSON.stringify(r.scope) === JSON.stringify(scope));
            await request('/api/action/comparison_input_review', {clip_id:selected,pipeline_id:row.pipeline_id,scope,version:old?.version || 0,reviewer_id:form.elements.reviewer_id.value,reviewer_type:'human',confirmed:true,decision:'usable',note:'Xác nhận các ảnh mẫu hiển thị.'});
            status('Đã lưu đúng phiên bản và khung mẫu; không mở rộng sang cả video.');
          } catch (e) { status(e.message); }
        }; card.append(check);
        if (sampledFrames) { check.textContent = 'Xác nhận chỉ khung đang hiển thị dùng được'; check.disabled = false; }
      }
      target.append(card);
    }
    frameViews.forEach(update => update());
  };
  $('source-video').addEventListener('timeupdate', () => frameViews.forEach(update => update()));
  form.onsubmit = async event => {
    event.preventDefault(); draft();
    try {
      const d = Object.fromEntries(new FormData(form));
      const labels = d.start !== '' && d.end !== '' ? [{start:Number(d.start),end:Number(d.end),state:d.state,visibility:d.visibility}] : (detail.rows[0].content_annotation?.eye_labels || []);
      await request('/api/action/comparison_annotation', {clip_id:selected,version:Number(form.dataset.version),reviewer_id:d.reviewer_id,reviewer_type:'human',note:d.note,viewed:form.elements.viewed.checked,confirmed:form.elements.confirmed.checked,eye_labels:labels,assisted_by:outputsViewed ? ['model_outputs_viewed'] : []});
      localStorage.removeItem(key(selected));
      await select(selected, false); status('Đã lưu. Nhận xét nguồn và lịch sử được giữ.');
    } catch (e) {
      status(e.message + ' Nháp còn trên máy. Nếu có xung đột, đối chiếu bản mới trước khi lưu lại.');
      const latest = await request('/api/comparison/detail/' + encodeURIComponent(selected));
      const annotation = latest.rows[0].content_annotation;
      if ((annotation?.version || 0) !== Number(form.dataset.version)) {
        latestNote.textContent = 'Bản mới đã lưu: ' + (annotation?.note || '(trống)');
        conflictPanel.hidden = false;
        rebase.onclick = () => { form.dataset.version = annotation?.version || 0; detail = latest; draft(); conflictPanel.hidden = true; status('Đã giữ nháp và đối chiếu phiên bản mới. Bấm Lưu khi xong.'); };
      }
    }
  };
  $('export-comparison').onclick = async () => { try { status('Đã xuất: ' + (await request('/api/action/comparison_export', {})).path); } catch (e) { status(e.message); } };
  refresh().then(async () => {
    const params = new URLSearchParams(location.search);
    if (params.get('clip')) {
      await select(params.get('clip'));
      const frame = Number(params.get('frame'));
      const found = detail.extractions.flatMap(e => e.frames).find(r => r.frame_index === frame);
      if (found) $('source-video').addEventListener('loadedmetadata', () => { $('source-video').currentTime = found.capture_seconds; }, {once:true});
    }
  }).catch(e => status(e.message));
})();
