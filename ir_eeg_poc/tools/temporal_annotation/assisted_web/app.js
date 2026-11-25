'use strict';

const $ = id => document.getElementById(id);
const video = $('video');
const kinds = {eye_closed: 'Mắt gần khép', yawn: 'Ngáp', head_nod: 'Gật/rũ đầu', blur: 'Hình mờ',
  eye_occluded: 'Mắt bị che', face_turned: 'Mặt quay đi', face_missing: 'Mất mặt', blink_cluster: 'Cụm chớp mắt'};
const labels = {pending: 'Chờ xử lý', confirmed: 'Đã xác nhận', uncertain: 'Chưa chắc', rejected: 'Đã bỏ gợi ý',
  reviewed: 'Đã rà, nhìn đủ', limited: 'Đã rà, có giới hạn', unobservable: 'Không nhìn được', saved: 'Đã lưu nhận xét'};
const state = {records: new Map(), maps: new Map(), history: [], generation: 0, selection: 0};
const seconds = t => Number(t).toFixed(3);
const range = item => `${seconds(item.start)}–${seconds(item.end)} giây`;
const overlaps = (a, b) => a.session_id === b.session_id && a.start < b.end && a.end > b.start;
const localTime = t => new Date(t).toLocaleString('vi-VN', {timeZone: 'Asia/Bangkok'});
const hintFor = item => state.records.get(`hint:${item.id}`);

function message(value, error = false) {
  $('message').textContent = value;
  $('message').classList.toggle('error', error);
}

async function request(path, body) {
  const response = await fetch(path, body && {method: 'POST', headers: {
    'Content-Type': 'application/json', 'X-App-Token': state.token
  }, body: JSON.stringify(body)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Không đọc được kết quả.');
  return result;
}

function items() {
  const mode = $('mode').value;
  const session = $('sessionFilter').value;
  const priority = $('priorityFilter').value;
  const status = $('statusFilter').value;
  let base = state.data[mode];
  if (mode === 'manual') base = [...state.records.values()].filter(r => r.id.startsWith('manual:'));
  if (mode === 'hints') base = [...state.data.regions, ...state.data.candidates].filter(hintFor);
  return base.filter(item => {
    const saved = mode === 'hints' || (state.records.get(item.id)?.status || 'pending') !== 'pending';
    return (!session || session === item.session_id) && (!priority || mode === 'manual' || +priority === item.priority)
      && (!status || saved === (status === 'saved')) && (!state.scope || overlaps(state.scope, item));
  });
}

function renderList() {
  const list = items();
  $('count').textContent = `${list.length} mục · thời gian theo video nguồn`;
  $('scope').hidden = !state.scope;
  if (state.scope) $('scopeText').textContent = `${state.scope.session_id} · ${range(state.scope)}`;
  $('next').disabled = !list.some(item => item.id !== state.item?.id);
  $('items').replaceChildren(...list.map(item => {
    const button = document.createElement('button');
    const status = state.records.get(item.id)?.status || 'pending';
    const title = item.type ? kinds[item.type] : `Ưu tiên ${item.priority}`;
    const position = Number.isFinite(item.start) ? range(item) : 'Mốc đã bỏ';
    const progress = $('mode').value === 'hints' ? 'Có nhận xét' : labels[status] + (hintFor(item) ? ' · Có nhận xét' : '');
    button.textContent = `${item.session_id} · ${position} · ${title} · ${progress}`;
    button.setAttribute('aria-current', String(item.id === state.item?.id));
    button.onclick = () => act(() => select(item));
    return button;
  }));
  const handled = rows => rows.filter(item => (state.records.get(item.id)?.status || 'pending') !== 'pending').length;
  const reviewed = state.data.regions.filter(r => ['reviewed', 'limited'].includes(state.records.get(r.id)?.status));
  const reviewedMinutes = reviewed.reduce((total, r) => total + r.end - r.start, 0) / 60;
  const confirmed = [...state.records.values()].filter(r => r.status === 'confirmed').length;
  $('progress').textContent = `Phạm vi có quyết định ${handled(state.data.regions)}/${state.data.regions.length} · `
    + `${reviewedMinutes.toFixed(1)} phút đã xem · Gợi ý đã xử lý ${handled(state.data.candidates)}/${state.data.candidates.length} · ${confirmed} biểu hiện đã xác nhận`;
}

function frameIndex(value, field) {
  let low = 0, high = state.map.frames.length - 1;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (state.map.frames[middle][field] <= value + 0.000001) low = middle;
    else high = middle - 1;
  }
  return low;
}

function updateClock() {
  if (state.map) $('clock').textContent = `Đang ở ${seconds(video.currentTime + state.map.frames[0].source_seconds)} giây nguồn`;
}

function resetFrame() {
  state.generation++;
  state.frame = null;
  $('frameImage').hidden = true;
  $('framePlaceholder').hidden = false;
  $('frameInfo').textContent = '';
  $('setStart').disabled = $('setEnd').disabled = true;
  if (state.frameUrl) URL.revokeObjectURL(state.frameUrl);
  state.frameUrl = null;
}

async function loadFrame(index) {
  video.pause();
  state.stopAt = null;
  resetFrame();
  const generation = state.generation;
  const f = state.map.frames[Math.max(0, Math.min(index, state.map.frames.length - 1))];
  const response = await fetch(`/api/frame?session=${state.item.session_id}&index=${f.decoded_id}`);
  if (!response.ok) throw new Error('Không đọc được ảnh nguồn ở mốc này.');
  const url = URL.createObjectURL(await response.blob());
  const image = new Image();
  image.src = url;
  try { await image.decode(); } catch (error) { URL.revokeObjectURL(url); throw error; }
  if (generation !== state.generation) { URL.revokeObjectURL(url); return; }
  state.frameUrl = url;
  state.frame = f;
  $('frameImage').src = url;
  $('frameImage').hidden = false;
  $('framePlaceholder').hidden = true;
  $('setStart').disabled = $('setEnd').disabled = false;
  $('seek').value = seconds(f.source_seconds);
  $('frameInfo').textContent = `Ảnh nguồn #${f.decoded_id} · ${seconds(f.source_seconds)} giây`;
  video.currentTime = f.player_pts;
}

function renderBounds() {
  const mark = index => index == null ? 'chưa đặt' : `${seconds(state.map.frames[index].source_seconds)} giây (#${index})`;
  $('bounds').textContent = `Bắt đầu ${mark(state.onset)} · Kết thúc ${mark(state.offset)}`;
  $('goStart').disabled = state.onset == null;
  $('goEnd').disabled = state.offset == null;
}

function renderHistory() {
  const rows = state.history.filter(r => r.id === state.item.id || r.id === `hint:${state.hintScope}`).reverse();
  $('historyTitle').textContent = `Lịch sử mục này (${rows.length} lần lưu)`;
  $('history').replaceChildren(...rows.map(r => {
    const li = document.createElement('li');
    li.textContent = `Lần ${r.revision} · ${localTime(r.updated_at)} · ${labels[r.status]}`
      + (r.type ? ` · ${kinds[r.type]}` : '') + (r.start == null ? '' : ` · ${range(r)}`)
      + (r.note ? ` · ${r.note}` : '');
    return li;
  }));
}

function loadDecision(record) {
  const event = state.manual || Boolean(state.item.type);
  $('note').value = record?.note || '';
  $('coverageStatus').value = !event && record ? record.status : 'pending';
  $('eventStatus').value = event && record ? record.status : 'pending';
  $('type').value = record?.type || state.item.type || 'eye_closed';
  $('sideLabel').hidden = $('type').value !== 'eye_closed';
  $('side').value = record?.side && record.side !== 'not_applicable' ? record.side : 'unknown';
  state.onset = record?.onset_frame;
  state.offset = record?.offset_frame;
  state.savedForm = formSignature();
  renderBounds();
}

function cueSpan() {
  video.pause();
  state.stopAt = null;
  resetFrame();
  video.currentTime = Math.max(0, state.span.start - state.map.frames[0].source_seconds);
  $('seek').value = seconds(state.span.start);
  updateClock();
}

function renderHint(hint) {
  $('hintResults').hidden = !hint;
  if (!hint) return;
  const decisionFor = match => [...state.records.values()].find(record => record.kind === 'event'
    && record.session_id === match.session_id && record.type === match.type
    && (record.proposed_start ?? record.start) === match.start && (record.proposed_end ?? record.end) === match.end);
  const matches = hint.machine_proposals.filter(match => decisionFor(match)?.status !== 'rejected');
  const rejected = hint.machine_proposals.length - matches.length;
  const count = matches.length;
  $('hintSummary').textContent = count ? `${count} mốc máy gợi ý · Bấm vào mốc nếu muốn xem lại.`
    : (rejected ? 'Các gợi ý tại đây đã được loại theo quyết định đã lưu.'
      : 'Máy chưa tìm thấy mốc phù hợp trong khoảng này. Nhận xét đã được lưu.');
  if (rejected && count) $('hintSummary').textContent += ` Có ${rejected} gợi ý đã loại.`;
  $('hintMatches').replaceChildren(...matches.map(match => {
    const li = document.createElement('li');
    const button = document.createElement('button');
    button.textContent = `${kinds[match.type]} · ${range(match)}`
      + (decisionFor(match)?.status === 'confirmed' ? ' · Đã duyệt' : '');
    button.title = match.evidence;
    button.onclick = () => act(() => play(.6, match));
    li.append(button);
    return li;
  }));
}

function hintMessage(value, error = false) {
  $('hintMessage').textContent = value;
  $('hintMessage').classList.toggle('error', error);
}

function loadHint(item) {
  state.hintScope = item.hint_scope_id || (state.scopeItems.has(item.id) ? item.id : null);
  $('hintPanel').hidden = !state.hintScope;
  const hint = state.records.get(`hint:${state.hintScope}`);
  $('hintNote').value = hint?.note || '';
  hintMessage('');
  renderHint(hint);
}

function hasUnsavedChanges() {
  return state.savedForm !== formSignature() || (state.hintScope &&
    $('hintNote').value.trim() !== (state.records.get(`hint:${state.hintScope}`)?.note || ''));
}

async function select(item, manual = false) {
  if (state.saving) return;
  if (item.id && state.item?.id === item.id) {
    cueSpan();
    return;
  }
  if (state.item && hasUnsavedChanges() && !window.confirm('Mục này có thay đổi chưa lưu. Chuyển mục và bỏ thay đổi?')) return;
  const sequence = ++state.selection;
  video.pause();
  resetFrame();
  state.stopAt = null;
  message('');
  $('workspace').hidden = true;
  if (!state.maps.has(item.session_id)) state.maps.set(item.session_id, await request(`/api/map?session=${item.session_id}`));
  if (sequence !== state.selection) return;
  state.map = state.maps.get(item.session_id);
  state.item = item;
  state.manual = manual;
  const record = state.records.get(item.id);
  const event = manual || Boolean(item.type);
  const sid = item.session_id;
  const span = Number.isFinite(item.start) ? item : {...item, start: 0, end: Math.min(5, state.map.duration)};
  state.span = span;
  $('title').textContent = `${sid} · ${range(span)}`;
  $('reason').textContent = manual ? 'Biểu hiện thêm tay' : item.evidence || (event ? kinds[item.type] : 'Khoảng cần xem');
  const ratings = state.data.ratings.filter(r => overlaps(span, {session_id: r.session_id, start: r.target_start, end: r.target_end}));
  const counts = ['O0', 'O1', 'O2', 'unknown'].map(level => [level, ratings.filter(r => r.status === 'completed' && r.value === level).length]);
  $('ratings').textContent = 'Nhãn 5 giây trong bản chụp · ' + (counts.filter(([, n]) => n).map(([level, n]) => `${level === 'unknown' ? 'Không xác định' : level} ${n}`).join(' · ') || 'Chưa có mức hoàn thành')
    + (item.missing_tasks?.length ? ` · ${item.missing_tasks.length} đoạn trống` : '');
  const gaps = state.map.missing_ranges.filter(g => g.start < span.end && g.end > span.start);
  $('gap').hidden = !gaps.length;
  $('gap').textContent = gaps.length ? `Thiếu ảnh ở ${gaps.length} vị trí trong khoảng này. Khoảng cách lớn nhất ${seconds(Math.max(...gaps.map(g => g.duration)))} giây.` : '';
  const assistantNote = state.notes[item.id];
  $('assistantNote').hidden = !assistantNote;
  if (assistantNote) {
    $('assistantText').textContent = `Codex xem mẫu ảnh · ${assistantNote.note}`;
    $('assistantImage').href = `/api/evidence?id=${encodeURIComponent(item.id)}`;
  }
  const session = state.data.sessions.find(s => s.id === sid);
  if (video.dataset.session !== sid) {
    video.src = '/' + session.player_file;
    video.dataset.session = sid;
  }
  cueSpan();
  $('seek').max = state.map.duration;
  $('regionTools').hidden = event;
  $('eventTools').hidden = !event;
  $('eventStatus').querySelector('[value="rejected"]').disabled = manual || item.id.startsWith('manual:');
  $('inspectStart').hidden = $('inspectEnd').hidden = !Number.isInteger(item.onset_frame) || manual;
  $('inspectStart').textContent = item.origin === 'human_assisted_review' ? 'Xem ảnh bắt đầu đã lưu' : 'Xem ảnh đầu gợi ý';
  $('inspectEnd').textContent = item.origin === 'human_assisted_review' ? 'Xem ảnh kết thúc đã lưu' : 'Xem ảnh cuối gợi ý';
  loadDecision(record);
  loadHint(item);
  $('technicalTools').open = manual || item.id.startsWith('manual:');
  renderHistory();
  $('workspace').hidden = false;
  $('historyPanel').hidden = false;
  renderList();
}

async function play(pad, span = state.span) {
  resetFrame();
  const origin = state.map.frames[0].source_seconds;
  video.currentTime = Math.max(0, span.start - pad - origin);
  state.stopAt = Math.min(state.map.duration, span.end + pad) - origin;
  video.playbackRate = Number($('speed').value);
  await video.play();
}

async function saveHint() {
  if (state.saving || !state.hintScope) return;
  if (!state.noteHints) {
    hintMessage('Hãy sao chép nhận xét, rồi mở lại MO_RA_BIEU_HIEN.cmd để dùng nút lưu mới.', true);
    return;
  }
  const note = $('hintNote').value.trim();
  if (!note) {
    hintMessage('Viết nhận xét trước khi lưu.', true);
    return;
  }
  const scope = state.hintScope;
  const previous = state.records.get(`hint:${scope}`);
  state.saving = true;
  $('hintNote').readOnly = true;
  $('saveHint').disabled = true;
  hintMessage('Đang lưu nhận xét…');
  try {
    const saved = await request('/api/hint', {scope_id: scope, note, revision: previous?.revision || 0});
    state.records.set(saved.id, saved);
    state.history.push(saved);
    $('hintNote').value = saved.note;
    hintMessage(`Đã lưu nhận xét · Lần ${saved.revision}.`);
    renderHint(saved);
    renderList();
    renderHistory();
  } catch (error) {
    hintMessage(`Chưa lưu được. ${error.message}`, true);
  } finally {
    state.saving = false;
    $('hintNote').readOnly = false;
    $('saveHint').disabled = false;
  }
}

async function save(kind) {
  if (state.saving) return;
  const item = state.item;
  const record = state.records.get(item.id);
  const body = {id: state.manual ? null : item.id, revision: record?.revision || 0, kind,
    session_id: item.session_id, note: $('note').value};
  if (kind === 'event') Object.assign(body, {status: $('eventStatus').value, type: $('type').value,
    side: $('side').value, onset_frame: state.onset, offset_frame: state.offset});
  else body.status = $('coverageStatus').value;
  if (kind === 'event' && body.status === 'pending' && (!record || record.status === 'pending')) {
    throw new Error(state.manual ? 'Chưa lưu. Chọn “Xác nhận” hoặc “Chưa chắc”.'
      : 'Chưa lưu. Chọn “Xác nhận”, “Chưa chắc” hoặc “Bỏ gợi ý” trước.');
  }
  state.saving = true;
  $('workspace').inert = true;
  message('Đang lưu…');
  $('saveEvent').disabled = $('saveCoverage').disabled = true;
  try {
    let saved;
    try {
      saved = await request('/api/save', body);
    } catch (error) {
      throw new Error(`Chưa lưu được. ${error.message}`);
    }
    state.records.set(saved.id, saved);
    state.history.push(saved);
    loadDecision(saved);
    state.saving = false;
    if (state.manual) {
      $('mode').value = 'manual';
      state.scope = null;
      await select(saved);
    }
    renderList();
    renderHistory();
    message(`Đã lưu lần ${saved.revision} · ${labels[saved.status]}.`);
  } finally {
    state.saving = false;
    $('workspace').inert = false;
    $('saveEvent').disabled = $('saveCoverage').disabled = false;
  }
}

function formSignature() {
  const note = $('note').value;
  if (!(state.manual || state.item?.type)) return JSON.stringify([note, $('coverageStatus').value]);
  const type = $('type').value;
  return JSON.stringify([note, type, type === 'eye_closed' ? $('side').value : null,
    $('eventStatus').value, state.onset, state.offset]);
}

async function act(fn) {
  try { await fn(); } catch (error) { message(error.message, true); }
}

function on(id, fn) { $(id).onclick = () => act(fn); }
for (const id of ['mode', 'sessionFilter', 'priorityFilter', 'statusFilter']) $(id).onchange = () => {
  if (id === 'mode') state.scope = null;
  renderList();
};
on('clearScope', () => { state.scope = null; renderList(); });
on('next', () => {
  const list = items();
  const next = list[(list.findIndex(i => i.id === state.item?.id) + 1) % list.length];
  if (next) return select(next);
});
on('play', () => play(0));
on('around', () => play(3));
on('exact', () => loadFrame(frameIndex(video.currentTime, 'player_pts')));
on('zoom', () => {
  const zoom = $('frameImage').classList.toggle('zoom');
  $('zoom').setAttribute('aria-pressed', String(zoom));
  $('zoom').textContent = zoom ? 'Về kích thước thường' : 'Phóng ảnh nguồn 2×';
});
on('prevFrame', () => loadFrame((state.frame?.decoded_id ?? frameIndex(video.currentTime, 'player_pts')) - 1));
on('nextFrame', () => loadFrame((state.frame?.decoded_id ?? frameIndex(video.currentTime, 'player_pts')) + 1));
on('jump', () => loadFrame(frameIndex(Number($('seek').value), 'source_seconds')));
on('inspectStart', () => loadFrame(state.item.onset_frame));
on('inspectEnd', () => loadFrame(state.item.offset_frame));
on('goStart', () => loadFrame(state.onset));
on('goEnd', () => loadFrame(state.offset));
on('setStart', () => { state.onset = state.frame.decoded_id; renderBounds(); });
on('setEnd', () => { state.offset = state.frame.decoded_id; renderBounds(); });
on('saveEvent', () => save('event'));
on('saveCoverage', () => save('coverage'));
on('saveHint', saveHint);
on('manual', () => select({...state.span, id: '', type: 'eye_closed', evidence: '', hint_scope_id: state.hintScope}, true));
on('nearby', () => {
  state.scope = state.item;
  $('mode').value = 'candidates';
  for (const id of ['sessionFilter', 'priorityFilter', 'statusFilter']) $(id).value = '';
  renderList();
});
$('type').onchange = () => { $('sideLabel').hidden = $('type').value !== 'eye_closed'; };
$('speed').onchange = () => { video.playbackRate = Number($('speed').value); };
window.addEventListener('beforeunload', event => {
  if (state.item && hasUnsavedChanges()) {
    event.preventDefault();
    event.returnValue = true;
  }
});
video.addEventListener('play', resetFrame);
video.addEventListener('timeupdate', () => {
  if (state.stopAt != null && video.currentTime >= state.stopAt) {
    video.pause();
    state.stopAt = null;
  }
  updateClock();
});

async function start() {
  if (location.protocol === 'file:') {
    $('snapshot').textContent = 'Đây là tệp giao diện. Mở tệp khởi động để tải danh sách và video.';
    return;
  }
  $('snapshot').textContent = 'Đang kết nối và đọc danh sách…';
  try {
    const boot = await request('/api/data');
    state.data = boot.data;
    state.token = boot.token;
    state.noteHints = boot.note_hints === true;
    state.scopeItems = new Set([...state.data.regions, ...state.data.candidates].map(item => item.id));
    state.notes = state.data.assistant_notes || {};
    const latest = await request('/api/decisions');
    state.records = new Map(latest.records.map(r => [r.id, r]));
    state.history = latest.history;
    for (const session of state.data.sessions) $('sessionFilter').add(new Option(session.id, session.id));
    await select(state.data.regions[0]);
    $('snapshot').textContent = `Bản nhãn mức chụp lúc ${localTime(state.data.snapshot_time)} · Lượt rà chọn lọc`;
    $('startupHelp').hidden = true;
    for (const id of ['review', 'progress', 'export']) $(id).hidden = false;
  } catch (error) {
    $('snapshot').textContent = 'Không tải được danh sách rà. Mở lại công cụ từ tệp khởi động.';
    console.error(error);
  }
}

start();
