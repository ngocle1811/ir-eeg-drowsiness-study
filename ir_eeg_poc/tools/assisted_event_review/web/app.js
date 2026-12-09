'use strict';

const $ = id => document.getElementById(id);
const video = $('video');
const buttons = [...document.querySelectorAll('[data-choice]')];
const choices = {yes: 'Đúng', no: 'Sai', uncertain: 'Không rõ'};
const coverageNames = {pending: 'Chưa rà xong', full: 'Đã rà toàn đoạn', unclear: 'Có phần không rõ'};
const seconds = value => Number(value).toLocaleString('vi-VN', {maximumFractionDigits: 3}) + ' s';
const span = (start, end) => seconds(start) + ' – ' + seconds(end);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

let state, clip, saved, revision, pending, conflict, recoveryLoaded;
let index = 0;
let busy = false;
let edits = {};
let viewed = new Set();
let mode = 'context';
let frames = [];
let backupFailed = false;
let videoEnd = null;
let playAttempt = 0;
let requestedTime = null;
let undoDelete = null;

const proposal = () => clip?.proposals[index];
const reviewer = () => $('reviewer').value.trim();
const validReviewer = value => /^[A-Za-z0-9_-]{2,40}$/.test(value);
const hasEdits = () => Boolean(pending || conflict || Object.keys(edits).length);
const dirty = () => hasEdits() || [...viewed].some(id => !saved?.viewed_proposals.includes(id));
const currentItem = () => recoveryLoaded ? saved : pending?.item ?? saved;
const playable = () => clip && videoEnd !== null && videoEnd > clip.start_s && !video.error;
const key = (id = clip?.id, name = reviewer()) =>
  'assisted-review:draft:' + JSON.stringify([state.round, state.proposal_version, name, id]);
const reviewerKey = () => 'assisted-review:reviewer:' + JSON.stringify([state.round, state.proposal_version]);
const lastClipKey = () => 'assisted-review:clip:' + JSON.stringify([state.round, state.proposal_version, reviewer()]);
const storageGet = key => { try { return localStorage.getItem(key); } catch { return null; } };
function storageWrite(key, value) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}
function notify(message, error = false) {
  $('status').textContent = message;
  $('status').dataset.error = String(error);
}
function backup() {
  if (!clip) return;
  const value = dirty() ? JSON.stringify({revision, index, edits, pending, viewed: [...viewed], conflict}) : null;
  backupFailed = !storageWrite(key(), value);
}
function draftStatus() {
  if (conflict || pending || busy) return;
  if (hasEdits()) notify(backupFailed ? 'Có thay đổi chưa lưu. Trình duyệt không lưu được bản nháp.' : 'Có thay đổi chưa gửi. Đã giữ bản nháp trên trình duyệt.', backupFailed);
  else notify(revision ? 'Kết quả đã lưu · Bản ' + revision : 'Sẵn sàng duyệt video.');
}
function emptyItem(id) {
  return {clip_id: id, decisions: {}, added_events: [], coverage: 'pending', coverage_note: '', viewed_proposals: []};
}
function nextUndecided(start = 0) {
  const proposals = clip.proposals;
  for (let offset = 0; offset < proposals.length; offset++) {
    const candidate = (start + offset) % proposals.length;
    if (!Object.hasOwn(saved.decisions, proposals[candidate].id)) return candidate;
  }
  return -1;
}

function makeEditor(container, prefix) {
  container.append($('boundaryTemplate').content.cloneNode(true));
  const fields = Object.fromEntries([...container.querySelectorAll('[data-field]')].map(node => {
    const name = node.dataset.field;
    node.id = prefix + name[0].toUpperCase() + name.slice(1);
    return [name, node];
  }));
  fields.prevFrame.onclick = () => stepFrame(-1);
  fields.nextFrame.onclick = () => stepFrame(1);
  fields.takeStart.onclick = event => { event.preventDefault(); takeTime(fields.start); };
  fields.takeEnd.onclick = event => { event.preventDefault(); takeTime(fields.end); };
  return fields;
}
const proposalFields = makeEditor($('proposalEditor'), 'proposal');
const manualFields = makeEditor($('manualEditor'), 'manual');
function readEditor(fields) {
  return {start: fields.start.value, end: fields.end.value, note: fields.note.value, confirmed: fields.confirmed.checked};
}
function writeEditor(fields, values) {
  fields.start.min = fields.end.min = clip.start_s;
  fields.start.max = fields.end.max = clip.end_s;
  fields.start.value = values?.start ?? values?.start_s ?? '';
  fields.end.value = values?.end ?? values?.end_s ?? '';
  fields.note.value = values?.note ?? '';
  fields.confirmed.checked = values?.confirmed ?? values?.boundary === 'confirmed';
  fields.frameInfo.textContent = frames.length
    ? 'Bước theo danh sách mốc hình có sẵn. Kiểm tra hình hiển thị trước khi xác nhận.'
    : 'Không có danh sách mốc hình. Mỗi bước dịch 0,1 giây.';
}
function canConfirmProposal() {
  const start = proposalFields.start.valueAsNumber;
  const end = proposalFields.end.valueAsNumber;
  return Boolean(proposal()) && Number.isFinite(start) && Number.isFinite(end) &&
    start >= clip.start_s && end <= clip.end_s && start < end;
}
function syncControls() {
  const blocked = busy || Boolean(pending) || Boolean(conflict);
  const mediaReady = Boolean(playable());
  const p = proposal();
  $('reviewer').disabled = !state || Boolean(state.reviewer) || blocked;
  $('clipSelect').disabled = !state || !clip || busy || hasEdits();
  $('export').disabled = !state || blocked || hasEdits();
  $('retrySave').hidden = !pending || busy || Boolean(conflict);
  $('undoDelete').hidden = !undoDelete;
  $('undoDelete').disabled = blocked;
  $('reloadState').hidden = !conflict || recoveryLoaded || busy;
  $('downloadDraft').hidden = !conflict && !pending && !backupFailed;
  $('discardDraft').hidden = busy || (conflict ? !recoveryLoaded : !hasEdits());
  $('discardDraft').textContent = recoveryLoaded ? 'Dùng bản đã lưu' : 'Bỏ thay đổi chưa lưu';
  if (!clip) return;
  const known = p && viewed.has(p.id);
  for (const button of buttons) button.disabled = blocked || !known;
  $('prevProposal').disabled = blocked || Boolean(edits.proposal) || index <= 0;
  $('nextProposal').disabled = blocked || Boolean(edits.proposal) || index >= clip.proposals.length - 1;
  $('playContext').disabled = !mediaReady || !p || busy;
  $('playFull').disabled = $('togglePlayback').disabled = $('seek').disabled = !mediaReady || busy;
  for (const fields of [proposalFields, manualFields]) {
    for (const name of ['prevFrame', 'nextFrame', 'takeStart', 'takeEnd']) {
      fields[name].disabled = blocked || !mediaReady;
    }
    for (const name of ['start', 'end', 'note', 'confirmed']) fields[name].disabled = blocked;
  }
  proposalFields.confirmed.disabled ||= !canConfirmProposal();
  for (const id of ['addedChoice', 'addEvent', 'coverage', 'coverageNote', 'saveCoverage', 'watchedFull']) $(id).disabled = blocked;
  for (const button of $('addedEvents').querySelectorAll('button')) button.disabled = blocked;
  const left = clip.proposals.filter(p => !Object.hasOwn(currentItem().decisions, p.id)).length;
  const canFinish = !left && $('watchedFull').checked;
  $('coverage').querySelector('[value="full"]').disabled = !canFinish;
  $('coverageHint').textContent = left ? 'Còn ' + left + ' gợi ý cần quyết định.' :
    !canFinish ? 'Tích xác nhận đã xem toàn đoạn để chọn Đã rà toàn đoạn.' : 'Có thể chọn Đã rà toàn đoạn rồi bấm lưu.';
}

function refreshProgress() {
  let decided = 0, total = 0, covered = 0, unclear = 0;
  for (const row of state.clips) {
    const item = state.records[row.id];
    total += row.proposals.length;
    decided += row.proposals.filter(p => item && Object.hasOwn(item.decisions, p.id)).length;
    if (item?.coverage === 'full') covered++;
    if (item?.coverage === 'unclear') unclear++;
    const option = [...$('clipSelect').options].find(option => option.value === row.id);
    option.textContent = row.id + ' · ' + coverageNames[item?.coverage ?? 'pending'];
  }
  $('progress').textContent = decided + '/' + total + ' gợi ý đã lưu · ' + covered + '/' + state.clips.length +
    ' video đã rà toàn đoạn' + (unclear ? ' · ' + unclear + ' video có phần không rõ' : '');
}
function renderProposal() {
  const p = proposal();
  const decision = p && Object.hasOwn(currentItem().decisions, p.id) ? currentItem().decisions[p.id] : null;
  $('proposalPanel').hidden = !p;
  $('noProposals').hidden = Boolean(p);
  $('proposalCount').textContent = p ? (index + 1) + ' / ' + clip.proposals.length : '0 gợi ý';
  $('proposalReason').textContent = p?.reason || 'Khoảng máy đánh dấu để bạn xem lại.';
  $('proposalWarning').hidden = !p?.boundary_uncertain;
  $('proposalWarning').textContent = 'Máy chưa chắc về hai mốc. Bạn có thể giữ hoặc chỉnh mốc sau khi xem.';
  $('savedDecision').textContent = decision ? (!recoveryLoaded && pending?.kind === 'proposal' ? 'Chờ lưu · ' : 'Đã lưu · ') +
    choices[decision.choice] + (decision.boundary === 'confirmed' ? ' · Đã xác nhận mốc' : '') :
    'Chưa quyết định. Mở video ở vùng gợi ý để chọn.';
  for (const button of buttons) button.setAttribute('aria-pressed', String(decision?.choice === button.dataset.choice));
  writeEditor(proposalFields, (!recoveryLoaded && edits.proposal) || decision || p);
  $('adjustBoundary').open = !recoveryLoaded && Boolean(edits.proposal);
  $('candidateBand').hidden = $('candidateTimes').hidden = !p;
  if (p) {
    const length = clip.end_s - clip.start_s;
    $('candidateBand').style.left = 100 * clamp((p.start_s - clip.start_s) / length, 0, 1) + '%';
    $('candidateBand').style.width = 100 * clamp((p.end_s - p.start_s) / length, 0, 1) + '%';
    $('candidateTimes').textContent = 'Vùng gợi ý · ' + span(p.start_s, p.end_s);
  }
  syncControls();
}
function renderCoverage() {
  const item = currentItem();
  const form = recoveryLoaded ? {} : edits;
  $('savedCoverage').textContent = coverageNames[saved.coverage];
  $('coverage').value = form.coverage?.coverage ?? item.coverage;
  $('coverageNote').value = form.coverage?.note ?? item.coverage_note;
  $('watchedFull').checked = form.coverage?.watched ?? (recoveryLoaded ? undefined : pending?.watched) ?? saved.coverage === 'full';
  writeEditor(manualFields, form.manual);
  $('addedChoice').value = form.manual?.choice ?? '';
  $('manualEvent').open = Boolean(form.manual);
  $('addedEvents').replaceChildren(...item.added_events.map(event => {
    const li = document.createElement('li');
    const row = document.createElement('div');
    row.className = 'event-row';
    const label = document.createElement('span');
    label.textContent = (event.choice === 'yes' ? 'Hai mắt khép' : 'Không rõ') + ' · ' +
      span(event.start_s, event.end_s) + (event.note ? ' · ' + event.note : '');
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.dataset.eventId = event.id;
    remove.textContent = 'Xóa';
    remove.setAttribute('aria-label', 'Xóa khoảng ' + span(event.start_s, event.end_s));
    remove.onclick = () => prepareSave('remove', item => {
      item.added_events = item.added_events.filter(added => added.id !== event.id);
      return item.coverage === 'full';
    });
    row.append(label, remove);
    li.append(row);
    return li;
  }));
  $('addedEvents').hidden = !item.added_events.length;
  syncControls();
}
function loadClip(id) {
  const row = state.clips.find(row => row.id === id);
  if (!row) return;
  stopPlayback();
  videoEnd = null;
  requestedTime = null;
  clip = row;
  saved = state.records[id] ?? emptyItem(id);
  revision = state.revisions[id] ?? 0;
  pending = null;
  undoDelete = null;
  conflict = null;
  recoveryLoaded = false;
  edits = {};
  viewed = new Set(saved.viewed_proposals);
  index = Math.max(0, nextUndecided());
  try {
    const local = JSON.parse(storageGet(key()));
    if (local) {
      edits = local.edits ?? {};
      pending = local.pending;
      if (hasEdits() || local.conflict) index = clamp(local.index ?? index, 0, Math.max(0, clip.proposals.length - 1));
      for (const id of local.viewed ?? []) if (clip.proposals.some(p => p.id === id)) viewed.add(id);
      if (local.conflict || (local.revision !== revision && hasEdits())) {
        conflict = local.conflict ?? {revision: local.revision};
      }
    }
  } catch {
    notify('Không đọc được bản nháp trong trình duyệt.', true);
  }
  frames = [...new Set(row.frame_times_s.filter(t => Number.isFinite(t) && t >= row.start_s && t <= row.end_s))].sort((a, b) => a - b);
  $('clipSelect').value = id;
  storageWrite(lastClipKey(), id);
  $('clipTitle').textContent = 'Video ' + id;
  $('clipStart').textContent = seconds(row.start_s);
  $('clipEnd').textContent = seconds(row.end_s);
  $('clock').textContent = '—';
  $('seek').min = row.start_s;
  $('seek').max = row.end_s;
  $('seek').value = row.start_s;
  const gaps = row.source_gap_intervals_s ?? [];
  $('sourceGaps').textContent = gaps.length ? 'Có ' + gaps.length + ' khoảng thiếu hình gốc.' : '';
  $('sourceGaps').hidden = !gaps.length;
  const alerts = (row.warnings ?? []).map(w => typeof w === 'string' ? w : JSON.stringify(w));
  if (gaps.length) alerts.unshift('Thiếu hình gốc tại ' + gaps.map(([a, b]) => span(a, b)).join(', ') + '.');
  $('warnings').replaceChildren(...alerts.map(message => {
    const li = document.createElement('li');
    li.textContent = message;
    return li;
  }));
  $('warningDetails').hidden = !alerts.length;
  $('warningDetails').open = false;
  $('workspace').hidden = false;
  setMode(proposal() ? 'context' : 'full');
  $('mediaStatus').textContent = 'Đang tải video…';
  video.src = row.video;
  renderProposal();
  renderCoverage();
  if (conflict) notify('Có bản mới trên máy này. Hãy tải lại để xem kết quả đã lưu và giữ riêng bản nháp.', true);
  else if (pending) notify('Đã khôi phục quyết định chưa gửi. Bấm Thử lưu lại.', true);
  else draftStatus();
}


function setMode(value) {
  mode = value;
  $('playMode').textContent = value === 'context' ? 'Quanh gợi ý' : 'Toàn đoạn';
}
function boundsForMode() {
  const p = mode === 'context' && proposal();
  return p ? [clamp(p.context_start_s ?? p.start_s, clip.start_s, videoEnd),
    clamp(p.context_end_s ?? p.end_s, clip.start_s, videoEnd)] : [clip.start_s, videoEnd];
}
function stopPlayback() {
  playAttempt++;
  video.pause();
}
function seekTo(time) {
  if (!playable() || !Number.isFinite(time)) return;
  const target = clamp(time, clip.start_s, videoEnd);
  try {
    if (Math.abs(video.currentTime - target) > 1e-6) {
      requestedTime = target;
      video.currentTime = target;
    }
    updateClock();
  } catch {
    requestedTime = null;
    $('mediaStatus').textContent = 'Không chuyển được tới mốc này.';
  }
}
function showProposal(start, focus = false) {
  stopPlayback();
  index = start;
  setMode('context');
  renderProposal();
  if (playable()) seekTo(boundsForMode()[0]);
  if (focus && !$('playContext').disabled) $('playContext').focus({preventScroll: true});
}
function updateClock() {
  if (!playable()) return;
  const time = video.currentTime;
  if (document.activeElement !== $('seek') || !video.seeking) $('seek').value = time;
  $('clock').textContent = seconds(time);
  const p = proposal();
  $('candidateTimes').classList.toggle('active', Boolean(p && time >= p.start_s && time <= p.end_s));
  if (!p || busy || conflict || video.seeking || video.readyState < 2 ||
      document.hidden || viewed.has(p.id)) return;
  const start = p.context_start_s ?? p.start_s;
  const end = p.context_end_s ?? p.end_s;
  if (time >= start - 1e-6 && time < end) {
    viewed.add(p.id);
    backup();
    syncControls();
    if (backupFailed && !hasEdits()) notify('Đã mở gợi ý. Trình duyệt không giữ được bản nháp.', true);
  }
}
function limitPlayback() {
  if (video.paused || !playable()) return false;
  const [start, end] = boundsForMode();
  if (!video.seeking && (video.currentTime >= end || video.currentTime < start - .025)) {
    stopPlayback();
    seekTo(video.currentTime >= end ? end : start);
    return false;
  }
  return true;
}
function monitorPlayback(attempt) {
  if (attempt !== playAttempt || !limitPlayback()) return;
  updateClock();
  requestAnimationFrame(() => monitorPlayback(attempt));
}
async function play(value, restart) {
  if (!playable() || busy) return;
  stopPlayback();
  setMode(value);
  const [start, end] = boundsForMode();
  if (end <= start) return notify('Video không có hình trong khoảng cần phát.', true);
  if (restart || video.currentTime < start || video.currentTime >= end - .001) seekTo(start);
  const attempt = playAttempt;
  try {
    await video.play();
    if (attempt === playAttempt) $('mediaStatus').textContent = '';
  } catch {
    if (attempt === playAttempt) $('mediaStatus').textContent = 'Không phát được video. Hãy thử bấm Phát lại.';
  }
}
function togglePlayback() {
  if (video.paused) void play(mode, false);
  else stopPlayback();
}
function takeTime(field) {
  if (!playable() || video.seeking || video.readyState < 2) return notify('Chờ tới khi video hiện hình rồi lấy mốc.', true);
  field.value = clamp(video.currentTime, clip.start_s, videoEnd);
  field.dispatchEvent(new Event('input', {bubbles: true}));
}
function stepFrame(direction) {
  if (!playable()) return;
  stopPlayback();
  const current = requestedTime ?? video.currentTime;
  const frame = direction > 0 ? frames.find(time => time > current + 1e-6) :
    frames.findLast(time => time < current - 1e-6);
  if (frame !== undefined || frames.length === 0) seekTo(frame ?? current + direction * .1);
}
video.addEventListener('loadedmetadata', () => {
  if (!clip) return;
  videoEnd = Number.isFinite(video.duration) ? Math.min(video.duration, clip.end_s) : null;
  video.playbackRate = Number($('speed').value);
  $('mediaStatus').textContent = !playable() ? 'Thời lượng video không khớp với mốc cần duyệt.' :
    videoEnd < clip.end_s - .05 ? 'Video kết thúc trước mốc cuối của đoạn cần rà.' : '';
  if (playable()) seekTo(boundsForMode()[0]);
  syncControls();
});
video.addEventListener('error', () => {
  if (!clip) return;
  videoEnd = null;
  $('mediaStatus').textContent = 'Không tải được video. Bạn có thể chuyển đoạn nếu đã lưu các thay đổi.';
  syncControls();
});
video.addEventListener('loadeddata', updateClock);
video.addEventListener('seeked', () => { requestedTime = null; updateClock(); });
video.addEventListener('timeupdate', () => { limitPlayback(); updateClock(); });
video.addEventListener('play', () => {
  if (video.paused) return;
  $('togglePlayback').textContent = 'Tạm dừng';
  const attempt = playAttempt;
  requestAnimationFrame(() => monitorPlayback(attempt));
});
video.addEventListener('pause', () => { $('togglePlayback').textContent = 'Phát'; });
document.addEventListener('visibilitychange', updateClock);
$('speed').onchange = () => { if (playable()) video.playbackRate = Number($('speed').value); };
$('playContext').onclick = () => play('context', true);
$('playFull').onclick = () => play('full', true);
$('togglePlayback').onclick = togglePlayback;
$('seek').oninput = event => {
  stopPlayback();
  const time = event.target.valueAsNumber;
  const [start, end] = boundsForMode();
  if (time < start || time >= end) setMode('full');
  seekTo(time);
};

function markEdit(kind, value) {
  edits[kind] = value;
  backup();
  draftStatus();
  syncControls();
}
$('proposalEditor').oninput = event => {
  if ([proposalFields.start, proposalFields.end].includes(event.target)) proposalFields.confirmed.checked = false;
  markEdit('proposal', readEditor(proposalFields));
};
function editManual(event) {
  if ([manualFields.start, manualFields.end].includes(event.target)) manualFields.confirmed.checked = false;
  markEdit('manual', {...readEditor(manualFields), choice: $('addedChoice').value});
}
$('manualEditor').oninput = $('addedChoice').onchange = editManual;
function editCoverage() {
  if (!$('watchedFull').checked && $('coverage').value === 'full') $('coverage').value = 'pending';
  markEdit('coverage', {coverage: $('coverage').value, note: $('coverageNote').value, watched: $('watchedFull').checked});
}
$('coverage').onchange = $('coverageNote').oninput = $('watchedFull').onchange = editCoverage;
$('prevProposal').onclick = () => showProposal(index - 1, true);
$('nextProposal').onclick = () => showProposal(index + 1, true);
$('clipSelect').onchange = event => {
  if (hasEdits() || busy || (dirty() && backupFailed)) {
    event.target.value = clip.id;
    return notify('Hãy lưu hoặc tải bản nháp trước khi đổi video.', true);
  }
  loadClip(event.target.value);
};

function eventFrom(fields, choice) {
  const start_s = fields.start.valueAsNumber;
  const end_s = fields.end.valueAsNumber;
  if (!Number.isFinite(start_s) || !Number.isFinite(end_s) ||
      start_s < clip.start_s || end_s > clip.end_s || start_s >= end_s) {
    throw Error('Nhập hai mốc trong video. Mốc bắt đầu phải nhỏ hơn mốc kết thúc.');
  }
  let boundary = choice === 'yes' ? 'approximate' : 'unknown';
  if (choice === 'yes' && fields.confirmed.checked) {
    if (start_s <= clip.start_s + 1e-6 || end_s >= clip.end_s - 1e-6 ||
        (clip.source_gap_intervals_s ?? []).some(([a, b]) => Math.max(start_s, a) < Math.min(end_s, b) + 1e-6)) {
      throw Error('Mốc chạm mép video hoặc đi qua chỗ thiếu hình. Bỏ tích xác nhận hoặc chỉnh lại mốc.');
    }
    if (!playable() || end_s > videoEnd) throw Error('Cần xem được video ở cả hai mốc trước khi xác nhận.');
    boundary = 'confirmed';
  }
  return {choice, start_s, end_s, boundary, note: fields.note.value.trim()};
}
function snapshotItem() {
  const item = structuredClone(saved);
  item.viewed_proposals = [...viewed];
  return item;
}
function prepareSave(kind, build) {
  if (busy || pending || conflict) return;
  if (!validReviewer(reviewer())) {
    notify('Nhập mã từ 2 đến 40 ký tự, dùng chữ không dấu, số, gạch dưới hoặc gạch ngang.', true);
    $('reviewer').focus();
    return;
  }
  try {
    const item = snapshotItem();
    const watched = build(item);
    pending = {item, kind, watched};
    backup();
    void savePending();
  } catch (error) {
    notify(error.message, true);
  }
}
for (const button of buttons) button.onclick = () => {
  const p = proposal();
  if (!p || !viewed.has(p.id)) return;
  prepareSave('proposal', item => {
    item.decisions[p.id] = {...eventFrom(proposalFields, button.dataset.choice), viewed: true};
    return item.coverage === 'full';
  });
};
$('addEvent').onclick = () => prepareSave('manual', item => {
  const choice = $('addedChoice').value;
  if (!choice) throw Error('Chọn Hai mắt khép hoặc Không rõ cho khoảng bổ sung.');
  const id = 'added_' + Array.from(crypto.getRandomValues(new Uint32Array(4)), number => number.toString(16).padStart(8, '0')).join('');
  item.added_events.push({id, ...eventFrom(manualFields, choice)});
  return item.coverage === 'full';
});
$('undoDelete').onclick = () => {
  if (!undoDelete) return;
  prepareSave('undoRemove', item => {
    item.added_events.splice(undoDelete.position, 0, undoDelete.event);
    return item.coverage === 'full';
  });
};
$('saveCoverage').onclick = () => prepareSave('coverage', item => {
  const coverage = $('coverage').value;
  const note = $('coverageNote').value.trim();
  const watched = $('watchedFull').checked;
  if (coverage === 'full' && (!watched || nextUndecided() !== -1)) {
    throw Error('Hãy xem toàn đoạn, tích xác nhận và quyết định hết các gợi ý.');
  }
  if (coverage === 'unclear' && !note) throw Error('Ghi lý do hoặc mốc của phần video không rõ.');
  item.coverage = coverage;
  item.coverage_note = note;
  return watched;
});

async function request(url, body) {
  const options = {cache: 'no-store', signal: AbortSignal.timeout(20000)};
  if (body !== undefined) {
    options.method = 'POST';
    options.headers = {'Content-Type': 'application/json', 'X-App-Token': state.token};
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  if (!response.ok) {
    const info = await response.json().catch(() => ({}));
    const error = Error(info.error || info.message || 'Công cụ lưu trả lỗi ' + response.status + '.');
    error.status = response.status;
    throw error;
  }
  return response;
}
async function fetchState() {
  const response = await request('/api/state');
  const data = await response.json();
  if (data.app_id !== 'assisted_event_review_v1') throw Error('Địa chỉ này không mở đúng phiếu duyệt.');
  return data;
}
async function savePending() {
  if (!pending || busy || conflict) return;
  const {item, kind, watched} = pending;
  const name = reviewer();
  busy = true;
  stopPlayback();
  syncControls();
  notify('Đang lưu kết quả…');
  let advanced = false;
  try {
    const response = await request('/api/save', {reviewer: name, expected_revision: revision, item, watched_full: watched});
    const {saved: committed, record} = await response.json();
    if (!committed || record?.item?.clip_id !== clip.id || !Number.isInteger(record.revision)) {
      throw Error('Chưa nhận được xác nhận lưu. Hãy thử kiểm tra lại.');
    }
    const oldKey = key();
    if (kind === 'remove') {
      const remainingIds = new Set(record.item.added_events.map(event => event.id));
      const position = saved.added_events.findIndex(event => !remainingIds.has(event.id));
      undoDelete = position < 0 ? null : {event: saved.added_events[position], position};
    }
    if (kind === 'undoRemove') undoDelete = null;
    saved = state.records[clip.id] = record.item;
    revision = state.revisions[clip.id] = record.revision;
    state.reviewer = record.reviewer || name;
    $('reviewer').value = state.reviewer;
    storageWrite(reviewerKey(), state.reviewer);
    storageWrite(lastClipKey(), clip.id);
    storageWrite(oldKey, null);
    pending = null;
    delete edits[kind];
    viewed = new Set([...viewed, ...saved.viewed_proposals]);
    refreshProgress();
    if (kind === 'proposal') {
      const next = nextUndecided((index + 1) % clip.proposals.length);
      if (next !== -1) {
        showProposal(next);
        advanced = true;
      } else renderProposal();
    }
    if (kind !== 'proposal') renderCoverage();
    else $('savedCoverage').textContent = coverageNames[saved.coverage];
    backup();
    const action = kind === 'remove' ? 'Đã xóa khoảng và lưu trên máy này' :
      kind === 'undoRemove' ? 'Đã khôi phục khoảng và lưu trên máy này' : 'Đã lưu trên máy này';
    notify(action + ' · Bản ' + revision + (hasEdits() ? '. Còn thay đổi chưa lưu.' : '.'), backupFailed && dirty());
  } catch (error) {
    if ([401, 403, 409].includes(error.status)) conflict = {revision, status: error.status};
    backup();
    notify((conflict ? 'Cần tải lại dữ liệu đã lưu. ' : 'Chưa xác nhận được kết quả. ') + error.message +
      (backupFailed ? ' Hãy tải bản nháp xuống để giữ lại.' : ' Bản nháp vẫn còn.'), true);
    renderProposal();
    renderCoverage();
  } finally {
    busy = false;
    syncControls();
    if (advanced && !$('playContext').disabled) $('playContext').focus({preventScroll: true});
    if (kind === 'remove' && !pending && undoDelete) $('undoDelete').focus({preventScroll: true});
  }
}
$('retrySave').onclick = savePending;
function download(data, filename) {
  const url = URL.createObjectURL(data);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
$('downloadDraft').onclick = () => {
  if (!clip) return;
  download(new Blob([JSON.stringify({
    clip_id: clip.id, reviewer: reviewer(), round: state.round, proposal_version: state.proposal_version,
    proposal_id: proposal()?.id, expected_revision: conflict?.revision ?? revision, pending, edits, viewed_proposals: [...viewed]
  }, null, 2)], {type: 'application/json'}), 'ban-nhap-' + clip.id + '.json');
};
$('reloadState').onclick = async () => {
  if (!conflict || busy) return;
  busy = true;
  syncControls();
  notify('Đang lấy bản đã lưu…');
  try {
    const latest = await fetchState();
    if (latest.round !== state.round || latest.proposal_version !== state.proposal_version) {
      throw Error('Gói duyệt đã đổi. Hãy tải bản nháp xuống trước khi mở gói mới.');
    }
    if ((latest.revisions[clip.id] ?? 0) === conflict.revision && (!latest.reviewer || latest.reviewer === reviewer())) {
      state = latest;
      conflict = null;
      backup();
      notify(pending ? 'Đã kết nối lại. Bấm Thử lưu lại để gửi bản nháp.' : 'Đã kết nối lại. Bản nháp vẫn còn.');
    } else {
      state = latest;
      saved = state.records[clip.id] ?? emptyItem(clip.id);
      recoveryLoaded = true;
      refreshProgress();
      renderProposal();
      renderCoverage();
      notify('Đã mở kết quả trên máy này (bản ' + (state.revisions[clip.id] ?? 0) +
        '). Tải bản nháp xuống nếu cần giữ thay đổi, rồi chọn Dùng bản đã lưu để tiếp tục.', true);
    }
  } catch (error) {
    notify(error.message, true);
  } finally {
    busy = false;
    syncControls();
  }
};
$('discardDraft').onclick = () => {
  if (busy || (conflict && !recoveryLoaded)) return;
  const id = clip.id;
  storageWrite(key(), null);
  if (state.reviewer) $('reviewer').value = state.reviewer;
  loadClip(id);
  notify('Đang dùng kết quả đã lưu trên máy này.');
};
$('export').onclick = async () => {
  if (busy || hasEdits()) return;
  busy = true;
  syncControls();
  notify('Đang chuẩn bị tệp kết quả…');
  try {
    const response = await request('/api/export', {});
    const filename = response.headers.get('Content-Disposition')?.match(/filename="?([^";]+)"?/i)?.[1];
    download(await response.blob(), filename || 'ket-qua-duyet-' + state.round + '.json');
    notify('Đã gửi tệp kết quả đến mục tải xuống của trình duyệt.');
  } catch (error) {
    notify('Chưa xuất được kết quả. ' + error.message, true);
  } finally {
    busy = false;
    syncControls();
  }
};

let activeReviewer = '';
$('reviewer').onchange = () => {
  if (!clip || busy || state.reviewer) return;
  const name = reviewer();
  if (name === activeReviewer) return;
  if (storageGet(key(clip.id, name)) && dirty()) {
    $('reviewer').value = activeReviewer;
    notify('Mã mới đã có bản nháp cho video này. Hãy xử lý bản nháp hiện tại trước.', true);
    return;
  }
  const oldKey = key(clip.id, activeReviewer);
  activeReviewer = name;
  if (dirty()) {
    backup();
    if (!backupFailed) storageWrite(oldKey, null);
  } else loadClip(clip.id);
  storageWrite(reviewerKey() + ':draft', name);
};
window.addEventListener('beforeunload', event => {
  if (!busy && !hasEdits() && !(dirty() && backupFailed)) return;
  event.preventDefault();
  event.returnValue = '';
});
document.addEventListener('keydown', event => {
  if (!clip || event.altKey || event.ctrlKey || event.metaKey || event.repeat ||
      event.target.closest('input, textarea, select, [contenteditable]')) return;
  const choice = {'1': 'decisionYes', '2': 'decisionNo', '3': 'decisionUncertain'}[event.key];
  if (choice && !$(choice).disabled) {
    event.preventDefault();
    $(choice).click();
  }
  if (event.code === 'Space' && !event.target.closest('button, summary, a') && !$('togglePlayback').disabled) {
    event.preventDefault();
    togglePlayback();
  }
});

(async () => {
  try {
    state = await fetchState();
    $('round').textContent = 'Lượt ' + state.round;
    const name = state.reviewer || storageGet(reviewerKey()) || storageGet(reviewerKey() + ':draft') || '';
    $('reviewer').value = activeReviewer = name;
    for (const row of state.clips) $('clipSelect').add(new Option(row.id, row.id));
    refreshProgress();
    const previous = state.clips.find(row => row.id === storageGet(lastClipKey()));
    const incomplete = state.clips.find(row => {
      const item = state.records[row.id];
      return !item || item.coverage === 'pending' || row.proposals.some(p => !Object.hasOwn(item.decisions, p.id));
    });
    const first = previous ?? incomplete ?? state.clips[0];
    if (first) loadClip(first.id);
    else notify('Phiếu này chưa có video để duyệt.');
    syncControls();
  } catch (error) {
    notify('Không mở được phiếu duyệt. ' + error.message + ' Hãy tải lại trang.', true);
  }
})();
