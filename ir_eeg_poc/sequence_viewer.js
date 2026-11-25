'use strict';

const INDEX = JSON.parse(document.getElementById('index').textContent);
const $ = id => document.getElementById(id);
const session = $('session'), start = $('start'), slider = $('slider');
const EEG = ['Fz', 'Cz', 'C3', 'C4', 'Pz', 'Oz'];
const BAND = ['delta', 'theta', 'alpha', 'beta'];
const BAND_COLOR = {delta: '#7858a6', theta: '#087f8c', alpha: '#bc6228', beta: '#a34867'};
const CAMERA_COLOR = ['#087f8c', '#bc6228', '#7858a6'];
const NAMES = {Fz: 'Trán · đường giữa', Cz: 'Trung tâm · đường giữa',
    C3: 'Trung tâm · bên trái', C4: 'Trung tâm · bên phải', Pz: 'Đỉnh sau · đường giữa',
    Oz: 'Chẩm · đường giữa', 'EOG-V': 'Điện mắt dọc', 'EOG-H': 'Điện mắt ngang',
    EMG: 'Điện cơ', ECG: 'Điện tim', 'Cam-Sync': 'Đánh dấu camera', PVT: 'Kích thích / phản ứng'};
const REASON = {ok: 'Có số đo', timestamp_gap: 'Thiếu ảnh đủ gần mốc yêu cầu',
    nonfinite_or_outside_image: 'Điểm mặt không hợp lệ hoặc ngoài ảnh',
    degenerate_or_ratio_guard: 'Không tính được tỷ lệ hợp lệ',
    eeg_boundary: 'Không đủ mẫu EEG trong đoạn này', nonfinite_or_flat_eeg: 'Đoạn EEG không hợp lệ hoặc phẳng'};
const visibleChannels = new Set(['Fz']);
let current = null, lo = 0, span = 30, mode = 'bands', ticket = 0;
let ready = false, auxReady = false, hoverTime = null, pinned = false, cursorKind = 'camera';
let panels = [], chartPlot = null, auxiliaryPlot = null;
const fmt = (v, n=2) => v == null || !Number.isFinite(v) ? '—' :
    v.toLocaleString('vi-VN', {minimumFractionDigits: n, maximumFractionDigits: n});
const group = s => s.label === 0 ? 'nhóm thấp' : s.label === 1 ? 'nhóm cao' : 'KSS 6 · chưa gán thấp/cao';
const status = s => s.training_included ? 'Có' : s.kss === 6 ?
    (s.sync.aligned ? 'Không · KSS 6' : 'Không · KSS 6 và thời gian chưa chắc') : 'Không · thời gian chưa chắc';
const selectedChannels = () => current.channels.filter(c => c.kind === 'eeg' && visibleChannels.has(c.name));
const checkedBands = () => [...$('band-toggles').querySelectorAll('input:checked')].map(e => e.value);

const all = INDEX.sessions;
$('coverage').textContent = `${all.length} phiên có dữ liệu · 14 người`;
$('kss-coverage').textContent = `Có đủ ${all.filter(s => s.kss === 6).length} phiên KSS = 6`;
$('sync-coverage').textContent = `${all.filter(s => !s.sync.aligned).length} phiên cần lưu ý thời gian`;
$('inventory-description').textContent = `Đủ ${all.length} phiên hiện có dữ liệu; 28 phiên thuộc lần học cũ. KSS là thang tự đánh giá buồn ngủ 1–9. Lần học cũ gom 1–5 thành nhóm thấp, 7–9 thành nhóm cao; mức 6 giữ nguyên để xem.`;
$('missing-list').textContent = `Không có dữ liệu cho ${INDEX.missing.join(', ')}. Phiên 7-1 không diễn ra; năm phiên còn lại mất dữ liệu trong bản phát hành.`;
for (const s of all) {
    const o = document.createElement('option');
    o.value = s.session;
    o.textContent = `${s.session} · KSS ${s.kss}${s.kss === 6 ? ' · xem bổ sung' : ''}${!s.sync.aligned ? ' · thời gian chưa chắc' : ''}`;
    session.append(o);
    const tr = document.createElement('tr');
    for (const text of [s.session, String(s.kss), s.eeg_names.join(', '),
        s.sync.aligned ? 'Đã kiểm tra ghép camera–EEG' : 'Hai đồng hồ riêng', status(s)]) {
        const td = document.createElement('td'); td.textContent = text; tr.append(td);
    }
    $('inventory-body').append(tr);
}

async function unpack(c) {
    if (c.raw) return;
    if (typeof DecompressionStream === 'undefined') throw Error('Hãy mở bằng Chrome hoặc Edge phiên bản mới để đọc dữ liệu.');
    const binary = atob(c.packed), bytes = new Uint8Array(binary.length);
    for (let i=0; i<binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const decoded = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();
    if (decoded.byteLength !== c.samples*2) throw Error(`Kênh ${c.name} không đủ số mẫu.`);
    c.raw = new Int16Array(decoded); c.packed = '';
}

// Match SciPy sosfiltfilt on the whole session, not on the visible crop.
// Forward/backward filtering uses future samples and is for offline viewing.
function sosForward(values, config) {
    const initial = values[0];
    for (let k=0; k<config.sos.length; k++) {
        const [b0,b1,b2,a0,a1,a2] = config.sos[k];
        let z0 = config.zi[k][0]*initial, z1 = config.zi[k][1]*initial;
        for (let i=0; i<values.length; i++) {
            const x = values[i], y = b0*x+z0;
            z0 = b1*x-a1*y+z1; z1 = b2*x-a2*y;
            values[i] = y;
        }
    }
}
function ensureFiltered(c) {
    if (c.filtered) return c.filtered;
    const f = INDEX.display_filter;
    if (c.fs !== f.fs) throw Error('Tần số lấy mẫu khác cấu hình bộ lọc.');
    const n = c.samples, pad = f.padlen, extended = new Float64Array(n+2*pad);
    const at = i => c.raw[i]*c.scale+c.bias;
    for (let i=0; i<pad; i++) extended[i] = 2*at(0)-at(pad-i);
    for (let i=0; i<n; i++) extended[pad+i] = at(i);
    for (let i=0; i<pad; i++) extended[pad+n+i] = 2*at(n-1)-at(n-2-i);
    sosForward(extended, f); extended.reverse();
    sosForward(extended, f); extended.reverse();
    c.filtered = extended.slice(pad, pad+n);
    return c.filtered;
}
function rawAt(c, t) {
    const i = Math.round((t+current.meta.sync.applied_offset_s)*c.fs);
    return i < 0 || i >= c.samples ? null : c.raw[i]*c.scale+c.bias;
}
function filteredAt(c, t) {
    const i = Math.round((t+current.meta.sync.applied_offset_s)*c.fs);
    return i < 0 || i >= c.samples ? null : ensureFiltered(c)[i];
}
function setLoading(on, text) {
    ready = !on; $('load-status').textContent = text;
    for (const id of ['prev','next','start','slider','span']) $(id).disabled = on;
}
function clearCanvas(id) {
    const c = $(id); c.getContext('2d').clearRect(0,0,c.width,c.height);
}
function changeSession() {
    const mine = ++ticket, s = all.find(s => s.session === session.value);
    current = null; auxReady = false; pinned = false; hoverTime = null;
    panels = []; chartPlot = null; auxiliaryPlot = null;
    $('auxiliary').open = false; $('hover-tip').classList.add('hidden');
    for (const id of ['chart','cursor-overlay','aux-chart']) clearCanvas(id);
    window.chartState = null; window.hoverState = null; window.cursorState = null;
    setLoading(true, `Đang đọc phiên ${s.session}…`);
    $('readout').textContent = 'Đang đọc dữ liệu.'; $('eeg-readout').tBodies[0].replaceChildren();
    $('sync-notice').textContent = 'Đang đọc thông tin ghép thời gian…';
    $('session-notice').classList.add('hidden');
    const script = document.createElement('script'); script.src = s.file;
    script.onload = () => script.remove();
    script.onerror = () => {
        script.remove(); if (mine !== ticket) return;
        setLoading(true, 'Không đọc được tệp dữ liệu.');
        $('sync-notice').className = 'notice error';
        $('sync-notice').textContent = `Không tìm thấy ${s.file}. Giữ thư mục viewer_data cạnh tệp HTML.`;
    };
    document.body.append(script);
}
window.receiveTimelineSession = async payload => {
    if (payload.meta.session !== session.value) return;
    const mine = ticket;
    try {
        await Promise.all(payload.channels.filter(c => c.kind === 'eeg').map(unpack));
        if (mine !== ticket) return;
        current = payload;
        const m = payload.meta;
        $('stat-kss').textContent = `KSS ${m.kss} / 9`;
        $('stat-channels').textContent = m.eeg_names.join(' · ');
        $('stat-sampling').textContent = `${payload.channels[0].fs} mẫu / giây`;
        $('stat-training').textContent = m.training_included ? 'Có dùng để học' : 'Chỉ bổ sung để xem';
        $('subtitle').textContent = `Phiên ${m.session} · ${group(m)} · đối chiếu camera và EEG`;
        const note = $('sync-notice'); note.className = m.sync.aligned ? 'notice' : 'notice warn';
        note.textContent = m.sync.aligned ?
            `Đã kiểm tra ghép thời gian bằng Cam-Sync (kênh đánh dấu lúc ghi ảnh). EEG = thời gian camera + ${fmt(m.sync.applied_offset_s*1000,2)} mili giây. 95% độ lệch ghép ảnh–cạnh đồng bộ không quá ${fmt(m.sync.p95_abs_residual_s*1000,1)} mili giây trong kiểm tra hiện có.` :
            'Ghép thời gian chưa chắc chắn: camera dùng dấu thời gian video; EEG dùng đồng hồ đầu tệp EDF (tệp ghi sinh lý). Cùng con số giây không bảo đảm cùng thời điểm. Con trỏ không nối camera với EEG ở phiên này.';
        $('session-notice').classList.toggle('hidden', m.kss !== 6);
        $('session-notice').textContent = 'KSS = 6 được giữ nguyên để xem, chưa gán thấp/cao trong lần học cũ.';
        const hasOz = m.eeg_names.includes('Oz');
        $('oz-marker').style.opacity = hasOz ? '1' : '.25';
        $('oz-note').textContent = hasOz ? 'Có đủ 6 kênh EEG, gồm Oz. Mặc định chọn Fz để đặt gần camera; bật thêm kênh bên trên khi cần.' :
            'Có 5 kênh EEG trong phiên này; không có Oz. Bật thêm kênh bên trên khi cần.';
        $('channel-toggles').replaceChildren();
        for (const name of m.eeg_names) {
            const label = document.createElement('label'), input = document.createElement('input');
            input.type = 'checkbox'; input.value = name; input.checked = visibleChannels.has(name);
            input.onchange = () => {input.checked ? visibleChannels.add(name) : visibleChannels.delete(name); draw();};
            label.append(input, document.createTextNode(name)); $('channel-toggles').append(label);
        }
        $('primary-eeg').replaceChildren();
        for (const name of [...m.eeg_names,'all','custom']) {
            const o=document.createElement('option');o.value=name;
            o.textContent=name==='all'?'Tất cả kênh':name==='custom'?'Tự chọn nhiều kênh':name;
            $('primary-eeg').append(o);
        }
        $('aux-summary').textContent = `Các tín hiệu khác · ${m.auxiliary_names.join(', ')}`;
        setLoading(false, `Đã mở ${m.session} · ${fmt(m.duration_s,1)} giây`);
        lo = 0; updateBounds(); draw(); showReadout(lo+span/2);
    } catch (e) {
        if (mine !== ticket) return;
        setLoading(true, 'Không đọc được dữ liệu.');
        $('sync-notice').className = 'notice error'; $('sync-notice').textContent = e.message;
        console.error(e);
    }
};

function updateBounds() {
    span = Number($('span').value);
    const max = Math.max(0, current.meta.duration_s-span);
    lo = Math.min(max, Math.max(0,lo)); slider.max = start.max = String(max);
    start.value = String(Number(lo.toFixed(3))); slider.value = String(lo);
}
function setStart(value) {
    if (!ready || !current) return;
    lo = Number(value)||0; updateBounds();
    if (hoverTime == null || hoverTime < lo || hoverTime > lo+span) {
        pinned = false; hoverTime = lo+span/2;
    }
    draw(); showReadout(hoverTime);
}
function setSpan(value, center=hoverTime) {
    if (!current || !ready) return;
    const middle = center != null && center >= lo && center <= lo+span ? center : lo+span/2;
    $('span').value = String(value); span = Number(value); lo = middle-span/2;
    updateBounds(); draw(); showReadout(Math.min(lo+span, Math.max(lo,middle)));
}
function setMode(value) {
    mode = value;
    if (ready && current && mode !== 'bands' && span > 10) setSpan(5);
    else if (ready && current && mode === 'bands' && span < 10) setSpan(30);
    else {draw(); if (current && ready) showReadout(hoverTime ?? lo+span/2);}
}

function canvasSetup(id, height) {
    const canvas = $(id), w = canvas.parentElement.clientWidth, dpr = devicePixelRatio||1;
    canvas.style.height = `${height}px`; canvas.width = Math.round(w*dpr); canvas.height = Math.round(height*dpr);
    const ctx = canvas.getContext('2d'); ctx.scale(dpr,dpr);
    const left = w < 600 ? 62 : 80, right = 14;
    return {canvas,ctx,w,h:height,left,right,width:w-left-right,
        X:t => left+(t-lo)/span*(w-left-right)};
}
function panel(p, spec, top, height, min, max) {
    const b = {kind:spec.kind, channel:spec.channel, keys:spec.keys, title:spec.title,
        min,max, unit:spec.unit, y:top, step:height, top:top+25, bottom:top+height-12};
    b.height = b.bottom-b.top; b.X = p.X; b.Y = v => b.bottom-(v-min)/(max-min)*b.height;
    b.x0 = p.left; b.x1 = p.left+p.width;
    const {ctx} = p;
    ctx.fillStyle = '#17354a'; ctx.font = '600 12px Segoe UI, sans-serif';
    let title = spec.title;
    if (p.w < 600 && title.length > 34) title = title.slice(0,33)+'…';
    ctx.fillText(title,p.left,top+15);
    ctx.fillStyle = '#526a7b'; ctx.textAlign = 'right'; ctx.font = '11px Segoe UI, sans-serif';
    ctx.fillText(spec.unit,p.left-8,top+15);
    const digits = Math.max(Math.abs(min),Math.abs(max)) < 2 ? 2 : Math.abs(max-min) < 10 ? 1 : 0;
    for (let j=0; j<3; j++) {
        const v = min+(max-min)*j/2, y = b.Y(v);
        ctx.beginPath(); ctx.strokeStyle = '#dfe8ee'; ctx.moveTo(p.left,y); ctx.lineTo(b.x1,y); ctx.stroke();
        ctx.fillText(fmt(v,digits),p.left-8,y+4);
    }
    ctx.textAlign = 'left';
    const ticks = p.w < 600 ? 4 : 6;
    for (let j=0; j<=ticks; j++) {
        const x = p.X(lo+span*j/ticks);
        ctx.beginPath(); ctx.strokeStyle = '#e9f0f4'; ctx.moveTo(x,b.top); ctx.lineTo(x,b.bottom); ctx.stroke();
    }
    ctx.save(); ctx.beginPath(); ctx.rect(p.left,b.top,p.width,b.height); ctx.clip();
    return b;
}
function closePanel(p) {p.ctx.restore();}
function timeAxis(p, y, text) {
    const {ctx} = p, ticks = p.w < 600 ? 4 : 6;
    ctx.font = '11px Segoe UI,sans-serif'; ctx.textAlign = 'center'; ctx.fillStyle = '#526a7b';
    for (let j=0; j<=ticks; j++) ctx.fillText(fmt(lo+span*j/ticks,1),p.X(lo+span*j/ticks),y+14);
    ctx.fillText(text,p.left+p.width/2,y+31); ctx.textAlign = 'left';
}
function cameraRange(rows,keys,pose) {
    let min = 0, max = .1;
    for (const r of rows) for (const k of keys) if (Number.isFinite(r[k])) {
        if (pose) min = Math.min(min,r[k]); max = Math.max(max,r[k]);
    }
    return pose ? [min-5,max+5] : [0,max*1.12];
}
function drawCameraPanel(p,b,rows,keys) {
    for (const r of rows) if (r[keys[0]] === null) {
        p.ctx.fillStyle = '#d4877433'; p.ctx.fillRect(p.X(r.t)-1,b.top,3,b.height);
    }
    keys.forEach((key,j) => {
        p.ctx.beginPath(); let joined = false;
        for (const r of rows) {
            if (r[key] === null || !Number.isFinite(r[key])) {joined=false;continue;}
            const x = p.X(r.t), y = b.Y(r[key]);
            joined ? p.ctx.lineTo(x,y) : p.ctx.moveTo(x,y); joined=true;
        }
        p.ctx.strokeStyle = CAMERA_COLOR[j]; p.ctx.lineWidth = 1.5; p.ctx.stroke();
    });
}
function bandRange(c,rows,keys) {
    if ($('band-scale').value === 'fixed') return [0,100];
    let min=Infinity,max=-Infinity;
    for (const r of rows) for (const k of keys) {
        const v=r.channels[c.name][k]; if (Number.isFinite(v)) {min=Math.min(min,v);max=Math.max(max,v);}
    }
    if (!Number.isFinite(min)) return [0,100];
    const pad = Math.max(2,(max-min)*.15);
    return [Math.max(0,min-pad),Math.min(100,max+pad)];
}
function drawBandPanel(p,b,c,rows,keys) {
    for (const r of rows) if (!r.channels[c.name].valid) {
        p.ctx.fillStyle='#d4877433';
        p.ctx.fillRect(p.X(Math.max(lo,r.start)),b.top,(Math.min(lo+span,r.end)-Math.max(lo,r.start))/span*p.width,b.height);
    }
    for (const key of keys) {
        p.ctx.beginPath();
        for (const r of rows) {
            const v=r.channels[c.name][key]; if (v === null) continue;
            p.ctx.moveTo(p.X(Math.max(lo,r.start)),b.Y(v));p.ctx.lineTo(p.X(Math.min(lo+span,r.end)),b.Y(v));
        }
        p.ctx.strokeStyle=BAND_COLOR[key];p.ctx.lineWidth=2;p.ctx.stroke();
    }
}
function waveRange(c, filtered=false, auxiliary=false) {
    const offset=current.meta.sync.applied_offset_s;
    const first=Math.max(0,Math.ceil((lo+offset)*c.fs));
    const last=Math.min(c.samples,Math.floor((lo+span+offset)*c.fs)+1);
    const values=filtered ? ensureFiltered(c) : null;
    const at=i=>values ? values[i] : c.raw[i]*c.scale+c.bias;
    let min=Infinity,max=-Infinity;
    for (let i=first;i<last;i++) {const v=at(i);min=Math.min(min,v);max=Math.max(max,v);}
    const fixed = !auxiliary && $('amplitude').value !== 'auto' ? Number($('amplitude').value) : null;
    let clipped=0;
    if (!Number.isFinite(min)) {min=-1;max=1;}
    else if (fixed) {
        for (let i=first;i<last;i++) if (Math.abs(at(i))>fixed) clipped++;
        min=-fixed;max=fixed;
    } else {const pad=Math.max(.5,(max-min)*.08);min-=pad;max+=pad;}
    return {first,last,at,min,max,clipped,offset};
}
function drawWavePanel(p,b,c,r,filtered=false,auxiliary=false) {
    if (filtered) {
        // A visible caution zone, not a claim that the rest is artifact-free.
        for (const [a,z] of [[0,5],[c.duration_s-5,c.duration_s]]) {
            const first=Math.max(lo,a-r.offset),last=Math.min(lo+span,z-r.offset);
            if (last>first) {p.ctx.fillStyle='#d6aa3c25';p.ctx.fillRect(p.X(first),b.top,(last-first)/span*p.width,b.height);}
        }
    }
    const count=r.last-r.first,ctx=p.ctx;ctx.beginPath();
    let presentation='samples';
    if (count>p.width*4) {
        presentation='minmax';
        for (let pixel=0;pixel<Math.ceil(p.width);pixel++) {
            const a=Math.max(r.first,Math.ceil((lo+r.offset+pixel/p.width*span)*c.fs));
            const z=Math.min(r.last,Math.ceil((lo+r.offset+(pixel+1)/p.width*span)*c.fs));
            if (z<=a) continue;
            let min=Infinity,max=-Infinity;
            for (let i=a;i<z;i++) {const v=r.at(i);min=Math.min(min,v);max=Math.max(max,v);}
            const x=p.left+pixel+.5;ctx.moveTo(x,b.Y(min));ctx.lineTo(x,b.Y(max));
        }
    } else {
        for (let i=r.first;i<r.last;i++) {
            const x=p.X(i/c.fs-r.offset),y=b.Y(r.at(i));
            i===r.first ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
        }
    }
    ctx.strokeStyle=auxiliary ? '#64748b' : filtered ? '#226d9e' : '#087f8c';
    ctx.lineWidth=filtered ? 1.15 : .9;ctx.stroke();
    b.presentation=presentation;b.clipped=r.clipped;
}
function updateModeText() {
    for (const key of ['bands','raw','filtered']) $('mode-'+key).setAttribute('aria-pressed',String(mode===key));
    $('raw-controls').classList.toggle('hidden',mode==='bands');
    $('band-toggles').classList.toggle('hidden',mode!=='bands');
    $('filter-note').classList.toggle('hidden',mode!=='filtered');
    const focus=document.body.classList.contains('focus-view');
    $('mode-explanation').textContent = mode==='bands' ?
        'Theo dõi biến đổi chậm: EAR, MAR, góc đầu và năng lượng EEG xếp liền nhau. Theta/alpha mặc định bật; mỗi đoạn EEG dùng trọn 5 giây. Trục dọc tự phóng có ghi số %, không đổi giá trị dữ liệu.' :
        `${mode==='filtered'?'Sóng sau lọc 0,5–30 Hz':'Điện áp gốc chưa lọc'}, đơn vị µV (microvolt). Khoảng ${fmt(span,1)} giây có ${Math.round(span*512).toLocaleString('vi-VN')} mẫu mỗi kênh. Chọn 1–2 giây để thấy rõ dao động; ô EEG cao hơn và giữ cùng trục thời gian với camera.`;
    if (focus) $('mode-explanation').textContent=mode==='bands'?
        'Cùng mốc thời gian: EAR, MAR, góc đầu và EEG. Mỗi đoạn năng lượng dùng trọn 5 giây; xem số % trên trục dọc.':
        `${mode==='filtered'?'Đã lọc 0,5–30 Hz':'Sóng gốc'} · ${fmt(span,1)} giây · 512 mẫu/giây. Chọn 1–2 giây để nhìn rõ dao động.`;
    $('filter-note').textContent = focus ?
        'Lọc hai chiều dùng dữ liệu tương lai, chỉ để xem bản ghi; chưa loại hết nhiễu mắt/cơ. Vùng vàng: có thể ảnh hưởng biên.' :
        'Bộ lọc giảm trôi rất chậm và thành phần trên 30 Hz, không bảo đảm loại hết nhiễu mắt/cơ. Lọc hai chiều trên toàn phiên dùng cả dữ liệu tương lai: chỉ để xem bản ghi, không dùng để chứng minh cảnh báo sớm. Vùng vàng ở 5 giây đầu/cuối nhắc khả năng ảnh hưởng biên.';
    $('camera-axis-note').textContent='EAR: tỷ lệ độ mở mắt; MAR: tỷ lệ độ mở miệng, đều không có đơn vị. Góc đầu theo độ là ước lượng.';
    $('eeg-axis-note').textContent=current.meta.sync.aligned ?
        'Trục ngang chung: giây camera; EEG đã dịch theo Cam-Sync. Một vạch con trỏ đi qua mọi ô để đối chiếu cùng mốc.' :
        'Hai đồng hồ riêng: camera theo video, EEG theo đầu tệp EDF. Có cùng số giây nhưng chưa được xác nhận cùng thời điểm; không nối vạch con trỏ giữa hai nhóm.';
    $('render-note').textContent=mode==='bands' ?
        'Có thể chuyển trục năng lượng về 0–100% để so tỷ lệ giữa các kênh. Phần trăm năng lượng không phải xác suất buồn ngủ.' :
        'Khi nhiều mẫu rơi vào cùng cột màn hình, giữ cực tiểu/cực đại để không bỏ đỉnh hẹp. Phóng gần hơn sẽ thấy nét nối từng mẫu; không lấy trung bình để làm sóng trông phẳng.';
    $('eeg-legend').replaceChildren();
    if(mode==='bands') for(const key of checkedBands()) {
        const item=document.createElement('span'),dot=document.createElement('i');
        dot.className='dot';dot.style.background=BAND_COLOR[key];item.append(dot,document.createTextNode(key));$('eeg-legend').append(item);
    }
}
function draw() {
    if (!current || !ready) return;
    updateModeText(); $('interval').textContent=`${fmt(lo,1)}–${fmt(lo+span,1)} s`;
    const channels=selectedChannels(),camera=current.camera.filter(r=>r.t>=lo&&r.t<=lo+span);
    const rows=current.bands.filter(r=>r.end>lo&&r.start<lo+span),keys=checkedBands();
    const compact=document.body.classList.contains('focus-view')&&innerHeight<900;
    const specs=[
        {kind:'camera',keys:['ear_left','ear_right'],title:'EAR · mắt trái / phải',unit:'tỷ lệ',height:compact?64:84},
        {kind:'camera',keys:['mar'],title:'MAR · độ mở miệng',unit:'tỷ lệ',height:compact?58:78}];
    if ($('pose-toggle').checked) specs.push({kind:'camera',keys:['pitch','yaw','roll'],title:'Góc đầu · cúi-ngửa / quay / nghiêng',unit:'độ',height:compact?64:84});
    let eegHeight=Number($('eeg-height').value);
    if(document.body.classList.contains('focus-view')&&channels.length>0&&channels.length<=2) {
        const available=innerHeight-$('chart').getBoundingClientRect().top-58;
        eegHeight=Math.max(140,Math.min(eegHeight,Math.floor((available-specs.reduce((n,s)=>n+s.height,0)-46)/channels.length)));
    }
    $('primary-eeg').value=channels.length===1?channels[0].name:channels.length===current.meta.eeg_names.length?'all':'custom';
    for (const c of channels) specs.push({kind:'eeg',channel:c.name,title:`${c.name} · ${NAMES[c.name]} · ${mode==='bands'?'năng lượng':mode==='filtered'?'đã lọc 0,5–30 Hz':'điện áp gốc'}`,
        unit:mode==='bands'?'%':c.unit==='uV'?'µV':c.unit,height:eegHeight,c});
    const p=canvasSetup('chart',specs.reduce((n,s)=>n+s.height,0)+46);
    chartPlot=p;panels=[];let top=0;
    for (const spec of specs) {
        let range,wave;
        if (spec.kind==='camera') range=cameraRange(camera,spec.keys,spec.keys.includes('pitch'));
        else if (mode==='bands') range=bandRange(spec.c,rows,keys);
        else {wave=waveRange(spec.c,mode==='filtered');range=[wave.min,wave.max];}
        const b=panel(p,spec,top,spec.height,...range);panels.push(b);
        if (spec.kind==='camera') drawCameraPanel(p,b,camera,spec.keys);
        else if (mode==='bands') drawBandPanel(p,b,spec.c,rows,keys);
        else drawWavePanel(p,b,spec.c,wave,mode==='filtered');
        closePanel(p);
        if (b.clipped) {p.ctx.fillStyle='#ad4b36';p.ctx.font='11px Segoe UI,sans-serif';p.ctx.textAlign='right';p.ctx.fillText(`${b.clipped} mẫu vượt thang`,p.left+p.width,b.y+15);p.ctx.textAlign='left';}
        top+=spec.height;
    }
    timeAxis(p,top,current.meta.sync.aligned?'Thời gian camera chung (giây)':'Giây trên từng đồng hồ riêng · không mặc định đồng bộ');
    if (!channels.length) {p.ctx.fillStyle='#526a7b';p.ctx.fillText('Chọn ít nhất một kênh EEG để đối chiếu.',p.left,top+44);}
    const overlay=$('cursor-overlay');overlay.style.height=p.h+'px';overlay.width=p.canvas.width;overlay.height=p.canvas.height;
    if ($('auxiliary').open && auxReady) drawAuxiliary();
    window.chartState={session:current.meta.session,start:lo,end:lo+span,span,mode,
        cameraPoints:camera.length,eegChannels:current.meta.eeg_names,visibleChannels:channels.map(c=>c.name),
        auxiliaryChannels:current.meta.auxiliary_names,syncAligned:current.meta.sync.aligned,
        kss:current.meta.kss,trainingIncluded:current.meta.training_included,unified:true,
        panels:panels.map(({kind,channel,keys,top,bottom,x0,x1,min,max,presentation,clipped})=>({kind,channel,keys,top,bottom,x0,x1,min,max,presentation,clipped})),
        height:p.h,selectedBands:keys,filtered:mode==='filtered'};
    if (hoverTime==null || hoverTime<lo || hoverTime>lo+span) hoverTime=lo+span/2;
    showReadout(hoverTime);drawCursor();
}
function drawCursor() {
    clearCanvas('cursor-overlay');
    $('release-cursor').disabled=!pinned;
    $('pin-state').textContent=pinned ? `Đã giữ mốc ${fmt(hoverTime,3)} s · bấm lần nữa để thả` : 'Di chuột để xem · bấm để giữ mốc';
    if (!chartPlot || hoverTime==null || hoverTime<lo || hoverTime>lo+span) return;
    const ctx=$('cursor-overlay').getContext('2d'),dpr=devicePixelRatio||1;
    ctx.save();ctx.scale(dpr,dpr);ctx.strokeStyle=pinned?'#b05a25':'#36566b';ctx.setLineDash([4,3]);ctx.lineWidth=1;
    const active=panels.filter(b=>current.meta.sync.aligned || b.kind===cursorKind),x=chartPlot.X(hoverTime);
    for (const b of active) {ctx.beginPath();ctx.moveTo(x,b.top);ctx.lineTo(x,b.bottom);ctx.stroke();}
    ctx.restore();
    window.cursorState={time:hoverTime,pinned,kind:cursorKind,linked:current.meta.sync.aligned,
        panels:active.map(b=>({kind:b.kind,channel:b.channel,keys:b.keys})),x};
}
function showReadout(t) {
    if (!current || !ready) return;
    hoverTime=t;
    const r=current.camera.reduce((a,b)=>Math.abs(a.t-t)<Math.abs(b.t-t)?a:b);
    const block=current.bands.find(b=>b.start<=t&&b.end>t),clock=current.meta.sync.aligned?'camera chung':'hai đồng hồ riêng';
    $('hover-time').textContent=`${fmt(t,3)} s · ${clock}`;
    $('readout').textContent=`Mốc camera gần con trỏ: ${fmt(r.t,3)} s\nẢnh thực tế: ${fmt(r.measured_t,3)} s · khung ${r.frame_index??'—'}\nEAR trái / phải: ${fmt(r.ear_left,3)} / ${fmt(r.ear_right,3)}\nMAR: ${fmt(r.mar,3)}\nGóc đầu: ${fmt(r.pitch,1)} / ${fmt(r.yaw,1)} / ${fmt(r.roll,1)} độ\n${REASON[r.reason]||r.reason}`;
    $('eeg-readout-note').textContent=block ? `Đoạn [${fmt(block.start,1)}; ${fmt(block.end,1)}) s${current.meta.sync.aligned?' theo trục camera':' theo đồng hồ EDF'}. Kết quả năng lượng dùng trọn đoạn 5 giây. Điện áp trong bảng luôn là mẫu gốc.` : 'Không có đoạn đủ 5 giây tại đây; vẫn xem điện áp gốc nếu có mẫu.';
    const tbody=$('eeg-readout').tBodies[0];tbody.replaceChildren();
    for (const c of current.channels.filter(c=>c.kind==='eeg')) {
        const tr=document.createElement('tr'),v=block?.channels[c.name];
        for (const text of [c.name,`${fmt(rawAt(c,t))} ${c.unit==='uV'?'µV':c.unit}`,...BAND.map(k=>fmt(v?.[k])),fmt(v?.total)]) {
            const td=document.createElement('td');td.textContent=text;tr.append(td);
        }
        if (v && !v.valid) tr.title=REASON[v.reason]||v.reason;tbody.append(tr);
    }
    const strips=[`${fmt(t,3)} s`];
    if (current.meta.sync.aligned || cursorKind==='camera') strips.push(`EAR ${fmt(r.ear_left,3)} / ${fmt(r.ear_right,3)}`,`MAR ${fmt(r.mar,3)}`);
    if (current.meta.sync.aligned || cursorKind==='eeg') for (const c of selectedChannels()) {
        const v=block?.channels[c.name];
        strips.push(mode==='bands'?`${c.name} θ ${fmt(v?.theta)}% · α ${fmt(v?.alpha)}%`:
            `${c.name} ${fmt(mode==='filtered'?filteredAt(c,t):rawAt(c,t))} µV${mode==='filtered'?' (đã lọc)':''}`);
    }
    if (!current.meta.sync.aligned) strips.push('Hai đồng hồ riêng · chưa đối chiếu camera–EEG');
    $('cursor-strip').textContent=strips.join('   |   ');
    window.hoverState={time:t,camera:r,block:block||null,
        raw:Object.fromEntries(current.channels.filter(c=>c.kind==='eeg').map(c=>[c.name,rawAt(c,t)]))};
}
function hoverAt(e, force=false) {
    if (!chartPlot || !current || !ready || (pinned && !force)) return;
    const rect=$('chart').getBoundingClientRect(),p=chartPlot;
    const x=Math.max(p.left,Math.min(p.left+p.width,e.clientX-rect.left));
    const b=panels.find(b=>e.clientY-rect.top>=b.y && e.clientY-rect.top<b.y+b.step);
    cursorKind=b?.kind||'camera';showReadout(lo+(x-p.left)/p.width*span);drawCursor();
    const tip=$('hover-tip'),r=window.hoverState.camera,block=window.hoverState.block;
    let text=`${fmt(hoverTime,3)} s · ${current.meta.sync.aligned?'trục camera chung':cursorKind==='camera'?'đồng hồ camera':'đồng hồ EEG / EDF'}`;
    if (current.meta.sync.aligned || cursorKind==='camera') text+=`\nEAR ${fmt(r.ear_left,3)} / ${fmt(r.ear_right,3)} · MAR ${fmt(r.mar,3)}`;
    const c=b?.channel?current.channels.find(c=>c.name===b.channel):selectedChannels()[0];
    if (c && (current.meta.sync.aligned || cursorKind==='eeg')) {
        const v=block?.channels[c.name];
        text+=`\n${c.name}: θ ${fmt(v?.theta)}% · α ${fmt(v?.alpha)}%`;
        if (mode!=='bands') text+=`\n${mode==='filtered'?'Điện áp đã lọc':'Điện áp gốc'}: ${fmt(mode==='filtered'?filteredAt(c,hoverTime):rawAt(c,hoverTime))} µV`;
        if (block) text+=`\nNăng lượng trên [${fmt(block.start,1)}; ${fmt(block.end,1)}) s`;
    }
    if (r.reason!=='ok' && (current.meta.sync.aligned || cursorKind==='camera')) text+=`\n${REASON[r.reason]||r.reason}`;
    tip.textContent=text;tip.classList.remove('hidden');
    tip.style.left=Math.max(8,Math.min(innerWidth-tip.offsetWidth-8,e.clientX+16))+'px';
    tip.style.top=Math.max(8,Math.min(innerHeight-tip.offsetHeight-8,e.clientY+16))+'px';
}

function drawAuxiliary() {
    const channels=current.channels.filter(c=>c.kind!=='eeg'),p=canvasSetup('aux-chart',channels.length*180+40);
    auxiliaryPlot=p;
    channels.forEach((c,j)=>{
        const r=waveRange(c,false,true),spec={kind:'eeg',channel:c.name,title:`${c.name} · ${NAMES[c.name]}`,unit:c.unit==='uV'?'µV':c.unit};
        const b=panel(p,spec,j*180,180,r.min,r.max);drawWavePanel(p,b,c,r,false,true);closePanel(p);
    });
    timeAxis(p,channels.length*180,current.meta.sync.aligned?'Thời gian camera chung (giây)':'Đồng hồ EDF (giây)');
}
$('auxiliary').addEventListener('toggle',async()=>{
    if (!$('auxiliary').open || !current || !ready) return;
    const payload=current,mine=ticket;$('aux-status').textContent='Đang đọc các tín hiệu phụ…';
    try {
        await Promise.all(payload.channels.filter(c=>c.kind!=='eeg').map(unpack));
        if (mine!==ticket) return;auxReady=true;drawAuxiliary();
        $('aux-status').textContent='Các tín hiệu phụ giữ điện áp gốc, tự chia thang; không dùng bộ lọc hiển thị EEG.';
    } catch(e) {$('aux-status').textContent=e.message;console.error(e);}
});
$('chart').addEventListener('pointermove',e=>hoverAt(e));
$('chart').addEventListener('click',e=>{
    if (pinned) {pinned=false;hoverAt(e,true);} else {hoverAt(e,true);pinned=true;drawCursor();}
});
$('chart').addEventListener('pointerleave',()=>{$('hover-tip').classList.add('hidden');});
$('release-cursor').onclick=()=>{pinned=false;drawCursor();};
session.onchange=changeSession;
start.oninput=()=>setStart(start.value);slider.oninput=()=>setStart(slider.value);
$('span').onchange=()=>setSpan(Number($('span').value));
$('prev').onclick=()=>setStart(lo-span);$('next').onclick=()=>setStart(lo+span);
for (const key of ['bands','raw','filtered']) $('mode-'+key).onclick=()=>setMode(key);
for (const id of ['amplitude','eeg-height','pose-toggle','band-scale']) $(id).onchange=draw;
for (const e of $('band-toggles').querySelectorAll('input')) e.onchange=draw;
function selectChannels(allChannels) {
    visibleChannels.clear();
    for (const name of current.meta.eeg_names) if (allChannels || name==='Fz') visibleChannels.add(name);
    for (const e of $('channel-toggles').querySelectorAll('input')) e.checked=visibleChannels.has(e.value);
    draw();
}
$('only-fz').onclick=()=>{if(current&&ready)selectChannels(false);};
$('all-eeg').onclick=()=>{if(current&&ready)selectChannels(true);};
$('primary-eeg').onchange=()=>{
    if(!current||!ready)return;const value=$('primary-eeg').value;
    if(value==='custom'){$('plot-settings').open=true;return;}
    visibleChannels.clear();for(const name of current.meta.eeg_names)if(value==='all'||name===value)visibleChannels.add(name);
    for(const e of $('channel-toggles').querySelectorAll('input'))e.checked=visibleChannels.has(e.value);draw();
};
$('plot-settings').addEventListener('toggle',()=>requestAnimationFrame(draw));
$('focus-view').onclick=()=>{
    const on=document.body.classList.toggle('focus-view');
    $('focus-view').textContent=on?'Trở về trang đầy đủ':'Phóng vùng đồ thị';
    if(on)$('plot-settings').open=false;
    scrollTo(0,0);requestAnimationFrame(()=>{draw();});
};
let resizeTimer;addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(draw,120);});
addEventListener('keydown',e=>{if(e.key==='Escape'&&pinned){pinned=false;drawCursor();}});
changeSession();
