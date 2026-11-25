"""Review real DROZY frames with original timestamps; preserve prior experiments."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'outputs/sequence_extension'
OUT = ROOT / 'outputs/mouth_pose_review'


def load():
    sessions = [s for s in json.loads((ROOT/'outputs/sessions.json').read_text()) if s['usable']]
    return {s['key']: s for s in sessions}


def data(key):
    return json.loads((BASE/'sessions'/key/'features.json').read_text(encoding='utf-8'))['camera']


def fmt(value):
    return 'NA' if value is None else f'{value:.3f}'


def frame(session, index):
    cap = cv2.VideoCapture(str(ROOT/session['video']))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError((session['key'], index))
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def sheet(items, path, columns=4, width=256):
    cellh = 254
    result = Image.new('RGB', (width*columns, cellh*int(np.ceil(len(items)/columns))), 'white')
    draw = ImageDraw.Draw(result)
    for i, (im, caption) in enumerate(items):
        im.thumbnail((width, 212))
        x, y = i % columns * width, i // columns * cellh
        result.paste(im, (x, y))
        draw.text((x+3, y+212), caption, fill='black')
    result.save(path)


def scan():
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = load()
    candidates = []
    for kind in ('mouth', 'pose', 'pitch_max'):
        images = []
        for key, s in sessions.items():
            rows = data(key)
            if kind == 'mouth':
                r = max((r for r in rows if r['mar'] is not None), key=lambda r: r['mar'])
            elif kind == 'pitch_max':
                r = max((r for r in rows if r['pitch'] is not None), key=lambda r: r['pitch'])
            else:
                # Rank local pitch range, not static between-person offsets.
                pitch = np.array([r['pitch'] if r['pitch'] is not None else np.nan for r in rows])
                scores = np.zeros(len(rows))
                for i in range(25, len(rows)-25):
                    part = pitch[i-25:i+26]
                    if np.isfinite(part).mean() >= .8:
                        scores[i] = np.nanmax(part)-np.nanmin(part)
                center = int(scores.argmax())
                near = rows[max(0, center-25):center+26]
                valid = [r for r in near if r['pitch'] is not None]
                if not valid:
                    valid = [r for r in rows if r['pitch'] is not None]
                if not valid:
                    continue
                r = min(valid, key=lambda r: r['pitch'])
            candidates.append(dict(kind=kind, kss=s['kss'], **r))
            caption = f"{key} KSS={s['kss']} t={r['t']:.1f}s frame={r['frame_index']}\nMAR={r['mar'] or 0:.3f} pitch={r['pitch'] if r['pitch'] is not None else 'NA'}"
            images.append((frame(s, r['frame_index']), caption))
        sheet(images, OUT/f'{kind}_candidates.jpg')
    (OUT/'candidates.json').write_text(json.dumps(candidates, indent=2), encoding='utf-8')
    print('Contact sheets:', OUT, flush=True)


def interval(key, start, end, step=1.0, name=None):
    sessions = load()
    s = sessions[key]
    ts = np.loadtxt(ROOT/s['timestamp'])[:, -1]/1000
    rows = data(key)
    images = []
    for t in np.arange(start, end+1e-8, step):
        index = int(np.searchsorted(ts, t, side='right')-1)
        r = min(rows, key=lambda r: abs(r['t']-t))
        caption = f"{key} t={t:.1f}s actual={ts[index]:.3f}s\nEAR={fmt(r['ear_left'])}/{fmt(r['ear_right'])} MAR={fmt(r['mar'])}"
        images.append((frame(s, index), caption))
    target = OUT/f'{name or key+"_"+str(start)}.jpg'
    sheet(images, target)
    print(target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['scan', 'interval'])
    parser.add_argument('--key')
    parser.add_argument('--start', type=float)
    parser.add_argument('--end', type=float)
    parser.add_argument('--step', type=float, default=1)
    parser.add_argument('--name')
    a = parser.parse_args()
    if a.stage == 'scan':
        scan()
    else:
        interval(a.key, a.start, a.end, a.step, a.name)
