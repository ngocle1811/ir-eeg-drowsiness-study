"""Print and inspect the local report using an isolated headless browser."""
import json
import subprocess
from pathlib import Path

import fitz
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
PDF_DIR = HERE / 'output/pdf'
TEMP = HERE / 'tmp/pdfs'
PDF_DIR.mkdir(parents=True, exist_ok=True)
TEMP.mkdir(parents=True, exist_ok=True)
PDF = PDF_DIR / 'BAO_CAO_THAY_EEG_RUN04_20261206.pdf'

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width': 1100, 'height': 1000}, device_scale_factor=1)
    page.route('http://**/*', lambda route: route.abort())
    page.route('https://**/*', lambda route: route.abort())
    page.goto((HERE / 'BAO_CAO_THAY_EEG_RUN04.html').as_uri(), wait_until='load')
    page.locator('#ket-luan').screenshot(path=str(TEMP / 'html_cover.png'))
    plain = page.locator('body').inner_text()
    (HERE / 'BAO_CAO_THAY_EEG_RUN04.txt').write_text(plain, encoding='utf-8')
    page.emulate_media(media='print')
    page.pdf(path=str(PDF), format='A4', print_background=True, prefer_css_page_size=True,
             display_header_footer=True, header_template='<span></span>',
             footer_template='<div style="font:8px Arial;width:100%;text-align:center;color:#607780;">DROZY · Kết quả phát triển · 06/12/2026 &nbsp; | &nbsp; <span class="pageNumber"></span> / <span class="totalPages"></span></div>')
    browser.close()

doc = fitz.open(PDF)
pages = []
for i, page in enumerate(doc):
    text = page.get_text()
    pages.append({'page': i + 1, 'chars': len(text), 'first_lines': text.splitlines()[:4], 'last_lines': text.splitlines()[-4:]})
    assert '\ufffd' not in text
full = ''.join(p.get_text() for p in doc)
for phrase in ['70,05%', '69,20%', '68,97%', '60,37%', '55,91%', '71,41%', '5.148', '1.196', 'Makowski']:
    assert phrase in full, phrase
subprocess.run(['pdftoppm', '-png', '-scale-to', '1100', str(PDF), str(TEMP / 'page')], check=True, capture_output=True)
pngs = sorted(TEMP.glob('page-*.png'), key=lambda p: int(p.stem.split('-')[-1]))
assert len(pngs) == len(doc)
thumbs = []
for i, path in enumerate(pngs):
    im = Image.open(path).convert('RGB')
    im.thumbnail((540, 765))
    canvas = Image.new('RGB', (560, 800), '#dce4e7')
    canvas.paste(im, ((560 - im.width) // 2, 25))
    ImageDraw.Draw(canvas).text((18, 5), f'PAGE {i + 1}', fill='#18333e')
    thumbs.append(canvas)
contact = Image.new('RGB', (1120, 800 * ((len(thumbs) + 1) // 2)), 'white')
for i, im in enumerate(thumbs):
    contact.paste(im, ((i % 2) * 560, (i // 2) * 800))
contact.save(TEMP / 'contact_sheet.png')
qa = {'pdf': str(PDF), 'pages': pages, 'file_bytes': PDF.stat().st_size,
      'required_metric_strings_present': True, 'replacement_characters': 0,
      'rendered_with': 'Poppler pdftoppm', 'visual_review': 'pending'}
(HERE / 'render_qa.json').write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(qa, ensure_ascii=False, indent=2))
