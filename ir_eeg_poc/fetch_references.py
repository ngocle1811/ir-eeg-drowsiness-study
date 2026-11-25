"""Capture primary reference versions; HEAD only on large source ZIP."""
import re, urllib.request, html, datetime
from common import *

def read(url):
    req=urllib.request.Request(url,headers={'User-Agent':'DROZY-local-research-check/1.0'})
    with urllib.request.urlopen(req,timeout=45) as r: return r.read().decode('utf-8')

def main():
    dest=ROOT/'references'; dest.mkdir(exist_ok=True); records=[]
    specs=[('SACD','SPIresearch/SACD','main','README.md'),
           ('InterpretableCNN','cuijiancorbin/EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN','main','README.md'),
           ('ESP-DL','espressif/esp-dl','master','operator_support_state.md')]
    for name,repo,branch,file in specs:
        try:
            commit=json.loads(read(f'https://api.github.com/repos/{repo}/commits/{branch}'))['sha']
            url=f'https://raw.githubusercontent.com/{repo}/{commit}/{file}'
            (dest/f'{name}_{file}').write_text(read(url),encoding='utf-8')
            records.append(dict(name=name,repo=repo,commit=commit,url=url,checked=True))
        except Exception as e: records.append(dict(name=name,checked=False,error=str(e)))
    try:
        page=read('https://orbi.uliege.be/handle/2268/191620')
        urls=re.findall(r'href=["\']([^"\']*DROZY\.zip[^"\']*)["\']',page)
        url=urllib.parse.urljoin('https://orbi.uliege.be',html.unescape(urls[0]))
        with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=45) as r:
            size=r.headers.get('Content-Length'); modified=r.headers.get('Last-Modified')
        if not size:
            # Read at most one byte even if the server ignores Range, then close.
            with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-0'}),timeout=45) as r:
                content_range=r.headers.get('Content-Range',''); match=re.search(r'/([0-9]+)$',content_range)
                size=match.group(1) if match else r.headers.get('Content-Length'); r.read(1)
        records.append(dict(name='DROZY',url=url,source_content_length=int(size) if size else None,
                            local_bytes=Path(CFG['zip_path']).stat().st_size,last_modified=modified,
                            same_size=int(size)==Path(CFG['zip_path']).stat().st_size if size else None))
    except Exception as e: records.append(dict(name='DROZY',error=str(e),same_size=None))
    save_json(dest/'source_versions.json',records); print(json.dumps(records,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
