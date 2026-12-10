"""Read public research sources; no training or modification of historical outputs."""
import concurrent.futures
import datetime
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent / 'sources'
OUT.mkdir(exist_ok=True)
SOURCES = {
    'kaida_2006': 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:16679057%20AND%20SRC:MED&format=json&resultType=core',
    'doran_2001': 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:11330205%20AND%20SRC:MED&format=json&resultType=core',
    'akerstedt_2014': 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:24750198%20AND%20SRC:MED&format=json&resultType=core',
    'anderson_2023': 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10636256/fullTextXML',
    'shin_2024': 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11372212/fullTextXML',
    'drozy_home': 'https://www.drozy.ulg.ac.be/',
    'drozy_paper_record': 'https://orbi.uliege.be/handle/2268/191620',
}

def get(item):
    key, url = item
    result = dict(key=key, url=url, fetched_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'ResearchReview/1.0'})
        with urllib.request.urlopen(request, timeout=25) as response:
            payload = response.read()
            result.update(status=response.status, final_url=response.url)
        suffix = '.json' if 'format=json' in url else '.xml' if 'fullTextXML' in url else '.html'
        path = OUT / (key + suffix)
        path.write_bytes(payload)
        result.update(file=str(path), sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
        if suffix == '.xml':
            root = ET.fromstring(payload)
            rows = [' '.join(e.itertext()) for e in root.iter() if e.tag in ('p', 'title', 'table')]
            (OUT / (key + '.txt')).write_text('\n\n'.join(rows), encoding='utf-8')
        if suffix == '.json':
            data = json.loads(payload)
            papers = data.get('resultList', {}).get('result', [])
            result['papers'] = [{k:p.get(k) for k in ('id','title','doi','pubYear','abstractText')} for p in papers]
    except Exception as exc:
        result['error'] = str(exc)
    return result

with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
    results = list(pool.map(get, SOURCES.items()))
(OUT / 'manifest.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
for result in results:
    print(json.dumps(result, ensure_ascii=False))
