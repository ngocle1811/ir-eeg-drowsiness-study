from common import *
import urllib.request, urllib.parse, concurrent.futures, re, html

def fetch(item):
    name,url=item
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'Research/1.0'})
        raw=urllib.request.urlopen(req,timeout=25).read(1500000).decode('utf-8','replace')
        if 'format=json' in url:
            d=json.loads(raw)
            papers=[{k:x.get(k) for k in ('id','pmcid','doi','title','authorString','pubYear','abstractText')}
                    for x in d['resultList']['result']]
            return dict(name=name,url=url,papers=papers)
        clean=re.sub(r'<(script|style)\b[^>]*>.*?</\1>','',raw,flags=re.S)
        clean=html.unescape(re.sub('<[^>]+>',' ',clean))
        return dict(name=name,url=url,text=re.sub(r'\s+',' ',clean).strip())
    except Exception as e:
        return dict(name=name,url=url,error=str(e))

if __name__=='__main__':
    queries=['TITLE_ABS:microsleep AND TITLE_ABS:prediction',
             'TITLE_ABS:PERCLOS AND TITLE_ABS:review',
             'TITLE_ABS:drowsiness AND TITLE_ABS:heart AND TITLE_ABS:variability']
    tasks=[('DROZY official','https://www.drozy.ulg.ac.be/'),
           ('Distillation Hinton 2015','https://arxiv.org/abs/1503.02531'),
           ('Generalized distillation','https://arxiv.org/abs/1511.03643')]
    tasks += [(q,'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query='+urllib.parse.quote(q)+'&format=json&pageSize=10&resultType=core') for q in queries]
    results=list(concurrent.futures.ThreadPoolExecutor(6).map(fetch,tasks))
    write(RUN/'research_sources.json',results)
    for r in results:
        print(json.dumps(r,ensure_ascii=False)[:25000],flush=True)
