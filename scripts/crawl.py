"""Download the Old Uyghur (U) photos of the Digital Turfan Archive, politely: 3 at a time with pauses, resumable.
Non-commercial study only. Images: Depositum der BBAW in der Staatsbibliothek zu Berlin. Do not republish without writing to them."""
import concurrent.futures as cf, html, json, pathlib, re, sys, time, urllib.parse, urllib.request
ROOT=pathlib.Path(__file__).resolve().parent.parent/'data'; B='https://turfan.bbaw.de/dta/u/'; IM=ROOT/'img'; IM.mkdir(exist_ok=True); PG=ROOT/'pages'; PG.mkdir(exist_ok=True)
def get(u,n=4):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0 (non-commercial manuscript study)'}),timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(5*(k+1))
        except Exception: time.sleep(5*(k+1))
    return None
pages=sorted(set(re.findall(r'dta_u\d+[a-z]*\.html',(ROOT/'index.htm').read_text('latin-1')))); imgs={}
def page(p):
    f=PG/p
    if not f.exists():
        d=get(B+p); time.sleep(.2)
        if d: f.write_bytes(d)
    return p,sorted(set(re.findall(r'images/([^"\'>]+?\.jpg)',html.unescape(f.read_text('latin-1')) if f.exists() else '',re.I)))
with cf.ThreadPoolExecutor(3) as ex:
    for p,l in ex.map(page,pages):
        for i in l: imgs.setdefault(i,p)
(ROOT/'images.json').write_text(json.dumps(imgs,indent=0)); print(len(pages),'pages',len(imgs),'images',flush=True)
bad=[]; done=0
def img(i):
    f=IM/i
    if f.exists() and f.stat().st_size>2000: return i,True
    d=get(B+'images/'+urllib.parse.quote(i)); time.sleep(.15)
    if d and len(d)>2000: f.write_bytes(d); return i,True
    return i,False
with cf.ThreadPoolExecutor(3) as ex:
    for i,ok in ex.map(img,imgs):
        done+=1
        if not ok: bad.append(i)
        if done%500==0: print(done,'of',len(imgs),'missing',len(bad),flush=True)
(ROOT/'missing.json').write_text(json.dumps(bad)); print('DONE',done,'missing',len(bad))
