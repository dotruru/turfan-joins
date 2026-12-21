"""catalogue records (KOHD digital, Old Uyghur) from the Internet Archive's public copies. slow on purpose, resumable"""
import re,time,urllib.request,urllib.error,pathlib
D=pathlib.Path('../data/lit'); best={}
for l in (D/'cdx.txt').read_text().splitlines():
    if 'OldUygur' not in l: continue
    u,t=l.split()[:2]; i=re.search(r'(KOHDOldUygurMSBook_[a-z]+_\d+)',u)
    if i and (i[1] not in best or ('lang=' not in u)): best[i[1]]=(u,t)
n=0; bad=0
for k,(u,t) in sorted(best.items()):
    f=D/'kohd'/f'{k}.htm'
    if f.exists() or f.with_suffix('.missing').exists(): continue
    for a in range(4):
        try: d=urllib.request.urlopen(urllib.request.Request(f'https://web.archive.org/web/{t}id_/{u}',headers={'User-Agent':'non-commercial manuscript study'}),timeout=60).read(); f.write_bytes(d); n+=1; break
        except urllib.error.HTTPError as e:
            if e.code==404: f.with_suffix('.missing').write_text('404'); bad+=1; break
            time.sleep(20*(a+1))
        except Exception as e: time.sleep(15*(a+1))
    else: bad+=1
    time.sleep(1)
    if n%50==0: print(n,bad,flush=True)
print('done',n,bad)
