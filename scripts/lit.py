"""first look in the literature on disk for pairs of shelf numbers: lit.py 1035+1032 2116+1547 ...
for each pair: is it filed together in the 2008 concordance; printed catalogue pages (VOHD 13,10 and 13,12-13,26) that name both; the heading of each one's own entry; archived KOHD records"""
import pickle,glob,re,sys,os
from truth import cat
VOL={}
for f in sorted(glob.glob('../data/lit/**/*.pkl',recursive=True)):
    if os.path.basename(f)=='plus.pkl': continue
    m=re.search(r'XIII(\d\d)',f) or re.search(r'vohd13_?(\d\d)?',f); t=pickle.load(open(f,'rb'))
    if isinstance(t,list) and t and isinstance(t[0],str): VOL[('13,'+m.group(1)) if m and m.group(1) else ('13,13' if f.endswith('vohd13/text.pkl') else os.path.basename(os.path.dirname(f)))]=t
def rx(n): return re.compile(r'(?<![\w.])U\s?0*%d(?![\d])(?!\s?[a-z]\b)'%n)
def heads(n):
    """catalogue entries headed by this shelf number: lines like '197  U 1212 (...) + U 1087'"""
    out=[]
    for v,t in VOL.items():
        for pi,p in enumerate(t):
            for m in re.finditer(r'(?m)^\s*[#*]?\d{1,3}\s{1,4}(?:[*#]?(?:U|Mainz|Ch/U|MIK)[^\n]{0,160})$',p):
                if rx(n).search(m.group(0)): out.append((v,pi,re.sub(r'\s+',' ',m.group(0)).strip()[:170],re.sub(r'\s+',' ',p[m.end():m.end()+260]).strip()))
    return out
def look(a,b):
    A,B=rx(a),rx(b); print(f'===== U {a} + U {b} | 2008 concordance files them together:',bool(cat.get(a,set())&cat.get(b,set())))
    both=[(v,pi) for v,t in VOL.items() for pi,p in enumerate(t) if A.search(p) and B.search(p)]
    for v,pi in both[:6]:
        p=VOL[v][pi]; m=A.search(p); n=B.search(p); i=min(m.start(),n.start()); print(f'  BOTH in VOHD {v} pdf page {pi+1}:',re.sub(r'\s+',' ',p[max(0,i-80):i+240]))
    if not both: print('  no printed page names both')
    for n in (a,b):
        h=heads(n)
        for v,pi,l,nx in h[:3]: print(f'  U {n} entry, VOHD {v} p.{pi+1}: {l} || {nx[:200]}')
        if not h:
            pg=[(v,pi) for v,t in VOL.items() for pi,p in enumerate(t) if rx(n).search(p)]; print(f'  U {n}: no entry heading found; mentioned on',[f'{v}:{pi+1}' for v,pi in pg[:8]] or 'no page')
if __name__=='__main__':
    print('volumes on disk:',sorted(VOL))
    try:
        from kread import C
        K={}
        for k,(c,bd) in C.items():
            if c: 
                for x in re.findall(r'U\s?0*(\d+)',c): K.setdefault(int(x),[]).append((k,c,bd))
    except Exception as e: K={}; print('no KOHD records',e)
    for q in sys.argv[1:]:
        a,b=map(int,q.split('+')); look(a,b)
        for n,o in ((a,b),(b,a)):
            for k,c,bd in K.get(n,[])[:2]:
                i=bd.find('Content '); print(f'  KOHD record of U {n} ({c.strip()[:40]}):',re.sub(r'\s+',' ',bd[i:i+230]) if i>=0 else '', '| NAMES U %d'%o if rx(o).search(bd) else '')
