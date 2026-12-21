"""what the cross-side search found: strict pairs (hold on both faces, total over CUT), told apart from what the first search had,
with a flag where one edge has two strong partners (stack break: neither can be claimed without text).   crossrep.py [CUT] [file]"""
import pickle,sys,re,collections
from linedir import linedir
from truth import cat
CUT=float(sys.argv[1]) if len(sys.argv)>1 else 15.; F=pickle.load(open(sys.argv[2] if len(sys.argv)>2 else '../data/cross.pkl','rb'))
num=lambda s:tuple(int(x) for x in re.findall(r'u(\d{4})',s))
def key(a,b): return tuple(sorted((a,b)))
best={}
for o in F['strong']:
    k=key(o['a'],o['b'])
    if k not in best or o['tot']>best[k]['tot']: best[k]=o
C=sorted(best.values(),key=lambda o:-o['tot']); strict=[o for o in C if o['tot']>CUT]
same={key(t['a'],t['b']):t['o']['tot'] for t in pickle.load(open('../data/top.pkl','rb')) if t['o']['tot']>CUT}
print(len(C),'cross-side pairs hold on both faces;',len(strict),'with total over',CUT,'; first search had',len(same),'over',CUT)
partners=collections.defaultdict(list)
for k,v in same.items():
    for x in k: partners[x].append((k,'same-side',v))
for o in strict:
    k=key(o['a'],o['b'])
    for x in k: partners[x].append((k,'cross-side',o['tot']))
def known(a,b): return any(cat.get(x,set())&cat.get(y,set()) for x in num(a) for y in num(b))
for n,o in enumerate(strict):
    k=key(o['a'],o['b']); rivals=sorted({(kk,w,round(v,1)) for x in k for kk,w,v in partners[x] if kk!=k})
    PC=F['pieces']; ms=[]
    for oo in (o,o['back']):
        if oo['i'] in PC and oo['j'] in PC:
            da,sa_,na=linedir(PC[oo['i']]); db,sb_,nb=linedir(PC[oo['j']]); ms.append('%+.1f%s'%(float(oo['turn'])-(db-da),'' if min(sa_,sb_)>=1.8 and min(na,nb)>=3 else '?'))
        else: ms.append('n/a')
    print(n,o['a'],'side',o['sa'],'+',o['b'],'side',o['sb'],'| lines off parallel '+' / '.join(ms)+' deg','| total %.1f'%o['tot'],'| contact %.0f / %.0f mm'%(o['f']['L'],o['back']['f']['L']),'| second face off %.1f mm'%o['back']['off'],'| strokes',o['f']['strokes'],o['back']['f']['strokes'],'| hand place',o['hand'][1],'| IN 2008 KEY' if known(o['a'],o['b']) else '','| RIVALS: '+str(rivals) if rivals else '')
print('\nfor lit.py:',' '.join('%d+%d'%(num(o['a'])[0],num(o['b'])[0]) for o in strict if not known(o['a'],o['b'])))
