"""back search against front search: new strict pairs, front strict pairs found again, where the known joins sit, the U2557 group, catalogue check.
reads data/strong.pkl strong2.pkl ranked1.pkl ranked2.pkl checked.pkl checked2.pkl (slim copies of their lists are kept in the scratchpad); writes nothing in data/. report2.py"""
import pickle,os,re,collections,numpy as np
from truth import sigs,cat
from rescore import TOUCH
import kread
T='../out/slim/'; os.makedirs(T,exist_ok=True); CUT=15
def slim(name,Pk):
    f=T+name+'.pkl'; g=f'../data/{name}.pkl'
    if os.path.exists(f) and os.path.getmtime(f)>os.path.getmtime(g): return pickle.load(open(f,'rb'))
    F=pickle.load(open(g,'rb')); P=F[Pk]; O=F['out']
    for n,o in enumerate(O): o['n']=n; o['sa']=sorted(sigs(P[o['i']])); o['sb']=sorted(sigs(P[o['j']])); o['key']=tuple(sorted((o['sa'][0],o['sb'][0]))) if o['sa'] and o['sb'] else None; o['nm']=frozenset((o['a'],o['b']))
    pickle.dump(O,open(f,'wb'),4); return O
def first(O):
    d={}
    for o in O: d.setdefault(o['nm'],o)
    return d
W=collections.defaultdict(list)
for k,(c,b) in kread.C.items():
    for n in set(map(int,re.findall(r'\bU\s?0*(\d{1,4})\b',b))): W[n].append((k,c,b))
PLUS=pickle.load(open('../data/lit/plus.pkl','rb')) if os.path.exists('../data/lit/plus.pkl') else set()
def kohd(a,b):
    """KOHD records that name numbers of both pieces; else records filed under one of the numbers"""
    both=set();own=set()
    for x in set(a)|set(b):
        for k,c,t in W.get(x,[]):
            if any(re.search(rf'\bU\s?0*{y}\b',t) for y in (b if x in a else a)): both.add((k[-12:-4],c))
            elif c and re.search(rf'\b0*{x}\b',c): own.add((x,k[-12:-4],c))
    return sorted(both,key=str),sorted(own,key=str)
def known(o):
    a,b=o['sa'],o['sb']; v=[(x,y,sorted(cat[x]&cat[y])) for x in a for y in b if cat[x]&cat[y]]; kb,ko=kohd(a,b); lit=[(min(x,y),max(x,y)) for x in a for y in b if (min(x,y),max(x,y)) in PLUS]
    return f"VOHD 2008: {'SAME ENTRY '+str(v) if v else 'not under one entry ('+', '.join(f'U{x}:'+(str(sorted(cat[x])) if cat[x] else 'not in list') for x in a+b)+')'} | KOHD: {'A RECORD NAMES BOTH '+str(kb) if kb else 'no record names both; own records: '+(str(ko) if ko else 'none in the 1,300')}"+(f' | papers name the join {lit}' if lit else '')
def side(c): return f"s {c['s']:.1f} L {c['f']['L']:.0f} ink {c['f']['inkr']:.2f}"
def chk(c): return 'no check result' if c is None else side(c)+f" off {c['off']:.1f} mm turn {c['tw']}"+(' AGREES' if c['off']<6 and c['tw']<=5 else ' no')
def where1(nm,R1f,C1f,S1f):
    """what the front search made of a pair"""
    if nm in S1f: o=S1f[nm]; return f"front search: in strong.pkl place {o['n']+1}, total {o['tot']:.1f} (front {side(o)}; back {chk(o['back'])})"
    if nm in C1f: o=C1f[nm]; return f"front search: place {o['n']+1} in ranked1 ({side(o)}); back check: {chk(o['back'])}"
    if nm in R1f: o=R1f[nm]; return f"front search: place {o['n']+1} in ranked1 ({side(o)}), below the {NC1} that got a back check"
    return 'front search: never measured (not in join_all1)'
def where2(nm,R2f,C2f,S2f):
    if nm in S2f: o=S2f[nm]; return f"back search: in strong2.pkl place {o['n']+1}, total {o['tot']:.1f} (back {side(o)}; front {chk(o['front'])})"
    if nm in C2f: o=C2f[nm]; return f"back search: place {o['n']+1} in ranked2 ({side(o)}); front check: {chk(o['front'])}"
    if nm in R2f: o=R2f[nm]; return f"back search: place {o['n']+1} in ranked2 ({side(o)}), below the {NC2} that got a front check"
    return 'back search: never measured (not in join_all2)'
if __name__=='__main__':
    S1=slim('strong','P1'); S2=slim('strong2','P2'); R1=slim('ranked1','P'); R2=slim('ranked2','P'); C1=slim('checked','P1'); C2=slim('checked2','P2'); NC1,NC2=len(C1),len(C2)
    S1f,S2f,R1f,R2f,C1f,C2f=map(first,(S1,S2,R1,R2,C1,C2))
    # a pair can be in the checked list more than once (several pieces of one photo): take the entry with the best check
    for C,Cf,k in ((C1,C1f,'back'),(C2,C2f,'front')):
        for o in C:
            c=o[k]; b=Cf[o['nm']][k]
            if c and c['off']<6 and c['tw']<=5 and not (b and b['off']<6 and b['tw']<=5): Cf[o['nm']]=o
    st1=[o for o in S1 if o['tot']>CUT]; st2=[o for o in S2 if o['tot']>CUT]; top32={o['nm'] for o in S1[:32]}; k32={o['key'] for o in S1[:32]}
    print(f"FRONT search: ranked1 {len(R1)}, back-checked {NC1}, strong.pkl {len(S1)}, strict (total>{CUT}) {len(st1)} entries = {len({o['nm'] for o in st1})} pairs")
    print(f"BACK search: ranked2 {len(R2)}, front-checked {NC2}, strong2.pkl {len(S2)}, strict (total>{CUT}) {len(st2)} entries = {len({o['nm'] for o in st2})} pairs")
    print('\n=== all strict pairs of the BACK search'); seen=set()
    for o in st2:
        if o['nm'] in seen: continue
        seen.add(o['nm']); print(f"{o['n']+1:3d} {o['a']}+{o['b']} total {o['tot']:.1f} | back {side(o)} | front {chk(o['front'])} | hand place {(o['hand'] or (0,-1))[1]+1} |",'in front top 32' if o['nm'] in top32 else 'NEW','KNOWN(2008)' if o['known'] else '')
    print('\n=== (1) strict in the back search, NOT in the top 32 of strong.pkl'); new=[]; seen=set()
    for o in st2:
        if o['nm'] in top32 or o['nm'] in seen: continue
        seen.add(o['nm']); new.append(o); print(f"\n{o['a']}+{o['b']} total {o['tot']:.1f} | back(search) {side(o)} | front(check) {chk(o['front'])} | hand place {(o['hand'] or (0,-1))[1]+1}"+(' | same numbers as a top-32 pair, other pieces' if o['key'] in k32 else '')); print('   ',where1(o['nm'],R1f,C1f,S1f)); print('   ',known(o))
    print('\nnames for two2.py:',' '.join(o['a']+'+'+o['b'] for o in new))
    print(f'\n=== (2) the {len(st1)} strict pairs of the FRONT search in the back search'); hit=0
    for o in st1:
        r=S2f.get(o['nm']); ok=bool(r and r['tot']>CUT); hit+=ok; print(f"{o['n']+1:3d} {o['a']}+{o['b']} front total {o['tot']:.1f} |",'FOUND AGAIN' if ok else 'not strict','|',where2(o['nm'],R2f,C2f,S2f))
    print(hit,'of',len(st1),'found again with total over',CUT); print('places 27-32 of strong.pkl:')
    for o in S1[len(st1):32]: print(f"{o['n']+1:3d} {o['a']}+{o['b']} front total {o['tot']:.1f} |",where2(o['nm'],R2f,C2f,S2f))
    print('\n=== (3) known real joins (TOUCH)')
    for k in sorted(TOUCH):
        for nmR,R,Cf,Sf,w in (('back search ',R2,C2f,S2f,where2),('front search',R1,C1f,S1f,where1)):
            z=[o for o in R if o['key']==k]
            if not z: print(k,nmR,'not measured'); continue
            o=z[0]; args=(o['nm'],R2f,C2f,S2f) if w is where2 else (o['nm'],R1f,C1f,S1f); print(k,nmR,f"best place {o['n']+1} of {len(R)} ({o['a']}+{o['b']} {side(o)}; {len(z)} entries) |",w(*args))
    print('\n=== (4) U2615 U2557 U3516 U6344 (and U2235, the leaf U6344 belongs to)'); G={2615,2557,3516,6344,2235}
    for nmR,R,Cf,Sf,w in (('back search ',R2,C2f,S2f,where2),('front search',R1,C1f,S1f,where1)):
        z=[o for o in R if set(o['sa'])&G and set(o['sb'])&G]; print(nmR,len(z),'entries among these numbers')
        for o in z: print('   ',f"place {o['n']+1} {o['a']}+{o['b']} {side(o)} |",(chk(Cf[o['nm']]['front' if w is where2 else 'back']) if o['nm'] in Cf else 'not checked')+(f" | total {Sf[o['nm']]['tot']:.1f}" if o['nm'] in Sf else ' | not in strong list'))
        for g in sorted(G):
            z=[o for o in R[:3000] if g in o['sa']+o['sb']][:5]; print('    best partners of U%d in the top 3000:'%g,[(o['a']+'+'+o['b'],o['n']+1,round(o['s'],1)) for o in z])
