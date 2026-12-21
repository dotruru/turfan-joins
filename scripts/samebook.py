"""hard control: pieces the 2000 catalogue (VOHD 13,13) puts in the same manuscript ('Handschrift: B n') but under different entries, i.e. same scribe, same book, different leaf. how do they score?"""
import pickle,re,collections,itertools,numpy as np
t=pickle.load(open('../data/lit/vohd13/text.pkl','rb')); full='\n'.join(t[60:230])
H=[(m.start(),m[1],m[2]) for m in re.finditer(r'(?m)^\*?(\d{3}) (\*?(?:U|Mainz) ?\d+[^\n]*(?:\n\+[^\n]*)*)',full)]
E={}
for (s,n,h),nx in zip(H,H[1:]+[(len(full),'','')]):
    body=full[s:nx[0]]; b=re.search(r'Handschrift:\s*(B\s*\d+)',body)
    if not b or n in E: continue
    us={int(x) for x in re.findall(r'(?<!\*)U\s?(\d{3,4})',h)}
    if us: E[n]=(us,b[1].replace(' ',''))
by=collections.defaultdict(list)
for n,(us,b) in E.items(): by[b].append((n,us))
print(len(E),'entries with a manuscript;',sum(len(v)>1 for v in by.values()),'manuscripts with 2+ entries')
if __name__=='__main__':
    C=pickle.load(open('../data/checked.pkl','rb')); P=C['P1']
    def sg(p): return {int(z) for z in re.findall(r'u(\d{4})',p['sig'])}
    S=[sg(p) for p in P]; ms={}; ent={}
    for b,v in by.items():
        for n,us in v:
            for u in us: ms[u]=b; ent[u]=n
    J=pickle.load(open('../data/ranked1.pkl','rb'))['out']; back={(o['a'],o['b']):o for o in C['out']}
    have={u for s in S for u in s}; print('U numbers in these manuscripts:',len(ms),'with a cut-out piece:',len(set(ms)&have))
    rows=[]; touched=collections.Counter()
    for r,o in enumerate(J):
        a,b=S[o['i']],S[o['j']]
        ma={ms[u] for u in a if u in ms}; mb={ms[u] for u in b if u in ms}
        if not ma or not mb: 
            continue
        ea={ent[u] for u in a if u in ent}; eb={ent[u] for u in b if u in ent}
        kind='same entry' if ea&eb else ('same book, other leaf' if ma&mb else 'other book')
        c=back.get((o['a'],o['b'])); tot=None; ok=False
        if c and c['back']:
            k=c['back']; ok=k['off']<6 and k['tw']<=5 and min(o['f']['L'],k['f']['L'])>=28; tot=o['s']+k['s']
        rows.append((kind,r+1,o['a'],o['b'],o['s'],tot,ok,o['f']['L']))
    for kind in ('same entry','same book, other leaf','other book'):
        R=[x for x in rows if x[0]==kind]; s=np.array([x[4] for x in R]) if R else np.zeros(0)
        print(f'\n{kind}: measured {len(R)}; front score >8: {(s>8).sum()}, >10: {(s>10).sum()}, >12: {(s>12).sum()}; in top 3000: {sum(x[1]<=3000 for x in R)}; pass both sides: total>10 {sum(bool(x[6]) and x[5]>10 for x in R)}, >15 {sum(bool(x[6]) and x[5]>15 for x in R)}')
        for x in sorted(R,key=lambda x:x[1])[:12]: print('   place',x[1],x[2],x[3],'front',round(x[4],1),'total',None if x[5] is None else round(x[5],1),'both ok' if x[6] else '','L',round(x[7]))
    pickle.dump(rows,open('../data/samebook.pkl','wb'))
