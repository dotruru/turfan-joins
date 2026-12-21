"""is the handwriting score honest? drops pairs that share a photo, and splits by how close the catalogue numbers are"""
import pickle,numpy as np,collections,re
from truth import G,sigs,cat
from hand import good
D='../data/'; P=[p for p in pickle.load(open(D+'pages.pkl','rb')) if good(p)]; H=pickle.load(open(D+'hand.pkl','rb')); ks,M=H['keys'],H['M']; ix={k:i for i,k in enumerate(ks)}
F=collections.defaultdict(set); Z=collections.defaultdict(list)
for p in P:
    for s in sigs(p): F[s].add(p['file']); Z[s].append(p['scale'])
S=M@M.T; np.fill_diagonal(S,-9)
num=int
R=collections.defaultdict(list)
for g in G.values():
    g=[x for x in g if x in ix]
    for a in g:
        o=[b for b in g if b!=a]
        if not o: continue
        sh=[b for b in o if F[a]&F[b]]; R['shares a photo' if sh else 'separate photos'].append(0) if 0 else None
        o2=[b for b in o if not F[a]&F[b]]
        if sh: R['any photo shared'].append(int((S[ix[a]]>max(S[ix[a],ix[b]] for b in sh)).sum())+1)
        if o2:
            # others sharing a photo with a are removed from the competition
            s=S[ix[a]].copy()
            for k in ks:
                if k!=a and F[a]&F[k]: s[ix[k]]=-9
            b=max(o2,key=lambda b:S[ix[a],ix[b]]); r=int((s>S[ix[a],ix[b]]).sum())+1; R['separate photos'].append(r); d=min(abs(num(a)-num(b)) for b in o2); R['  numbers within 3' if d<=3 else '  numbers further apart'].append(r)
for k,r in R.items():
    r=np.array(r)
    if len(r): print(k,len(r),'first',round((r==1).mean(),3),'top10',round((r<=10).mean(),3),'top50',round((r<=50).mean(),3),'median',np.median(r))
# do neighbours in number look alike even when not known pairs? (photo-session leak)
n=np.array([num(k) for k in ks]); T=np.argsort(-S,1)[:,0]; print('closest match is within 3 numbers:',(abs(n[T]-n)<=3).mean().round(3),' by chance:',np.mean([(abs(n-x)<=3).mean() for x in n]).round(4))
