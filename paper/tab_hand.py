"""Table: how good is the handwriting similarity, tested on shelf numbers held out of its training (all shelf numbers in multi-piece entries of the 2008 concordance).
Same test as scripts/leak.py, plus top 100 (the search lists the 100 nearest). A partner that shares a photograph with the query is not counted, and other
shelf numbers on the query's own photographs are removed from the competition, because pieces photographed together are trivially similar.
Run from paper/: ../.venv/bin/python tab_hand.py -> tables/hand.json   (loads ../data/pages.pkl, about 8 GB of memory)"""
import sys,os,json,pickle,collections; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np
from truth import G,sigs
from hand import good
P=pickle.load(open('../data/pages.pkl','rb')); F=collections.defaultdict(set)
for p in P:
    if good(p):
        for s in sigs(p): F[s].add(p['file'])
del P
H=pickle.load(open('../data/hand.pkl','rb')); ks,M=H['keys'],H['M']; ix={k:i for i,k in enumerate(ks)}; S=M@M.T; np.fill_diagonal(S,-9); R={'all (as in hand.log)':[], 'partner on a separate photograph':[], 'partner shares a photograph':[]}
for g in G.values():
    g=[x for x in g if x in ix]
    for a in g:
        o=[b for b in g if b!=a]
        if not o: continue
        R['all (as in hand.log)'].append(int((S[ix[a]]>max(S[ix[a],ix[b]] for b in o)).sum())+1)
        sh=[b for b in o if F[a]&F[b]]; o2=[b for b in o if not F[a]&F[b]]
        if sh: R['partner shares a photograph'].append(int((S[ix[a]]>max(S[ix[a],ix[b]] for b in sh)).sum())+1)
        if o2:
            s=S[ix[a]].copy()
            for k in ks:
                if k!=a and F[a]&F[k]: s[ix[k]]=-9
            R['partner on a separate photograph'].append(int((s>max(S[ix[a],ix[b]] for b in o2)).sum())+1)
rng=np.random.default_rng(0); Z=rng.normal(size=M.shape); Z/=np.linalg.norm(Z,axis=1,keepdims=True); SZ=Z@Z.T; np.fill_diagonal(SZ,-9); ch=[]
for g in G.values():
    g=[x for x in g if x in ix]
    for a in g:
        o=[b for b in g if b!=a]
        if o: ch.append(int((SZ[ix[a]]>max(SZ[ix[a],ix[b]] for b in o)).sum())+1)
R['random vectors (chance)']=ch; out={'n_shelf_numbers':len(ks)}
for k,r in R.items():
    r=np.array(r); out[k]=dict(n=int(len(r)),first=float((r==1).mean()),top10=float((r<=10).mean()),top50=float((r<=50).mean()),top100=float((r<=100).mean()),top200=float((r<=200).mean()),median_place=float(np.median(r)))
    print(f"{k:36s} n {len(r):3d} first {(r==1).mean():.3f} top10 {(r<=10).mean():.3f} top50 {(r<=50).mean():.3f} top100 {(r<=100).mean():.3f} top200 {(r<=200).mean():.3f} median place {np.median(r):.0f} of {len(ks)}")
# a cruder guide for comparison: closeness of shelf number (pieces of one leaf were often numbered together)
num=np.array([float(k) for k in ks]); bl=[]
for g in G.values():
    g=[x for x in g if x in ix]
    for a in g:
        o2=[b for b in g if b!=a and not F[a]&F[b]]
        if not o2: continue
        d=np.abs(num-num[ix[a]]); d[ix[a]]=1e9
        for k in ks:
            if k!=a and F[a]&F[k]: d[ix[k]]=1e9
        bl.append(int((d<min(d[ix[b]] for b in o2)).sum())+1)
r=np.array(bl); out['nearest shelf number (baseline)']=dict(n=int(len(r)),first=float((r==1).mean()),top10=float((r<=10).mean()),top50=float((r<=50).mean()),top100=float((r<=100).mean()),median_place=float(np.median(r)))
print('nearest shelf number baseline',out['nearest shelf number (baseline)'])
# were the strict pairs' shelf numbers in the training of the handwriting network? (held out = every shelf number in a multi-piece entry of the 2008 list)
import csv,re
held={x for g in G.values() for x in g}; rows=list(csv.DictReader(open('../paper/tables/strict_first.csv')))+list(csv.DictReader(open('../paper/tables/strict_cross.csv')))
n=lambda x:int(re.match(r'u(\d+)',x).group(1)); tr=[(r['a'],r['b']) for r in rows if n(r['a']) not in held and n(r['b']) not in held]
out['strict_pairs']=len(rows); out['strict_pairs_both_pieces_trained_on']=len(tr); out['main_candidates_trained_on']={k:(n(k) not in held) for k in ('u2116','u1547','u2478','u2670','u3579')}
print('strict pairs',len(rows),'both pieces in training',len(tr),out['main_candidates_trained_on'],'key type',type(ks[0]),type(next(iter(held))))
os.chdir('../paper'); json.dump(out,open('tables/hand.json','w'),indent=1)
