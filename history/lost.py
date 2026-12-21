"""which catalogued pairs vanished in the cleaning, and why"""
import pickle,json,collections,re
from clean import bad
from truth import G,sigs
import cv2,numpy as np
D='../data/'; old=pickle.load(open(D+'feat.pkl','rb')); new=pickle.load(open(D+'clean.pkl','rb'))
print('fields',sorted(new[0].keys()))
def have(P,side): return {s for p in P if p['side']==side or side is None for s in sigs(p)}
pairs={(a,b) for g in G.values() for a in g for b in g if a<b}
print('pairs in the catalogue',len(pairs))
for nm,P in (('before',old),('after',new)):
    for side in (1,2,0,None): h=have(P,side); print(nm,'side',side,'signatures',len(h),'pairs',sum(a in h and b in h for a,b in pairs))
imgs=json.load(open(D+'images.json')); s=json.dumps(imgs)[:300]; print(s)
key={s for p in pairs for s in p}; hn=have(new,None); gone=[k for k in sorted(key) if k in have(old,None) and k not in hn]; print('catalogued signatures fully lost in cleaning',len(gone),gone[:40])
import os
keep={id(p) for p in new}; 
from clean import judge
L=[p for p in old if sigs(p)&set(gone)]
for p in L: p.update(judge(p))
print(collections.Counter(bad(p) for p in L))
from view import cut
L=sorted(L,key=lambda p:-p['area'])[:72]; Z=np.full((6*190,12*160,3),255,np.uint8)
for n,p in enumerate(L):
    q,m=cut(p); q[~m]=255; s=min(150/max(q.shape[:2]),1); q=cv2.resize(q,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y,x=(n//12)*190,(n%12)*160; Z[y:y+q.shape[0],x:x+q.shape[1]]=q; cv2.putText(Z,f"{bad(p)} {p['sig'][:8]} con{p['con']:.0f} s{p['straight']:.2f}",(x,y+170),0,.33,(160,0,0),1)
cv2.imwrite('../out/t/lost.jpg',Z)
