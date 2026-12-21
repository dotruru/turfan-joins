"""look at what is kept, what is doubtful, and at the known pairs side by side"""
import pickle,numpy as np,cv2,sys,collections
from view import cut
from truth import G,sigs
O='../out/t/'; P=pickle.load(open('../data/pages.pkl','rb')); rng=np.random.default_rng(4)
def sheet(L,out,txt,cols=12,S=160):
    R=-(-len(L)//cols); Z=np.full((R*(S+26),cols*S,3),255,np.uint8)
    for n,p in enumerate(L):
        q,m=cut(p); q[~m]=255; s=min((S-10)/max(q.shape[:2]),1); q=cv2.resize(q,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y,x=(n//cols)*(S+26),(n%cols)*S; Z[y:y+q.shape[0],x:x+q.shape[1]]=q; cv2.putText(Z,txt(p),(x,y+S+12),0,.33,(160,0,0),1)
    cv2.imwrite(out,Z)
t=lambda p:f"{p['sig'][:6]} s{p['sure']:.2f} b{-1 if p['both'] is None else p['both']:.2f}"
good=[p for p in P if p['sure']>.9 and (p['both'] is None or p['both']>.8)]; odd=[p for p in P if not(p['sure']>.9 and (p['both'] is None or p['both']>.8))]
print('agreeing',len(good),'doubtful',len(odd)); print('sure percentiles',np.percentile([p['sure'] for p in P],[1,5,10,50]).round(2),'no other side',sum(p['both'] is None for p in P),'both==0',sum(p['both']==0 for p in P)); print('area percentiles mm2',np.percentile([p['area'] for p in P],[5,25,50,75,95]).round())
sheet([good[i] for i in rng.choice(len(good),60,replace=False)],O+'good.jpg',t); sheet([odd[i] for i in rng.choice(len(odd),60,replace=False)],O+'odd.jpg',t)
