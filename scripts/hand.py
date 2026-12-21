"""handwriting: learns which patches of writing come from the same manuscript. sees only the ink (no paper colour), front and back of a page count as the same hand.
every signature in the 2008 catalogue's multi-piece entries is held out, and used as the test. hand.py train | test"""
import numpy as np,cv2,pickle,sys,torch,torch.nn as nn,torch.nn.functional as F,time,collections
from truth import G,sigs,cat
D='../data/'; W=96; dev='mps' if torch.backends.mps.is_available() else 'cpu'
def good(p): return p['sure']>.85 or (p['both'] or 0)>.8
def upright(p):
    a=p['ink']; d=p['ang'] if p['lconf']>.3 else 0
    if abs(d)<1: return a
    h,w=a.shape; n=int(np.hypot(h,w))+2; A=cv2.getRotationMatrix2D((w/2,h/2),d,1); A[:,2]+=[n/2-w/2,n/2-h/2]; b=cv2.warpAffine(a,A,(n,n)); ys,xs=np.nonzero(b>60); return b[ys.min():ys.max()+1,xs.min():xs.max()+1] if len(ys) else b
def windows(a,rng,k):
    """k patches of 24 mm with enough writing in them"""
    a=np.pad(a,W//2); ys,xs=np.nonzero(a>120); out=[]
    if len(ys)<150: return out
    for _ in range(k*4):
        i=rng.integers(len(ys)); y,x=np.clip(ys[i]+rng.integers(-24,25),W//2,a.shape[0]-W//2),np.clip(xs[i]+rng.integers(-24,25),W//2,a.shape[1]-W//2); c=a[y-W//2:y+W//2,x-W//2:x+W//2]
        if (c>120).mean()>.025: out.append(c)
        if len(out)==k: break
    return out
def rough(c,rng):
    A=cv2.getRotationMatrix2D((W/2,W/2),rng.uniform(-6,6)+(180 if rng.random()<.15 else 0),rng.uniform(.92,1.08)); c=cv2.warpAffine(c,A,(W,W)).astype(np.float32); c=cv2.GaussianBlur(c,(0,0),rng.uniform(.3,1.1)); c=np.clip((c-128)*rng.uniform(.8,1.8)+128+rng.uniform(-45,45),0,255)
    if rng.random()<.5: y,x=rng.integers(0,W-30,2); c[y:y+rng.integers(10,30),x:x+rng.integers(10,30)]=0
    return c.astype(np.uint8)
class Net(nn.Module):
    def __init__(s,w=(32,64,128,192,256)):
        super().__init__(); L=[]; a=1
        for b in w: L+=[nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)]; a=b
        s.f=nn.Sequential(*L); s.h=nn.Linear(2*a,128)
    def forward(s,x): x=s.f(x); return F.normalize(s.h(torch.cat([x.mean((2,3)),x.amax((2,3))],1)),dim=1)
def ten(L): return torch.from_numpy(np.stack(L)).float().to(dev)[:,None]/127.5-1
def embed(P,net,k=24):
    rng=np.random.default_rng(1); E=np.zeros((len(P),128),np.float32); n=np.zeros(len(P),int); buf=[]; own=[]
    def go():
        with torch.no_grad(): e=net(ten(buf)).cpu().numpy()
        np.add.at(E,np.array(own),e); buf.clear(); own.clear()
    for i,p in enumerate(P):
        w=windows(upright(p),rng,k); n[i]=len(w); buf.extend(w); own.extend([i]*len(w))
        if len(buf)>1500: go()
    if buf: go()
    return E/np.linalg.norm(E,axis=1,keepdims=True).clip(1e-6),n
def merge(P,E,n):
    """one vector per signature"""
    S=collections.defaultdict(lambda:np.zeros(E.shape[1],np.float32))
    for p,e,k in zip(P,E,n):
        if k>=3:
            for s in sigs(p): S[s]+=e*min(k,24)
    ks=sorted(S); return ks,np.stack([S[k]/np.linalg.norm(S[k]) for k in ks])
def rank(ks,M,txt):
    ix={k:i for i,k in enumerate(ks)}; S=M@M.T; np.fill_diagonal(S,-9); R=[]; n=0
    for g in G.values():
        g=[x for x in g if x in ix]
        for a in g:
            o=[b for b in g if b!=a]
            if o: best=max(S[ix[a],ix[b]] for b in o); R.append(int((S[ix[a]]>best).sum())+1)
    R=np.array(R); print(txt,'among',len(ks),'| tested',len(R),'| first',round((R==1).mean(),3),'top10',round((R<=10).mean(),3),'top50',round((R<=50).mean(),3),'top200',round((R<=200).mean(),3),'median place',int(np.median(R)),flush=True); return S
if __name__=='__main__':
    P=[p for p in pickle.load(open(D+'pages.pkl','rb')) if good(p)]; print(len(P),'pieces kept',len({s for p in P for s in sigs(p)}),'signatures',flush=True); test={s for g in G.values() if len(g)>1 for s in g}; net=Net().to(dev)
    if sys.argv[1]=='train':
        C=collections.defaultdict(list)
        for p in P:
            if not sigs(p)&test:
                a=upright(p)
                if (a>120).sum()>500: C[p['sig']].append(a)
        C=[v for v in C.values()]; print(len(C),'manuscript pieces to learn from;',len(test),'signatures held out',flush=True); N=6000; B=64; V=4; o=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-2); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=N); rng=np.random.default_rng(0); t=time.time(); run=0
        for i in range(N):
            X=[]; y=[]
            while len(y)<B*V:
                c=rng.integers(len(C)); w=[x for a in (C[c][j] for j in rng.integers(0,len(C[c]),V)) for x in windows(a,rng,1)]
                if len(w)==V and c not in y: X+=[rough(x,rng) for x in w]; y+=[c]*V
            net.train(); e=net(ten(X)); y=torch.tensor(y,device=dev); S=e@e.T/.1; I=torch.eye(len(y),device=dev)>0; S=S.masked_fill(I,-1e4); lp=S-S.logsumexp(1,keepdim=True); pos=(y[:,None]==y[None])&~I; l=-(lp*pos).sum(1).div(V-1).mean(); o.zero_grad(); l.backward(); o.step(); sch.step(); run=.98*run+.02*l.item() if i else l.item()
            if i%1000==999: net.eval(); print(i+1,round(run,3),round(time.time()-t),'s',flush=True); T=[p for p in P]; E,n=embed(T,net,8); ks,M=merge(T,E,n); rank(ks,M,'  handwriting'); torch.save(net.state_dict(),D+'hand.pt')
    net.load_state_dict(torch.load(D+'hand.pt',map_location=dev)); net.eval(); E,n=embed(P,net); ks,M=merge(P,E,n); rank(ks,M,'handwriting, final'); rng=np.random.default_rng(0); rank(ks,(lambda z:z/np.linalg.norm(z,axis=1,keepdims=True))(rng.normal(size=M.shape)),'pure chance'); pickle.dump(dict(keys=ks,M=M,E=E,n=n),open(D+'hand.pkl','wb')); print('done')
