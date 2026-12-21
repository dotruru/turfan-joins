"""small U-Net: every pixel of a photo -> 0 glass/background, 1 manuscript, 2 paper label or sticker, 3 ruler or frame.
learns from the cut-outs the rules are sure about, plus labels and rulers pasted against real pages. works at 2 px/mm.
parts.py data | train | show SEED OUT"""
import cv2,numpy as np,pickle,sys,torch,torch.nn as nn,torch.nn.functional as F,multiprocessing as mp,collections,time,random
D='../data/'; R=2.; S=256; dev='mps' if torch.backends.mps.is_available() else 'cpu'
def sure(p):
    if p['comb']>.35 and p['asp']>5 and p['straight']>.3: return 3
    if p['fill']>.9 and p['straight']>.45 and p['area']<2600 and p['comb']<.2: return 2
    if p['straight']<.12 and p['area']>350 and not p['border'] and not p['near'] and p['con']>12 and p['comb']<.15 and p['fill']<.86 and p['inkf']>.01: return 1
    return 255
def shrink(im,sc): s=R/sc; return cv2.resize(im,(max(8,round(im.shape[1]*s)),max(8,round(im.shape[0]*s))),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
def photo(a):
    f,L=a; im=cv2.imread(D+'img/'+f); sc=L[0]['scale']; q=shrink(im,sc); H,W=q.shape[:2]; t=np.zeros((H,W),np.uint8); t[:]=0; s=R/sc
    import seg; r=seg.pieces(D+'img/'+f,15)
    cov=np.zeros(im.shape[:2],np.uint8)
    for p in r['pieces']: x,y,w,h=p['box']; cov[y:y+h,x:x+w]|=p['mask']
    cov=cv2.resize(cov,(W,H),interpolation=cv2.INTER_AREA); cov=cv2.dilate(cov,np.ones((3,3),np.uint8)); t[cov>0]=255
    for p in L:
        x,y,w,h=p['box']; X,Y=round(x*s),round(y*s); w2,h2=min(W-X,max(1,round(w*s))),min(H-Y,max(1,round(h*s)))
        if w2<2 or h2<2: continue
        m=cv2.resize(p['mask'].astype(np.uint8),(w2,h2),interpolation=cv2.INTER_NEAREST)>0; t[Y:Y+h2,X:X+w2][m]=sure(p)
    return f,q,t
class C(nn.Sequential):
    def __init__(s,a,b): super().__init__(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU())
class Net(nn.Module):
    def __init__(s,w=(24,48,96,160,224)):
        super().__init__(); s.d=nn.ModuleList([C(a,b) for a,b in zip((3,)+w[:-1],w)]); s.u=nn.ModuleList([C(w[i]+w[i-1],w[i-1]) for i in range(len(w)-1,0,-1)]); s.o=nn.Conv2d(w[0],4,1)
    def forward(s,x):
        k=[]
        for i,d in enumerate(s.d): x=d(x if i==0 else F.max_pool2d(x,2)); k.append(x)
        for i,u in enumerate(s.u): x=u(torch.cat([F.interpolate(x,scale_factor=2,mode='nearest'),k[-2-i]],1))
        return s.o(x)
def ten(q): return torch.from_numpy(np.ascontiguousarray(q)).permute(0,3,1,2).float().to(dev)/127.5-1
def crop(q,t,rng):
    H,W=t.shape; q=np.pad(q,((0,max(0,S-H)),(0,max(0,S-W)),(0,0)),mode='constant'); t=np.pad(t,((0,max(0,S-H)),(0,max(0,S-W))),constant_values=255); H,W=t.shape; y,x=rng.integers(0,H-S+1),rng.integers(0,W-S+1); return q[y:y+S,x:x+S].copy(),t[y:y+S,x:x+S].copy()
def sample(X,bank,rng):
    f,q,t=X[rng.integers(len(X))]; q,t=crop(q,t,rng)
    if rng.random()<.6 and (t==1).any():                                                              # paste a label or ruler so that it touches the page
        for _ in range(rng.integers(1,3)):
            c=2 if rng.random()<.65 else 3; pq,pm=bank[c][rng.integers(len(bank[c]))]; k=rng.integers(4); pq,pm=np.rot90(pq,k),np.rot90(pm,k); pq,pm=pq[:S,:S],pm[:S,:S]; h,w=pm.shape
            e=cv2.morphologyEx((t==1).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)); ys,xs=np.nonzero(e); i=rng.integers(len(ys)); y=int(np.clip(ys[i]-(h if rng.random()<.5 else 0)+rng.integers(-4,5),0,S-h)); x=int(np.clip(xs[i]-(w if rng.random()<.5 else 0)+rng.integers(-4,5),0,S-w))
            if ((t[y:y+h,x:x+w]==1)&pm).sum()>.35*(t==1).sum(): continue
            q[y:y+h,x:x+w][pm]=pq[pm]; t[y:y+h,x:x+w][pm]=c
    k=rng.integers(4); q,t=np.rot90(q,k),np.rot90(t,k)
    if rng.random()<.5: q,t=q[:,::-1],t[:,::-1]
    q=np.clip((q.astype(np.float32)-128)*rng.uniform(.8,1.2)+128+rng.uniform(-18,18)+rng.uniform(-9,9,3),0,255); return q.astype(np.uint8),t.copy()
def load():
    n=Net().to(dev); n.load_state_dict(torch.load(D+'parts.pt',map_location=dev)); return n.eval()
@torch.no_grad()
def look(net,q):
    H,W=q.shape[:2]; h,w=-(-H//16)*16,-(-W//16)*16; z=np.zeros((h,w,3),np.uint8); z[:H,:W]=q; return net(ten(z[None])).softmax(1)[0,:,:H,:W].float().cpu().numpy()
if __name__=='__main__':
    if sys.argv[1]=='data':
        from clean import judge
        P=pickle.load(open(D+'feat.pkl','rb'))
        with mp.Pool(9) as pool:
            for p,j in zip(P,pool.map(judge,P,64)): p.update(j)
            print(collections.Counter(sure(p) for p in P)); G=collections.defaultdict(list)
            for p in P: G[p['file']].append(p)
            G=[(f,L) for f,L in G.items() if any(sure(p)<255 for p in L) and max(p['area'] for p in L)<40000]; random.seed(0); random.shuffle(G); X=pool.map(photo,G[:5000],16)
        pickle.dump(X,open(D+'parts_data.pkl','wb')); print(len(X),'photos')
    if sys.argv[1]=='train':
        X=pickle.load(open(D+'parts_data.pkl','rb')); sig=lambda f:f[:5]; hold={s for s in {sig(f) for f,_,_ in X} if hash(s[::-1]) is not None and int(s[1:])%12==0}; V=[x for x in X if sig(x[0]) in hold]; X=[x for x in X if sig(x[0]) not in hold]; bank={2:[],3:[]}
        for f,q,t in X:
            for c in (2,3):
                n,l,s,_=cv2.connectedComponentsWithStats((t==c).astype(np.uint8))
                for k in range(1,n):
                    x,y,w,h,a=s[k]
                    if a>60: bank[c].append((q[y:y+h,x:x+w].copy(),l[y:y+h,x:x+w]==k))
        print(len(X),'train',len(V),'held out; bank',{c:len(b) for c,b in bank.items()},flush=True); net=Net().to(dev); N=3000; B=12; o=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=N); rng=np.random.default_rng(0); w=torch.tensor([.6,1.,2.,1.5],device=dev); t0=time.time(); run=0
        for i in range(N):
            b=[sample(X,bank,rng) for _ in range(B)]; q=ten(np.stack([a for a,_ in b])); t=torch.from_numpy(np.stack([a for _,a in b]).astype(np.int64)).to(dev); l=F.cross_entropy(net(q),t,weight=w,ignore_index=255); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); o.step(); sch.step(); run=.98*run+.02*l.item() if i else l.item()
            if i%500==499: print(i+1,round(run,4),round(time.time()-t0),'s',flush=True)
        torch.save(net.state_dict(),D+'parts.pt'); net.eval(); cm=np.zeros((4,4),int); vr=np.random.default_rng(5)
        for nm,fn in (('plain',None),('with pasted stickers',1)):
            cm[:]=0
            for x in V[:300]:
                q,t=(x[1],x[2]) if fn is None else sample([x],bank,vr); p=look(net,q).argmax(0); k=t<255; np.add.at(cm,(t[k],p[k]),1)
            print(nm,'share right: background, page, label, ruler',(np.diag(cm)/cm.sum(1).clip(1)).round(3))
    if sys.argv[1]=='show':
        import json; net=load(); fs=sorted(json.load(open(D+'images.json'))); P=pickle.load(open(D+'feat.pkl','rb')); sc={p['file']:p['scale'] for p in P}; bad=['u2885','u2679','u2910','u2938','u2826','u0805','u0802','u2349','u4485','u3589','u0590','u4821']; rng=random.Random(int(sys.argv[2])); L=[f for b in bad for f in fs if f.startswith(b) and f in sc][:16]+rng.sample([f for f in fs if f in sc],20); Z=np.full((6*300,6*320,3),255,np.uint8); col=np.array([[0,0,0],[0,200,0],[0,0,255],[255,80,0]])
        for n,f in enumerate(L[:36]):
            q=shrink(cv2.imread(D+'img/'+f),sc[f]); p=look(net,q).argmax(0); v=np.where((p>0)[...,None],q*.55+col[p]*.45,q*.75+60).clip(0,255).astype(np.uint8); s=min(310/v.shape[1],278/v.shape[0]); v=cv2.resize(v,None,fx=s,fy=s); y,x=(n//6)*300,(n%6)*320; Z[y:y+v.shape[0],x:x+v.shape[1]]=v; cv2.putText(Z,f[:26],(x+2,y+292),0,.42,(160,0,0),1)
        cv2.imwrite(sys.argv[3],Z)
