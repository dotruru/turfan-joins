"""torn edges, only between fragments whose handwriting agrees. python join2.py SIDE known|all TOP"""
import numpy as np,cv2,pickle,torch,sys,time,multiprocessing as mp,warnings,collections; warnings.filterwarnings('ignore')
import match as M, fine as F; from train import half,KEYS; from truth import G,sigs,same
D='../data/'; TURNS=(0,-4,4); dev=M.dev
FAST=1
def SIZES(need): return ((256,1,need<=256),(256,2,(need>256)&(need<=512)),(512,2,(need>512)&(need<=1024))) if FAST else ((256,1,need<=256),(512,1,(need>256)&(need<=512)),(512,2,(need>512)&(need<=1024)))
def fld(a):
    m,k,d,s=a; h=half(m,k.astype(np.float32)/255)
    f=M.fields(*h,d); sh=f[0].shape
    if s==2: f=[cv2.resize(np.pad(x,((0,x.shape[0]%2),(0,x.shape[1]%2))),((x.shape[1]+1)//2,(x.shape[0]+1)//2),interpolation=cv2.INTER_AREA)*2 for x in f]
    return [x.astype(np.float16) for x in f],sh
def stack(fs,N):
    X=np.zeros((len(fs),N,N),np.float32)
    for i,f in enumerate(fs): X[i,:f.shape[0],:f.shape[1]]=f
    return torch.fft.rfft2(torch.from_numpy(X).to(dev))
def stage1(P,I,J,pool,say=True):
    """best shift for every listed pair. small pairs at 2 px/mm, large ones at 1 px/mm"""
    sz=np.array([max(p['mask'].shape)/2 for p in P]); need=sz[I]+sz[J]*1.08+24; best=np.full(len(I),-9.,np.float32); Tr=np.zeros((len(I),3),np.float32); t=time.time()
    for N,s,sel in SIZES(need):
        w=np.flatnonzero(sel)
        if not len(w): continue
        us=np.unique(np.r_[I[w],J[w]]); C=240 if N==256 else 100; Q=256 if N==256 else 64
        base={u:f for u,f in zip(us,pool.map(fld,[(P[u]['mask'],P[u]['ink'],0,s) for u in us],16))}; pos={u:i for i,u in enumerate(us)}; bl=np.array([pos[x]//C for x in I[w]])*100000+np.array([pos[x]//C for x in J[w]]); o=np.argsort(bl,kind='stable'); w=w[o]; bl=bl[o]; cut=np.r_[0,np.flatnonzero(np.diff(bl))+1,len(w)]
        for d in TURNS:
            fb=base if d==0 else {u:f for u,f in zip(us,pool.map(fld,[(P[u]['mask'],P[u]['ink'],d,s) for u in us],16))}; last=None
            for a,b in zip(cut[:-1],cut[1:]):
                A0,B0=divmod(int(bl[a]),100000); v=w[a:b]
                ua,ia=np.unique(I[v],return_inverse=True); ub,ib=np.unique(J[v],return_inverse=True)
                FA=[stack([base[u][0][c] for u in ua],N) for c in range(5)]; FB=[stack([fb[u][0][c] for u in ub],N) for c in range(5)]
                for q in range(0,len(v),Q):
                    i=torch.from_numpy(ia[q:q+Q]).to(dev); j=torch.from_numpy(ib[q:q+Q]).to(dev); A=[x[i].conj() for x in FA]; B=[x[j] for x in FB]
                    S=.5*(A[0]*B[1]+A[1]*B[0])-M.LAM*A[2]*B[2]+M.MU*.5*(A[3]*B[4]+A[4]*B[3]); x,k=torch.fft.irfft2(S,s=(N,N)).flatten(1).max(1); x=(x/M.R*(s if s==2 else 1)).cpu().numpy(); k=k.cpu().numpy(); dy,dx=k//N,k%N; dy=np.where(dy>N//2,dy-N,dy)*s; dx=np.where(dx>N//2,dx-N,dx)*s
                    z=v[q:q+Q]; u=x>best[z]; sh=np.array([fb[y][1] for y in J[z[u]]]).reshape(-1,2)/2; best[z[u]]=x[u]; Tr[z[u]]=np.stack([np.full(u.sum(),d),(-dx[u]+sh[:,1])*2-10,(-dy[u]+sh[:,0])*2-10],1)
                del FA,FB
            if say: print('  size',N,s,len(w),'pairs turn',d,round(time.time()-t),'s',flush=True)
    return best,Tr
def job(a):
    A,c=a; PA=F.prep(*A,0.); out=[]
    for n,B,d,tx,ty,s1 in c:
        try:
            B2,dd,x,y,v=F.settle(PA,*B,d,tx,ty); f=F.measure(PA,B2,x,y)
        except Exception as e: continue
        if f: f['s1']=s1; out.append((n,dd,x,y,f))
    return out
def close(P,I,J,best,Tr,pool):
    by=collections.defaultdict(list); g=lambda p:(p['mask'],p['ink'].astype(np.float32)/255)
    for n,(i,j) in enumerate(zip(I,J)): by[i].append(n)
    L=[(i,by[i][q:q+12]) for i in by for q in range(0,len(by[i]),12)]
    return [r for l in pool.imap_unordered(job,((g(P[i]),[(n,g(P[J[n]]),*Tr[n],best[n]) for n in c]) for i,c in L),1) for r in l]
def listed(P,top):
    """pairs of pieces whose signatures are in each other's closest TOP by handwriting"""
    H=pickle.load(open(D+'hand.pkl','rb')); ks,V=H['keys'],H['M']; S=V@V.T; np.fill_diagonal(S,-9); R=np.argsort(np.argsort(-S,1),1); ix={k:i for i,k in enumerate(ks)}; q=[[ix[s] for s in sigs(p) if s in ix] for p in P]; by=collections.defaultdict(list)
    for a,l in enumerate(q):
        for s in l: by[s].append(a)
    out={}
    for s,t in zip(*np.nonzero(np.minimum(R,R.T)<top)):
        if s<t:
            for a in by[s]:
                for b in by[t]:
                    if P[a]['file']!=P[b]['file'] and a!=b: out[min(a,b),max(a,b)]=(float(S[s,t]),int(min(R[s,t],R[t,s])))
    return out
def decoys(P,n):
    """same sizes of pieces, but handwriting far apart (place 1500 or worse both ways): nearly no true joins in here"""
    H=pickle.load(open(D+'hand.pkl','rb')); ks,V=H['keys'],H['M']; S=V@V.T; np.fill_diagonal(S,-9); R=np.argsort(np.argsort(-S,1),1); ix={k:i for i,k in enumerate(ks)}; q=[ix.get(min(sigs(p)),-1) for p in P]; rng=np.random.default_rng(5); out={}
    while len(out)<n:
        a,b=sorted(rng.integers(0,len(P),2)); s,t=q[a],q[b]
        if a!=b and s>=0 and t>=0 and s!=t and P[a]['file']!=P[b]['file'] and min(R[s,t],R[t,s])>1500: out[int(a),int(b)]=(float(S[s,t]),int(min(R[s,t],R[t,s])))
    return out
def known(P): return [(a,b) for a in range(len(P)) for b in range(a+1,len(P)) if P[a]['file']!=P[b]['file'] and not sigs(P[a])&sigs(P[b]) and same(P[a],P[b])]
if __name__=='__main__':
    side,what=int(sys.argv[1]),sys.argv[2]; P=pickle.load(open(D+f'side{side}.pkl','rb')); P=[p for p in P if p['inkf']>.01 and min(p['mask'].shape)>36]; P.sort(key=lambda p:max(p['mask'].shape)); print(len(P),'pieces',flush=True); t=time.time(); K=known(P); hs={}
    if what=='all': hs=listed(P,int(sys.argv[3]))
    if what=='decoy': hs=decoys(P,int(sys.argv[3])); K=[]
    L=sorted(set(hs)|set(K)); I,J=np.array(L).T; print(len(L),'pairs to try,',len(K),'of them known',flush=True)
    with mp.get_context('spawn').Pool(8) as pool:
        best,Tr=stage1(P,I,J,pool); keep=np.arange(len(L))
        if what!='known':                                                                               # per fragment: the 30 best by score and the 15 best for their size; known ones always
            per=np.array([sum(p['mask'].shape)/4 for p in P]); z=best/np.sqrt(np.minimum(per[I],per[J])); by=collections.defaultdict(list); k=set()
            for n,(i,j) in enumerate(L): by[i].append(n); by[j].append(n)
            for l in by.values(): l=np.array(l); k|=set(l[np.argsort(-best[l])[:30]])|set(l[np.argsort(-z[l])[:15]])
            kn=set(K); k|={n for n,x in enumerate(L) if x in kn}; keep=np.array(sorted(k))
        print(len(keep),'for a close look',round(time.time()-t),'s',flush=True); res=close(P,I[keep],J[keep],best[keep],Tr[keep],pool)
    mdl=pickle.load(open(D+'model.pkl','rb')); X=np.array([[r[4][k] for k in KEYS] for r in res]); s=mdl.predict_proba(X)[:,1]; kn=set(K); out=[]
    for r,v in zip(res,s):
        i,j=L[keep[r[0]]]; out.append(dict(i=i,j=j,a=P[i]['sig']+P[i]['sub'],b=P[j]['sig']+P[j]['sub'],turn=r[1],x=r[2],y=r[3],p=float(v),f=r[4],known=(i,j) in kn,hand=hs.get((i,j))))
    out.sort(key=lambda o:-o['p']); pickle.dump(dict(P=P,out=out),open(D+f'join_{what}{side}.pkl','wb')); print('done',round(time.time()-t),'s',len(out),'measured;',[(th,int((s>th).sum())) for th in (.5,.8,.9,.95,.98)])
    for n,o in enumerate(out[:25]): print(n,o['a'],o['b'],round(o['p'],3),'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2),'known' if o['known'] else '',o['hand'])
