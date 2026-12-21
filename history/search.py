"""every fragment against every other one on the same side. python search.py SIDE"""
import numpy as np,cv2,pickle,torch,sys,time,multiprocessing as mp,warnings,heapq; warnings.filterwarnings('ignore')
import match as M, fine as F; from train import half,KEYS
side=int(sys.argv[1]); TOP=40; M.TURNS=(0,-4,4)
def allowed(P):
    c=np.array([p['col'] for p in P]); n=len(P); dE=np.sqrt(((c[:,None]-c[None])**2*np.array([.35,1,1])).sum(2)); ok=dE<13
    pit=np.array([p['pitch'] if p['lconf']>.45 and p['lstr']>.02 else np.nan for p in P]); r=np.abs(np.log(pit[:,None]/pit[None])); ok&=~(r>.22)           # both surely ruled, at different distances
    cl=np.array([0 if abs(p['ang'])<45 else 1 for p in P]); sure=~np.isnan(pit); ok&=~((cl[:,None]!=cl[None])&sure[:,None]&sure[None])
    f=np.array([p['file'] for p in P]); s=np.array([p['sig'] for p in P]); ok&=(f[:,None]!=f[None]); return np.triu(ok,1)
def job(a):
    A,c=a; PA=F.prep(*A,0.); out=[]
    for i,j,B,d,tx,ty,s1 in c:
        B2,dd,x,yy,v=F.settle(PA,*B,d,tx,ty); f=F.measure(PA,B2,x,yy)
        if f: f['s1']=s1; out.append((i,j,dd,x,yy,B2['m'].shape,f))
    return out
def main():
    P=[p for p in pickle.load(open('../data/clean.pkl','rb')) if p['side']==side and p['area']>180 and max(p['mask'].shape)<480 and p['inkf']>.015 and p['rect']<.97]; import gc; gc.collect(); P.sort(key=lambda p:max(p['mask'].shape)); n=len(P); ok=allowed(P); print(n,'fragments',ok.sum(),'pairs to try of',n*(n-1)//2,flush=True)
    H=[half(p['mask'],p['ink'].astype(np.float32)/255) for p in P]; sz=np.array([max(h[0].shape) for h in H]); best=np.full((n,n),-9.,np.float32); Tr=np.zeros((n,n,3),np.float32); t=time.time(); C=300
    with mp.get_context('spawn').Pool(8) as pool:
        base=pool.starmap(M.fields,[(m,k,0) for m,k in H],32)
        for d in (0,-4,4):
            fb=base if d==0 else pool.starmap(M.fields,[(m,k,d) for m,k in H],32)
            for a in range(0,n,C):
                for b in range(a,n,C):
                    I,J=np.nonzero(ok[a:a+C,b:b+C])
                    if not len(I): continue
                    big=sz[min(a+C,n)-1]+sz[min(b+C,n)-1]*1.1>262; N=256; Q=256; sc=2 if big else 1
                    pool2=(lambda f:cv2.resize(np.pad(f,((0,f.shape[0]%2),(0,f.shape[1]%2))),((f.shape[1]+1)//2,(f.shape[0]+1)//2),interpolation=cv2.INTER_AREA)*2) if big else (lambda f:f)
                    FA=[M.stack([pool2(f) for f in x],N) for x in zip(*base[a:a+C])]; FB=[M.stack([pool2(f) for f in x],N) for x in zip(*fb[b:b+C])]
                    for q in range(0,len(I),Q):
                        i=torch.from_numpy(I[q:q+Q]).to(M.dev); j=torch.from_numpy(J[q:q+Q]).to(M.dev); A=[x[i].conj() for x in FA]; B=[x[j] for x in FB]
                        S=.5*(A[0]*B[1]+A[1]*B[0])-M.LAM*A[2]*B[2]+M.MU*.5*(A[3]*B[4]+A[4]*B[3]); v,k=torch.fft.irfft2(S,s=(N,N)).flatten(1).max(1); v=(v/M.R).cpu().numpy(); k=k.cpu().numpy(); dy,dx=k//N,k%N; dy=np.where(dy>N//2,dy-N,dy)*sc; dx=np.where(dx>N//2,dx-N,dx)*sc
                        ii,jj=a+I[q:q+Q],b+J[q:q+Q]; u=v>best[ii,jj]; sh=np.array([fb[z][0].shape for z in jj[u]]).reshape(-1,2)/2; best[ii[u],jj[u]]=v[u]; Tr[ii[u],jj[u]]=np.stack([np.full(u.sum(),d),(-dx[u]+sh[:,1])*2-10,(-dy[u]+sh[:,0])*2-10],1)
                    del FA,FB
                if d==M.TURNS[0] and a%1200==0: print('  row',a,round(time.time()-t),'s',flush=True)
            print('turn',d,round(time.time()-t),'s',flush=True)
        sym=np.maximum(best,best.T); per=np.array([p['mask'].shape[0]+p['mask'].shape[1] for p in P])/4.; keep=set()
        for i in range(n):
            for j in np.argsort(-sym[i])[:TOP]:
                if sym[i,j]>7: keep.add((min(i,j),max(i,j)))
            z=sym[i]/np.sqrt(np.minimum(per,per[i])); 
            for j in np.argsort(-z)[:TOP//2]:
                if sym[i,j]>7: keep.add((min(i,j),max(i,j)))
        from truth import same,sigs
        for i in range(n):                                                                          # always look closely at the experts' own pairs, to know how we do on them
            for j in range(i+1,n):
                if best[i,j]>-5 and not sigs(P[i])&sigs(P[j]) and same(P[i],P[j]): keep.add((i,j))
        print(len(keep),'for a close look',flush=True); by={}; g=lambda p:(p['mask'],p['ink'].astype(np.float32)/255)
        for i,j in keep: by.setdefault(i,[]).append((i,j,g(P[j]),*Tr[i,j],best[i,j]))
        res=[r for l in pool.imap_unordered(job,[(g(P[i]),c) for i,c in by.items()],2) for r in l]
    mdl=pickle.load(open('../data/model.pkl','rb')); X=np.array([[r[6][k] for k in KEYS] for r in res]); s=mdl.predict_proba(X)[:,1]; out=[dict(i=r[0],j=r[1],a=P[r[0]]['sig']+P[r[0]]['sub'],b=P[r[1]]['sig']+P[r[1]]['sub'],turn=r[2],x=r[3],y=r[4],p=float(v),f=r[6]) for r,v in zip(res,s)]; out.sort(key=lambda o:-o['p'])
    pickle.dump(dict(P=P,out=out),open(f'../data/found{side}.pkl','wb')); print('done',round(time.time()-t),'s;',[(th,int((s>th).sum())) for th in (.5,.8,.9,.95,.98)])
if __name__=='__main__': main()
