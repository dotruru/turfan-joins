"""slide every torn edge along every other one. outline contact - overlap + do the pen strokes carry on across the tear. all shifts at once (FFT on the GPU), small turns allowed."""
import numpy as np,cv2,torch,pickle,math
from scipy import ndimage as nd
R=2.0; dev='mps' if torch.backends.mps.is_available() else 'cpu'; TURNS=(-6,-4,-2,0,2,4,6); LAM,MU,ROU=.6,1.6,.15
def turn(m,d):
    h,w=m.shape
    if abs(d)<.1: return m
    A=cv2.getRotationMatrix2D((w/2,h/2),d,1); c,s=abs(A[0,0]),abs(A[0,1]); W,H=int(h*s+w*c)+3,int(h*c+w*s)+3; A[:,2]+=[W/2-w/2,H/2-h/2]; return cv2.warpAffine(m,A,(W,H),flags=cv2.INTER_LINEAR)
def rough(mask):
    cn,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=max(cn,key=len)[:,0].astype(float); n=len(c); k=int(5*R); W=np.zeros(mask.shape,np.float32)
    i=np.arange(n)[:,None]+np.arange(-k,k+1); q=c[i%n]; q=q-q.mean(1,keepdims=True); C=np.einsum('nki,nkj->nij',q,q)/(2*k+1); dv=np.sqrt(np.linalg.eigvalsh(C)[:,0].clip(0))/R; W[c[:,1].astype(int),c[:,0].astype(int)]=np.clip(dv/.55,ROU,1); return W
E5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); E3=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
def fields(mask,ink,d=0):
    """out band, edge, core, ink carried into the out band, ink at the edge"""
    p=8; m=np.pad(mask.astype(np.uint8),p); e=np.pad(rough(mask),p); k=np.pad(ink.astype(np.float32),p)
    if d: m=(turn(m.astype(np.float32),d)>.5).astype(np.uint8); e=turn(e,d); k=turn(k,d)
    ring=(m>0)&(cv2.erode(m,E5)==0); near=nd.distance_transform_edt(~ring,return_indices=True,return_distances=False); kb=cv2.blur(k*ring,(3,3))/np.maximum(cv2.blur(ring.astype(np.float32),(3,3)),.05)   # ink just inside the edge
    mu=float(kb[ring].mean()) if ring.any() else 0; z=kb-mu; band=(cv2.dilate(m,E5)>0)&(m==0); ed=(e>0).astype(np.float32)*np.minimum(1,e*1.6)
    return cv2.dilate(e,E5)*(m==0),ed,cv2.erode(m,E3).astype(np.float32),np.where(band,z[near[0],near[1]],0).astype(np.float32),np.where(e>.02,z,0).astype(np.float32)
def stack(fs,N):
    X=np.zeros((len(fs),N,N),np.float32)
    for i,f in enumerate(fs): X[i,:f.shape[0],:f.shape[1]]=f
    return torch.fft.rfft2(torch.from_numpy(X).to(dev))
def score(A,B,N):
    a=[x[:,None].conj() for x in A]; b=[x[None] for x in B]; S=.5*(a[0]*b[1]+a[1]*b[0])-LAM*a[2]*b[2]+MU*.5*(a[3]*b[4]+a[4]*b[3])
    s=torch.fft.irfft2(S,s=(N,N)).flatten(2); v,i=s.max(2); return v/R,i
def tear(m,k,rng):
    h,w=m.shape; v=rng.random()<.5; L=h if v else w; z=nd.gaussian_filter1d(rng.normal(size=L+40),3)[20:-20]*6+nd.gaussian_filter1d(rng.normal(size=L+80),12)[40:-40]*16+(w if v else h)*rng.uniform(.35,.65)
    y,x=np.mgrid[:h,:w]; D=(x-z[:,None]) if v else (y-z[None]); gap=rng.uniform(0,.5)*R; out=[]
    for q in (m*(D>gap),m*(D<-gap)):
        l,n=nd.label(q)
        if not n: return None
        q=l==1+np.argmax(nd.sum(q,l,range(1,n+1))); ys,xs=np.nonzero(q); s=(slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1)); out.append((q[s],k[s]*q[s]))
        if q.sum()<110*R*R: return None
    return out
def selftest(P,n=150,pool=1500,seed=0,tag=''):
    rng=np.random.default_rng(seed); A=[];B=[]
    for p in P[:n]:
        r=tear(p['mask'].astype(np.uint8),p['ink'].astype(np.float32)/255,rng)
        if r is None: continue
        d=rng.uniform(-4,4); A.append(r[0]); B.append((turn(np.pad(r[1][0],3).astype(np.float32),d)>.5,turn(np.pad(r[1][1],3),d)))
    B+=[(p['mask'],p['ink'].astype(np.float32)/255) for p in P[n:n+pool]]; N=256; best=np.full((len(A),len(B)),-9.); fa=[stack(x,N) for x in zip(*[fields(*a) for a in A])]
    for d in TURNS:
        F=[fields(*b,d) for b in B]
        for j in range(0,len(B),64):
            fb=[stack(x,N) for x in zip(*F[j:j+64])]
            for i in range(0,len(A),16): v,_=score([f[i:i+16] for f in fa],fb,N); best[i:i+16,j:j+64]=np.maximum(best[i:i+16,j:j+64],v.cpu().numpy())
    r=np.array([(best[i]>best[i,i]).sum() for i in range(len(A))]); t=np.diag(best); o=np.sort(np.where(np.eye(*best.shape)>0,-9,best),1)[:,-1]
    print(tag,len(A),'among',len(B),'| first',np.mean(r==0).round(2),'top10',np.mean(r<10).round(2),'top50',np.mean(r<50).round(2),'| true',np.percentile(t,[10,50,90]).round(1),'best wrong',np.percentile(o,[10,50,90]).round(1),'| clear of every wrong one:',np.mean(t>o.max()).round(2),flush=True)
if __name__=='__main__':
    import time; P=[p for p in pickle.load(open('../data/feat.pkl','rb')) if 400<p['area']<6000 and max(p['mask'].shape)<120 and p['side']==1 and p['inkf']>.03]; np.random.default_rng(1).shuffle(P); print('usable',len(P),dev)
    for LAM,MU,ROU in ((.6,0,.15),(.6,1.6,.15),(.6,3,.15),(1.2,3,.15),(1.2,3,.4),(1.2,5,.3),(2,5,.3)): t=time.time(); selftest(P,tag=f'lam{LAM} mu{MU} rou{ROU}')
