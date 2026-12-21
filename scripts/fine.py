"""second look at a proposed join, at 4 px/mm: settle the fit, then measure it"""
import numpy as np,cv2
from scipy import ndimage as nd
from match import turn,E3
R=4.0
def prep(mask,ink,d=0.):
    p=6; m=np.pad(mask.astype(np.uint8),p); k=np.pad(ink.astype(np.float32),p)
    if abs(d)>.1: m=(turn(m.astype(np.float32),d)>.5).astype(np.uint8); k=turn(k,d)
    cn,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=max(cn,key=len)[:,0].astype(np.float32); n=len(c); r=int(5*R); q=c[(np.arange(n)[:,None]+np.arange(-r,r+1,2))%n]; q=q-q.mean(1,keepdims=True); C=np.einsum('nki,nkj->nij',q,q)/q.shape[1]; w,v=np.linalg.eigh(C); dv=np.sqrt(w[:,0].clip(0))/R
    s=nd.gaussian_filter1d(c,2*R/2,axis=0,mode='wrap'); t=np.roll(s,-2,0)-np.roll(s,2,0); t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-6); nm=np.stack([t[:,1],-t[:,0]],1)
    a=cv2.contourArea(c.astype(np.float32),True); nm=nm if a>0 else -nm                          # outward
    I=[nd.map_coordinates(k,(c[:,1]-nm[:,1]*o,c[:,0]-nm[:,0]*o),order=1) for o in (2,3,4,5)]; i=np.max(I,0); i=nd.gaussian_filter1d(i,.35*R,mode='wrap')
    sd=cv2.distanceTransform((m==0).astype(np.uint8),cv2.DIST_L2,5)-cv2.distanceTransform(m,cv2.DIST_L2,5)   # signed distance: + outside
    return dict(m=m,c=c,n=nm,dev=dv,ink=i,sd=sd,raw=k)
def samp(F,x,y,fill):
    h,w=F.shape; xi=np.round(x).astype(int); yi=np.round(y).astype(int); ok=(xi>=0)&(yi>=0)&(xi<w)&(yi<h); o=np.full(x.shape,fill,np.float32); o[ok]=F[yi[ok],xi[ok]]; return o
def gaps(A,B,tx,ty):                                                                              # distance of A's outline from B's, seen in B
    return samp(B['sd'],A['c'][:,0]-tx,A['c'][:,1]-ty,99.)
def merit(A,B,tx,ty):
    g=gaps(A,B,tx,ty)/R; w=np.clip(A['dev']/.5,.15,1); return float((w*np.exp(-np.square((g-.15)/.55))).sum()-1.2*np.clip(-g-.5,0,2).sum())/R
def settle(A,bm,bk,d,tx,ty):
    """small turns and shifts; B turns about its centre"""
    best=(-1e9,); cache={}
    for dd in (-2,-1,0,1,2):
        B=prep(bm,bk,d+dd); cache[dd]=B; ox,oy=tx-B['m'].shape[1]/2,ty-B['m'].shape[0]/2
        for X in range(-6,7,2):
            for Y in range(-6,7,2):
                v=merit(A,B,ox+X,oy+Y)
                if v>best[0]: best=(v,dd,ox+X,oy+Y)
    v,dd,x,y=best; B=cache[dd]
    for X in (-1,0,1):
        for Y in (-1,0,1):
            u=merit(A,B,best[2]+X,best[3]+Y)
            if u>v: v,x,y=u,best[2]+X,best[3]+Y
    return B,d+dd,x,y,v
def measure(A,B,x,y):
    g=gaps(A,B,x,y)/R; on=(g<1.1)&(g>-1.2); n=len(g); run=nd.binary_closing(np.r_[on,on,on],np.ones(int(2*R)))[n:2*n]; l,k=nd.label(run)
    if k and run[0] and run[-1] and k>1: l[l==k]=1
    if not k: return None
    sz=np.bincount(l)[1:]; j=1+int(np.argmax(sz)); s=(l==j)&on; L=s.sum()/R
    if L<6: return None
    bx,by=B['c'][:,0]+x,B['c'][:,1]+y; P=A['c'][s]; D=(P[:,None,0]-bx[None])**2+(P[:,None,1]-by[None])**2; nn=D.argmin(1); opp=-(A['n'][s]*B['n'][nn]).sum(1); ia,ib=A['ink'][s],B['ink'][nn]
    both=np.minimum(ia,ib).sum(); one=np.abs(ia-ib).sum(); r=np.corrcoef(ia,ib)[0,1] if ia.std()>.03 and ib.std()>.03 else 0.; st=nd.label(ia>.35)[1]; 
    # how often would ink match this well if one side slid along?  (own control)
    c=[np.corrcoef(ia,np.roll(ib,q))[0,1] for q in range(int(2.5*R),len(ia)-int(2.5*R),3)] if ia.std()>.03 and ib.std()>.03 and len(ia)>6*R else [0]
    ov=float(((samp(B['sd'],*np.meshgrid(np.arange(A['m'].shape[1])-x,np.arange(A['m'].shape[0])-y),99.)<-1.5)&(A['sd']<-1.5)).sum())/R/R
    q=P-P.mean(0); w=np.linalg.eigvalsh(q.T@q/len(q)); chord=np.linalg.norm(P.max(0)-P.min(0))/R
    return dict(L=L,Lall=on.sum()/R,Lw=float((np.clip(A['dev'][s]/.5,0,1)).sum()/R),gap=float(g[s].mean()),gsd=float(g[s].std()),opp=float(opp.mean()),per=L/min(n,len(B['c']))*R,ov=ov,inkr=float(r),inkz=float((r-np.mean(c))/(np.std(c)+.12)),inkboth=float(both/R),inkone=float(one/R),strokes=int(st),bend=float(np.sqrt(max(w[0],0))/R),chord=chord,merit=merit(A,B,x,y))
