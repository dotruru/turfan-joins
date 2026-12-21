"""throw out rulers, labels, frame slivers and bare sheets. writes data/clean.pkl"""
import numpy as np,cv2,pickle,sys,multiprocessing as mp,warnings; warnings.filterwarnings('ignore')
D='../data/'
def judge(p):
    m=np.pad(p['mask'].astype(np.uint8),2); cn,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cc=max(cn,key=len); c=cc[:,0].astype(float); n=len(c); r=20
    q=c[(np.arange(n)[:,None]+np.arange(-r,r+1,2))%n]; q=q-q.mean(1,keepdims=True); C=np.einsum('nki,nkj->nij',q,q)/q.shape[1]; dv=np.sqrt(np.linalg.eigvalsh(C)[:,0].clip(0))/4; straight=float((dv<.16).mean())
    (_, (a,b),_)=cv2.minAreaRect(cc); asp=max(a,b)/max(1,min(a,b)); sol=cv2.contourArea(cc)/max(1,cv2.contourArea(cv2.convexHull(cc))); fill=float(m.sum()/max(1,a*b))
    im=cv2.imread(D+'img/'+p['file']); H,W=im.shape[:2]; x,y,w,h=p['box']; border=(x<=3)+(y<=3)+(x+w>=W-3)+(y+h>=H-3); crop=cv2.cvtColor(im[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY).astype(float); comb=0.
    for G in (crop,crop.T):                                                                        # millimetre ticks: a sharp peak at exactly the photo's own scale
        if G.shape[1]<20*p['scale']: continue
        for a0 in range(0,max(1,G.shape[0]-4),4):
            s=G[a0:a0+4].mean(0); s=np.clip(s-cv2.blur(s[None],(41,1))[0],-40,40)
            if s.std()<2: continue
            F=np.abs(np.fft.rfft(s*np.hanning(len(s)),8*len(s)))**2; i=round(8*len(s)/p['scale']); k=max(4,int(.03*i)); comb=max(comb,float(F[max(0,i-k):i+k+1].sum()/F.sum()))
    lab=cv2.cvtColor(im[y:y+h,x:x+w],cv2.COLOR_BGR2LAB); return dict(straight=straight,asp=asp,sol=sol,fill=fill,border=int(border),comb=comb)
def bad(p):
    if p['comb']>.35: return 'ruler'
    if p['border']>=1 and (p['asp']>2.6 or p['straight']>.35): return 'border'
    if p['asp']>5: return 'sliver'
    if p['fill']>.84 and p['straight']>.22 and p['area']<2600: return 'label'
    if p['near'] and p['fill']>.8 and p['area']<1500: return 'label'
    if p['near'] and p['straight']>.6: return 'label'
    if p['con']<6: return 'patch'
    if p['near'] and (p['area']<700 or p['straight']>.14): return 'label'
    if p['border']>=2: return 'border'
    return ''
if __name__=='__main__':
    P=pickle.load(open(D+'feat.pkl','rb'))
    with mp.Pool(9) as pool: J=pool.map(judge,P,64)
    for p,j in zip(P,J): p.update(j)
    import collections; print(collections.Counter(bad(p) for p in P)); pickle.dump([p for p in P if not bad(p)],open(D+'clean.pkl','wb'))
    from view import cut
    rng=np.random.default_rng(int(sys.argv[1])); 
    for nm,L in (('keep',[p for p in P if not bad(p)]),('drop',[p for p in P if bad(p)])):
        Z=np.full((8*190,12*160,3),255,np.uint8)
        for n,i in enumerate(rng.choice(len(L),96,replace=False)):
            q,m=cut(L[i]); q[~m]=255; s=min(150/max(q.shape[:2]),1); q=cv2.resize(q,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y,x=(n//12)*190,(n%12)*160; Z[y:y+q.shape[0],x:x+q.shape[1]]=q; cv2.putText(Z,(bad(L[i]) or '')+f" c{L[i]['comb']:.2f} s{L[i]['straight']:.2f} f{L[i]['fill']:.2f}",(x,y+170),0,.33,(160,0,0),1)
        import os; os.makedirs('../out/t/',exist_ok=True); cv2.imwrite(f'../out/t/{nm}.jpg',Z)
