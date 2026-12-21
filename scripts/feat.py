"""every photo -> fragments at 2 px/mm with everything the matcher needs, saved to data/feat.pkl"""
import cv2,numpy as np,re,pickle,glob,pathlib,sys,multiprocessing as mp
import seg, warnings; from scipy import ndimage as nd; warnings.filterwarnings('ignore')
D=seg.D; R=4.0
def name(f):
    s=pathlib.Path(f).stem.lower(); m=re.match(r'((?:u\d{4})(?:u\d{4})*)(.*)',s)
    if not m: return None
    rest=m[2]
    if 'detail' in rest or 'deckblatt' in rest or 'farb' in rest: return None
    side=1 if re.search('seite1|recto',rest) else 2 if re.search('seite2|verso',rest) else 0
    return m[1],re.sub(r'seite\d|recto|verso','',rest),side
def lines(ink,c):
    """direction of the writing (degrees from vertical), distance between lines (mm), where the lines sit, how sure"""
    h,w=ink.shape; best=(0,0,0,0); S=ink.astype(np.float32); M=c.astype(np.float32); n=int(np.hypot(h,w))+4
    for base in (0,90):
        for d in range(-14,15,2):
            A=cv2.getRotationMatrix2D((w/2,h/2),base+d,1); A[:,2]+=[n/2-w/2,n/2-h/2]; a=cv2.warpAffine(S,A,(n,n)).sum(0); b=cv2.warpAffine(M,A,(n,n)).sum(0); ok=b>8*R/2
            if ok.sum()<14*R: continue
            p=np.where(ok,a/np.maximum(b,1),0); p=p[ok]; p=p-nd.gaussian_filter1d(p,12*R,mode='nearest'); p=nd.gaussian_filter1d(p,.4*R); v=p.std()
            if v<.02: continue
            F=np.abs(np.fft.rfft(p*np.hanning(len(p)),2048))**2; f=np.fft.rfftfreq(2048); k=(f>1/(24*R))&(f<1/(4*R)); i=np.flatnonzero(k)[np.argmax(F[k])]; con=F[max(0,i-2048//len(p)):i+2048//len(p)+1].sum()/F.sum()
            if v*con>best[3]: best=(base+d,1/f[i]/R,con,v*con)
    return best
def one(f):
    nm=name(f)
    if not nm: return []
    try: r=seg.pieces(f,50)
    except Exception as e: return [('ERR',f,str(e))]
    if r is None or not r['scale'] or r['conf']<.3: return [('NOSCALE',f,0 if r is None else r['conf'])]
    out=[]; s=R/r['scale']
    for k,p in enumerate(r['pieces']):
        x,y,w,h=p['box']
        if p['label'] or (p['rect']>.86 and p['near'] and p['area']<900) or p['area']>40000: continue
        if p['near'] and p['area']>.0 and min(w,h)/r['scale']<9: continue
        im=r['im'][y:y+h,x:x+w]; sz=(max(4,round(w*s)),max(4,round(h*s))); q=cv2.resize(im,sz,interpolation=cv2.INTER_AREA); c=cv2.resize(p['mask'].astype(np.float32),sz,interpolation=cv2.INTER_AREA)>.5
        if c.sum()<150*R*R or max(sz)>=480: continue
        lab=cv2.cvtColor(q,cv2.COLOR_BGR2LAB).astype(np.float32); L=lab[...,0]; med=np.median(L[c]); ink=np.clip((med-28-L)/25,0,1)*c; pap=c&(ink<.05)
        col=np.median(lab[pap],0) if pap.sum()>30 else np.median(lab[c],0); d=lines(ink,c)
        out.append(dict(sig=nm[0],sub=nm[1],side=nm[2],k=k,file=pathlib.Path(f).name,box=p['box'],scale=r['scale'],conf=r['conf'],mask=c,ink=(ink*255).astype(np.uint8),col=col,area=float(c.sum()/R/R),inkf=float(ink.sum()/c.sum()),ang=d[0],pitch=d[1],lconf=d[2],lstr=d[3],con=p['con'],near=p['near'],rect=p['rect']))
    return out
if __name__=='__main__':
    fs=sorted(glob.glob(str(D/'img/*.jpg')))
    with mp.Pool(8) as P: res=[x for l in P.imap(one,fs,16) for x in l]
    bad=[x for x in res if isinstance(x,tuple)]; P=[x for x in res if isinstance(x,dict)]; pickle.dump(P,open(D/'feat.pkl','wb')); import collections
    print(len(fs),'photos',len(P),'fragments',collections.Counter(b[0] for b in bad),'signatures',len({p['sig'] for p in P})); print('pitch mm',np.percentile([p['pitch'] for p in P if p['lconf']>.4],[5,25,50,75,95]).round(1),'angles',collections.Counter(int(p['ang']//90*90) for p in P)); print('area',np.percentile([p['area'] for p in P],[5,25,50,75,95]).round())
