"""paper ribbing (laid lines) of a fragment photo: density in lines per cm, direction, strength. independent of edges, ink and text.
ribs.py named   -> the pieces of Golden Light manuscript B 9, U 2116, and rivals
ribs.py sample N -> N random pieces of the archive (population), result in ../data/ribs_sample.pkl"""
import numpy as np,cv2,sys,pickle,re
from scipy import ndimage as nd
import laid
D='../data/'
def nblur(a,ok,s): return nd.gaussian_filter(np.where(ok,a,0),s)/np.maximum(nd.gaussian_filter(ok.astype(np.float32),s),1e-3)
def measure(g,m,sc,far=.5,tilts=np.arange(-6,6.01,.25),lo=2.5,hi=10.):
    paper=np.median(g[m]); ink0=(g<.6*paper)|~m; bad=nd.binary_dilation(ink0,iterations=max(1,int(round(far*sc)))); ok=~bad
    if ok.sum()<4000: return None
    bp=nblur(g,ok,.15*sc)-nblur(g,ok,1.2*sc); bp[bad]=0; out={}
    for ax in ('y','x'):
        R=laid.peaks(bp,ok,sc,ax,lo=lo,hi=hi,tilts=tilts); b=max(R,key=lambda r:r[0]); P,f,bg=b[3:]; r=P/bg; sel=np.flatnonzero((f>=lo)&(f<=hi)); top=sel[np.argsort(-r[sel])][:80]; pk=[]
        for i in top:
            if all(abs(f[i]-q)>.3 for q,_ in pk): pk.append((float(f[i]),float(r[i])))
            if len(pk)>=4: break
        jp=[sc*10/8,sc*10/16]; out[ax]=dict(f=b[1],tilt=b[2],ratio=b[0],peaks=pk,jpeg=any(abs(b[1]-q)/q<.035 for q in jp) and abs(b[2])<.6,bytilt=[(x[2],x[0],x[1]) for x in R])
    out['paper_cm2']=float(ok.sum()/sc**2/100); return out
def of_piece(p,**k):
    im=cv2.imread(D+'img/'+p['file']); x,y,w,h=[int(v) for v in p['box']]; c=im[y:y+h,x:x+w]; m=cv2.resize(p['mask'].astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
    return measure(cv2.cvtColor(c,cv2.COLOR_BGR2GRAY).astype(np.float32),m,float(p['scale']),**k)
def rough_mask(im):
    """for photos without a cut-out: paper = not the backdrop (taken from the image border), biggest blobs"""
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32); b=np.r_[lab[:6].reshape(-1,3),lab[-6:].reshape(-1,3),lab[:,:6].reshape(-1,3),lab[:,-6:].reshape(-1,3)]; bg=np.median(b,0); d=np.linalg.norm(lab-bg,axis=2); m=d>18; m=nd.binary_opening(m,iterations=2); lb,n=nd.label(m); 
    if n==0: return m
    sz=nd.sum(m,lb,range(1,n+1)); keep=[i+1 for i,s in enumerate(sz) if s>.05*sz.max()]; return nd.binary_fill_holes(np.isin(lb,keep))&m
def show(tag,r):
    if r is None: print(f'{tag:34s} too little blank paper'); return
    h,v=r['y'],r['x']; print(f"{tag:34s} paper {r['paper_cm2']:5.1f} cm2 | horizontal ribs {h['f']:5.2f}/cm tilt {h['tilt']:+5.2f} strength {h['ratio']:5.1f}{' JPEG?' if h['jpeg'] else ''} (next: {', '.join('%.2f:%.0f'%p for p in h['peaks'][1:3])}) | vertical ribs {v['f']:5.2f}/cm tilt {v['tilt']:+5.2f} strength {v['ratio']:5.1f}{' JPEG?' if v['jpeg'] else ''}")
def one(a):
    try: return a[0],of_piece(a[1],tilts=np.arange(-6,6.01,.5))
    except Exception as e: return a[0],None
if __name__=='__main__':
    if sys.argv[1]=='named':
        want={'u2116':'candidate left piece','u1547':'B 9','u1449':'B 9','u1998':'B 9','u1448':'B 9 (book IV)','u1962':'B 12 (rival)','u0874':'B 4','u3052':'B 4','u3053':'B 4'}
        for side in (1,2):
            P=pickle.load(open(D+f'side{side}.pkl','rb')); P=P['P'] if isinstance(P,dict) else P
            for p in P:
                if p['sig'] in want and p['mask'].sum()>0: show(f"{p['sig']}{p['sub']} side {side} [{want[p['sig']]}] {float(p['scale']):.2f}px/mm",of_piece(p))
            del P
        for side in (1,2):
            im=cv2.imread(D+f'img_mainz/mainz1011_seite{side}.jpg'); m=rough_mask(im); show(f'Mainz 1011 side {side} [B 9] 5.31px/mm',measure(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),m,5.313))
    else:
        from multiprocessing import Pool
        n=int(sys.argv[2]); rng=np.random.default_rng(7); P=pickle.load(open(D+'side1.pkl','rb')); P=P['P'] if isinstance(P,dict) else P
        big=[p for p in P if p['mask'].mean()*int(p['box'][2])*int(p['box'][3])/float(p['scale'])**2>1500]; print(len(P),'pieces,',len(big),'over 15 cm2',flush=True)
        pick=[big[i] for i in rng.choice(len(big),min(n,len(big)),replace=False)]; jobs=[((p['sig'],p['sub'],p['file'],float(p['scale'])),dict(file=p['file'],box=p['box'],mask=p['mask'],scale=p['scale'])) for p in pick]; del P,big
        with Pool(6) as pool: res=pool.map(one,jobs,chunksize=4)
        pickle.dump(res,open(D+'ribs_sample.pkl','wb')); print('done',len(res),flush=True)
