"""cut every page out again: the network says where the page is, colour gives the exact torn edge, the other side confirms it.
writes data/pages.pkl (same fields as feat.pkl, big pages included) and data/recut.log"""
import cv2,numpy as np,pickle,sys,torch,multiprocessing as mp,collections,pathlib,glob,time,warnings; warnings.filterwarnings('ignore')
import seg,feat,parts; D=parts.D; R=feat.R
def prep(f):
    nm=feat.name(f)
    if not nm: return f,None,'name'
    r=seg.pieces(f,15)
    if r is None or not r['scale'] or r['conf']<.3: return f,None,'noscale'
    cov=np.zeros(r['im'].shape[:2],np.uint8)
    for p in r['pieces']: x,y,w,h=p['box']; cov[y:y+h,x:x+w]|=p['mask']
    return f,dict(nm=nm,scale=r['scale'],conf=r['conf'],cov=np.packbits(cov),shape=cov.shape,small=parts.shrink(r['im'],r['scale'])),''
def finish(a):
    f,d,pr=a; H,W=d['shape']; cov=np.unpackbits(d['cov'])[:H*W].reshape(H,W); sc=d['scale']; im=cv2.imread(f); page,lab=[cv2.resize(p.astype(np.float32)/255,(W,H),interpolation=cv2.INTER_LINEAR) for p in pr]
    k=max(3,2*int(round(.6*sc))+1); near=cv2.dilate((page>.5).astype(np.uint8),np.ones((k,k),np.uint8)); inner=cv2.erode((page>.6).astype(np.uint8),np.ones((k,k),np.uint8)); m=((cov&near)|inner)&(lab<.5).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,int(.5*sc)|1),)*2))
    n,lb,st,_=cv2.connectedComponentsWithStats(m,connectivity=4); out=[]; s=R/sc
    for i in range(1,n):
        x,y,w,h,ar=st[i]
        if ar<150*sc*sc or max(w,h)/sc>420: continue
        x0,y0=max(0,x-2),max(0,y-2); w,h=min(W,x+w+2)-x0,min(H,y+h+2)-y0; x,y=x0,y0; c0=(lb[y:y+h,x:x+w]==i); sure=float(page[y:y+h,x:x+w][c0].mean()); sz=(max(4,round(w*s)),max(4,round(h*s))); q=cv2.resize(im[y:y+h,x:x+w],sz,interpolation=cv2.INTER_AREA); c=cv2.resize(c0.astype(np.float32),sz,interpolation=cv2.INTER_AREA)>.5
        if c.sum()<150*R*R: continue
        L3=cv2.cvtColor(q,cv2.COLOR_BGR2LAB).astype(np.float32); L=L3[...,0]; med=np.median(L[c]); ink=np.clip((med-28-L)/25,0,1)*c; pap=c&(ink<.05); col=np.median(L3[pap],0) if pap.sum()>30 else np.median(L3[c],0); g=feat.lines(ink,c)
        # share of the outline that lies along a label: that part is not a tear
        e=cv2.morphologyEx(c0.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0; lk=cv2.dilate((lab[y:y+h,x:x+w]>.5).astype(np.uint8),np.ones((k,k),np.uint8))>0
        out.append(dict(sig=d['nm'][0],sub=d['nm'][1],side=d['nm'][2],k=i,file=pathlib.Path(f).name,box=(x,y,w,h),scale=sc,conf=d['conf'],mask=c,ink=(ink*255).astype(np.uint8),col=col,area=float(c.sum()/R/R),inkf=float(ink.sum()/c.sum()),ang=g[0],pitch=g[1],lconf=g[2],lstr=g[3],sure=sure,onlabel=float((e&lk).sum()/max(1,e.sum())),size=(W,H)))
    return out
def mirror(P):
    """find each piece on the photo of the other side, flipped. adds 'both' = overlap of the two outlines (0..1) and 'mate'"""
    G=collections.defaultdict(lambda:{1:[],2:[]})
    for i,p in enumerate(P): p['both']=None; p['mate']=None; (G[p['sig'],p['sub']][p['side']].append(i) if p['side'] else None)
    def iou(a,b):
        a=cv2.resize(a.astype(np.float32),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); b=cv2.resize(b[:,::-1].astype(np.float32),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); h,w=a.shape[0]+b.shape[0],a.shape[1]+b.shape[1]; best=0
        for d in (-4,-2,0,2,4):
            H,W=b.shape; A=cv2.getRotationMatrix2D((W/2,H/2),d,1); bb=cv2.warpAffine(b,A,(W,H)); x=np.fft.irfft2(np.fft.rfft2(a,(h,w))*np.conj(np.fft.rfft2(bb,(h,w))),(h,w)).max(); best=max(best,x/(a.sum()+b.sum()-x))
        return float(best)
    for g in G.values():
        if not g[1] or not g[2]: continue
        T=sorted(((iou(P[i]['mask'],P[j]['mask']),i,j) for i in g[1] for j in g[2] if .4<P[i]['area']/P[j]['area']<2.5),reverse=True); u=set()
        for i in g[1]+g[2]: P[i]['both']=0.
        for v,i,j in T:
            if i in u or j in u: continue
            u|={i,j}; P[i]['both']=P[j]['both']=v; P[i]['mate']=j; P[j]['mate']=i
if __name__=='__main__':
    fs=sorted(glob.glob(str(seg.D/'img/*.jpg'))); net=parts.load(); P=[]; why=collections.Counter(); t=time.time()
    with mp.Pool(8) as pool:
        for a in range(0,len(fs),400):
            todo=[]
            for f,d,w in pool.map(prep,fs[a:a+400],8):
                if d is None: why[w]+=1; continue
                q=d.pop('small')
                if q.shape[0]*q.shape[1]>4e6: why['huge']+=1; continue
                pr=parts.look(net,q); todo.append((f,d,[(pr[c]*255).astype(np.uint8) for c in (1,2)]))
            for r in pool.map(finish,todo,8): P+=r; why['photos without a page']+=not r
            if a%2000==0: print(a,len(P),round(time.time()-t),'s',flush=True)
    mirror(P); pickle.dump(P,open(D+'pages.pkl','wb')); print(len(fs),'photos',len(P),'pieces',dict(why)); from truth import G,sigs; pairs={(x,y) for g in G.values() for x in g for y in g if x<y}
    for sd in (1,2,None): h={s for p in P if sd is None or p['side']==sd for s in sigs(p)}; print('side',sd,'signatures',len(h),'known pairs',sum(x in h and y in h for x,y in pairs),'of',len(pairs))
    b=np.array([p['both'] for p in P if p['both'] is not None]); print('seen on both sides: overlap percentiles',np.percentile(b,[5,10,25,50,75]).round(2),'share above .8',round(float((b>.8).mean()),3),'below .5',round(float((b<.5).mean()),3)); print('done',round(time.time()-t),'s')
