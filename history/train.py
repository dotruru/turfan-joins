import numpy as np,cv2,pickle,torch,sys,time,multiprocessing as mp,warnings; warnings.filterwarnings('ignore')
from scipy import ndimage as nd
import match as M, fine as F
KEYS='L Lall Lw gap gsd opp per ov inkr inkz inkboth inkone strokes bend chord merit s1'.split()
def half(m,k): s=(m.shape[1]//2,m.shape[0]//2); return cv2.resize(m.astype(np.float32),s,interpolation=cv2.INTER_AREA)>.5,cv2.resize(k.astype(np.float32),s,interpolation=cv2.INTER_AREA)
def tear(m,k,rng):
    R=4.; h,w=m.shape; v=rng.random()<.5; L=h if v else w; big=nd.gaussian_filter1d(rng.normal(size=L+320),rng.uniform(20,60))[160:-160]; big=big/big.std()*rng.uniform(1,5)*R
    mid=nd.gaussian_filter1d(rng.normal(size=L+80),5)[40:-40]; mid=mid/mid.std()*rng.uniform(.3,1.1)*R; z=big+mid+(w if v else h)*rng.uniform(.3,.7); y,x=np.mgrid[:h,:w]; D=(x-z[:,None]) if v else (y-z[None]); out=[]
    for sg in (1,-1):                                                                              # each side has lost a little, unevenly
        e=nd.gaussian_filter1d(rng.normal(size=L+40),3)[20:-20]; e=np.clip(rng.uniform(0,.35)+e/e.std()*rng.uniform(.05,.25),-.1,1.2)*R; q=m*((sg*D)>(e[:,None] if v else e[None])); l,n=nd.label(q)
        if not n: return None
        q=l==1+np.argmax(nd.sum(q,l,range(1,n+1)))
        if q.sum()<130*R*R: return None
        ys,xs=np.nonzero(q); s=(slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1)); out.append((q[s],k[s]*q[s]))
    return out
def job(a):
    i,A,c=a; PA=F.prep(*A,0.); out=[]
    for j,B,d,tx,ty,s1,y in c:
        B2,dd,x,yy,v=F.settle(PA,*B,d,tx,ty); f=F.measure(PA,B2,x,yy)
        if f: f['s1']=s1; out.append((i,j,y,[f[q] for q in KEYS if q in f]))
    return out
def build(P,n,seed,top=25):
    rng=np.random.default_rng(seed); P=list(P); rng.shuffle(P); A=[];B=[]
    for p in P:
        r=tear(p['mask'].astype(np.uint8),p['ink'].astype(np.float32)/255,rng)
        if r is None: continue
        d=rng.uniform(-4,4); A.append(r[0]); B.append((M.turn(np.pad(r[1][0],3).astype(np.float32),d)>.5,M.turn(np.pad(r[1][1],3),d)))
        if len(A)>=n: break
    fa=[M.stack(x,256) for x in zip(*[M.fields(*half(*a)) for a in A])]; hb=[half(*b) for b in B]; S=np.full((len(A),len(B)),-9.); T=np.zeros((len(A),len(B),3))
    for d in M.TURNS:
        fs=[M.fields(*b,d) for b in hb]; sh=[f[0].shape for f in fs]
        for j in range(0,len(B),64):
            fb=[M.stack(x,256) for x in zip(*fs[j:j+64])]
            for i in range(0,len(A),16):
                v,k=M.score([f[i:i+16] for f in fa],fb,256); v,k=v.cpu().numpy(),k.cpu().numpy(); dy,dx=k//256,k%256; dy=np.where(dy>128,dy-256,dy); dx=np.where(dx>128,dx-256,dx); cs=np.array(sh[j:j+64])/2
                u=v>S[i:i+16,j:j+64]; S[i:i+16,j:j+64][u]=v[u]; X=np.stack([np.full(v.shape,d),(-dx+cs[None,:,1])*2,(-dy+cs[None,:,0])*2],2); T[i:i+16,j:j+64][u]=X[u]
    rank=np.array([(S[i]>S[i,i]).sum() for i in range(len(A))]); print('stage 1:',len(A),'first',np.mean(rank==0).round(2),'top10',np.mean(rank<10).round(2),'top25',np.mean(rank<25).round(2),flush=True); jobs=[]
    for i in range(len(A)):
        c=list(np.argsort(-S[i])[:top]); c+= [i] if i not in c else []
        # both fields carry 8 px of padding at half size, fine.prep carries 6 at full size
        jobs.append((i,A[i],[(j,B[j],T[i,j,0],T[i,j,1]-16+6,T[i,j,2]-16+6,S[i,j],int(i==j)) for j in c]))
    return jobs,rank
if __name__=='__main__':
    P=[p for p in pickle.load(open('../data/clean.pkl','rb')) if 450<p['area']<5000 and max(p['mask'].shape)<230 and p['inkf']>.03 and p['lconf']>.0]; print(len(P),'source pieces'); t=time.time(); jobs,rank=build(P,600,3); print('stage 1',round(time.time()-t),'s')
    with mp.get_context('spawn').Pool(9) as pool: rows=[r for l in pool.imap(job,jobs,4) for r in l]
    print('stage 2',round(time.time()-t),'s',len(rows)); g=np.array([r[0] for r in rows]); y=np.array([r[2] for r in rows]); X=np.array([r[3] for r in rows]); pickle.dump((g,y,X,rank),open('../data/train.pkl','wb'))
    from sklearn.ensemble import HistGradientBoostingClassifier as H; from sklearn.model_selection import GroupKFold
    s=np.zeros(len(y))
    for a,b in GroupKFold(5).split(X,y,g): s[b]=H(max_iter=200,learning_rate=.05,max_leaf_nodes=12,l2_regularization=2,random_state=0).fit(X[a],y[a]).predict_proba(X[b])[:,1]
    r=[];
    for i in set(g[y==1]): m=g==i; r.append((s[m&(y==0)]>s[m&(y==1)][0]).sum())
    r=np.array(r); n=len(jobs); print('after close-up: right one first',round(np.sum(r==0)/n,2),'top3',round(np.sum(r<3)/n,2)); o=np.argsort(-s); 
    for th in (.5,.8,.9,.95,.98): k=s>th; print(f'  sure>{th}: {k.sum()} proposals, {y[k].mean():.2f} right, finds {y[k].sum()/n:.2f} of all tears')
    print('medians  true / wrong'); [print(f'  {q:9s}{np.median(X[y==1,i]):8.2f}{np.median(X[y==0,i]):8.2f}') for i,q in enumerate(KEYS)]
    pickle.dump(H(max_iter=200,learning_rate=.05,max_leaf_nodes=12,l2_regularization=2,random_state=0).fit(X,y),open('../data/model.pkl','wb'))
