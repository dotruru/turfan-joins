"""same manuscript? handwriting + paper colour + line spacing + ink weight, weighed on the experts' pairs (tested on entries it has not seen). writes data/kin.pkl"""
import pickle,numpy as np,collections
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from truth import G,sigs,cat
from hand import good
D='../data/'
def table():
    P=[p for p in pickle.load(open(D+'pages.pkl','rb')) if good(p)]; H=pickle.load(open(D+'hand.pkl','rb')); ks,M=H['keys'],H['M']; A=collections.defaultdict(list); F=collections.defaultdict(set)
    for p in P:
        for s in sigs(p): F[s].add(p['file']); A[s].append((p['area'],*p['col'],p['pitch'] if p['lconf']>.4 else np.nan,p['lconf'],p['inkf'],min(p['mask'].shape)/4,max(p['mask'].shape)/4))
    T=[]
    for k in ks:
        a=np.array(A[k],float); w=a[:,0]/a[:,0].sum(); ok=~np.isnan(a[:,4]); T.append([*(a[:,1:4]*w[:,None]).sum(0),(a[ok,4]*a[ok,5]*w[ok]).sum()/(a[ok,5]*w[ok]).sum() if ok.any() else np.nan,(a[:,6]*w).sum(),a[:,0].max()])
    return ks,M,np.array(T),F
def feats(M,T,S,Sm,Ss,i,j):
    c=S[i,j]; d=np.abs(T[i]-T[j]); r=np.abs(np.log(T[i,3]/T[j,3]))
    return np.stack([c,(c-Sm[i])/Ss[i],(c-Sm[j])/Ss[j],d[...,0],np.hypot(d[...,1],d[...,2]),np.where(np.isnan(r),.25,r),np.isnan(r)*1.,np.abs(np.log((T[i,4]+.01)/(T[j,4]+.01)))],-1)
if __name__=='__main__':
    ks,M,T,F=table(); ix={k:i for i,k in enumerate(ks)}; n=len(ks); S=M@M.T; Sm,Ss=S.mean(1),S.std(1); rng=np.random.default_rng(0)
    ent=[]; 
    for e,g in G.items():
        g=[ix[x] for x in g if x in ix]; ent.append([(a,b) for a in g for b in g if a<b and not F[ks[a]]&F[ks[b]]])
    ent=[e for e in ent if e]; fold=rng.integers(0,5,len(ent)); hid=sorted({a for e in ent for p in e for a in p})
    def fit(E):
        # wrong partners: drawn from the closest 400 in handwriting, and at random
        X,y,w=[],[],[]
        for e in E:
            for a,b in e:
                for u,v in ((a,b),(b,a)):
                    X.append(feats(M,T,S,Sm,Ss,np.array([u]),np.array([v]))); y+=[1]; o=np.r_[rng.choice(np.argsort(-S[u])[1:400],30,False),rng.choice(n,30)]; o=o[(o!=v)&(o!=u)]; X.append(feats(M,T,S,Sm,Ss,np.full(len(o),u),o)); y+=[0]*len(o)
        m=LogisticRegression(C=1,max_iter=2000,class_weight='balanced'); X=np.concatenate(X); mu,sd=X.mean(0),X.std(0); m.fit((X-mu)/sd,y); return lambda Z:((Z-mu)/sd)@m.coef_[0]+m.intercept_[0],m.coef_[0]
    R=collections.defaultdict(list)
    for f in range(5):
        q,co=fit([e for e,k in zip(ent,fold) if k!=f])
        for e,k in zip(ent,fold):
            if k!=f: continue
            for a in {x for p in e for x in p}:
                o=[b if x==a else x for x,b in e if a in (x,b)]; z=q(feats(M,T,S,Sm,Ss,np.full(n,a),np.arange(n))); h=S[a].copy()
                for j in range(n):
                    if j==a or F[ks[a]]&F[ks[j]]: z[j]=-99; h[j]=-99
                R['all together'].append((z>max(z[o])).sum()+1); R['handwriting only'].append((h>max(h[o])).sum()+1)
    for k,r in R.items(): r=np.array(r); print(k,len(r),'| first',(r==1).mean().round(3),*[f'top{t} {(r<=t).mean():.3f}' for t in (10,50,100,200,400)],'median',np.median(r))
    q,co=fit(ent); print('weights',dict(zip('cos za zb dL dab pitch nopitch ink'.split(),co.round(2)))); Z=np.zeros((n,n),np.float32)
    for a in range(n): Z[a]=q(feats(M,T,S,Sm,Ss,np.full(n,a),np.arange(n)))
    Z=(Z+Z.T)/2; np.fill_diagonal(Z,-99); pickle.dump(dict(keys=ks,Z=Z,files=dict(F)),open(D+'kin.pkl','wb'))
