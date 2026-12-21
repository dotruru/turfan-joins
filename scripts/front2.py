"""side-2 variant of back.py: do the FRONTS agree? takes the top N of the back search (data/ranked2.pkl), joins the same two fragments again using only the FRONT photos (side1.pkl), then asks whether the position is the mirror image of the back one. front2.py N [OUT] (default OUT checked2)"""
import pickle,numpy as np,sys,multiprocessing as mp,collections,os
import match as M, fine as F
from join2 import stage1,close
from truth import sigs
from rescore import feat
from back import rel
if __name__=='__main__':
    N=int(sys.argv[1]); dst=sys.argv[2] if len(sys.argv)>2 else 'checked2'; assert not os.path.exists(f'../data/{dst}.pkl'),dst+' exists, not overwriting'
    R=pickle.load(open('../data/'+(sys.argv[3] if len(sys.argv)>3 else 'ranked2')+'.pkl','rb')); P2=R['P']; P1=pickle.load(open('../data/side1.pkl','rb')); by=collections.defaultdict(list)
    for i,p in enumerate(P1): by[p['sig'],p['sub']].append(i)
    L=[];own=[]
    for n,o in enumerate(R['out'][:N]):
        a,b=P2[o['i']],P2[o['j']]
        for i in by[a['sig'],a['sub']]:
            for j in by[b['sig'],b['sub']]:
                if .6<P1[i]['area']/a['area']<1.6 and .6<P1[j]['area']/b['area']<1.6: L.append((i,j)); own.append(n)
    I,J=np.array(L).T; print(len(L),'front pairs for',len(set(own)),'joins',flush=True)
    with mp.get_context('spawn').Pool(8) as pool: best,Tr=stage1(P1,I,J,pool,False); res=close(P1,I,J,best,Tr,pool)
    m,mu,sd=pickle.load(open('../data/real_model.pkl','rb')); B={}
    for n,dd,x,y,f in res:
        o=R['out'][own[n]]; a,b=P1[I[n]],P1[J[n]]; v=rel(a,b,(dd,x,y)); u=rel(P2[o['i']],P2[o['j']],(o['turn'],o['x'],o['y'])); q=[float(np.hypot(v[0]+u[0],v[1]-u[1])),float(np.hypot(v[0]-u[0],v[1]+u[1]))]; off=min(q); over='side' if q[0]<q[1] else 'top'; tw=abs(dd+o['turn'])
        s=float(m.decision_function(((np.array([feat(dict(f=f,hand=None))+[o['hand'][0] if o['hand'] else .9]])-mu)/sd))[0]); c=dict(over=over,off=off,tw=tw,f=f,turn=dd,x=x,y=y,i=int(I[n]),j=int(J[n]),s=s,a=o['a'],b=o['b'],p=s)
        if own[n] not in B or off<B[own[n]]['off']: B[own[n]]=c
    for n,o in enumerate(R['out'][:N]): o['front']=B.get(n)
    used=sorted({c[k] for c in B.values() for k in 'ij'}); re={u:k for k,u in enumerate(used)}
    for c in B.values(): c['i'],c['j']=re[c['i']],re[c['j']]
    pickle.dump(dict(P2=P2,P1=[P1[u] for u in used],out=R['out'][:N]),open(f'../data/{dst}.pkl','wb'),4)
    ok=[n for n,c in B.items() if c['off']<6 and c['tw']<=5]; print(len(ok),'of',len(B),'land in the mirror-image place')
    for a,b in ((0,50),(50,100),(100,200),(200,500),(500,1000),(1000,3000)):
        z=[n for n in B if a<=n<b]; print(a,b,'agree',sum(n in ok for n in z),'of',len(z)) if z else None
    for n in range(min(N,120)):
        o=R['out'][n]; c=B.get(n); print(n,o['a'],o['b'],'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2),'KNOWN' if o['known'] else '','| front',('AGREES' if n in ok else 'no')+f" off {c['off']:.1f} mm ({c['over']}) turn {c['tw']} L {c['f']['L']:.0f} ink {c['f']['inkr']:.2f} score {c['s']:.1f}" if c else 'missing')
