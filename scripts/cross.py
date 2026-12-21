"""the search again, pairing side 1 of one fragment with side 2 of the other.
why: the archive's 'seite1' is not the same face on every fragment (U 1204 seite1 fits U 1044 seite2), so matching seite1 with seite1 misses those joins.
1. every cross-side pair between similar hands -> edge fit -> close look -> score (same model as the first search)
2. the best N: fit the other two photos as well; the second fit must land in the mirror-image place (as back.py does)
writes ../data/cross.pkl      cross.py TOP N [only,these,sigs]"""
import numpy as np,pickle,sys,time,multiprocessing as mp,collections,warnings; warnings.filterwarnings('ignore')
import fine as F
from join2 import stage1,close,listed
from truth import sigs,same
from rescore import feat
D='../data/'
def rel(a,b,o):
    """where b's centre sits from a's centre, mm (a fixed, b turned and moved)"""
    ca=np.argwhere(a['mask']).mean(0)[::-1]+6; m=F.prep(b['mask'],b['ink'].astype(np.float32)/255,o[0])['m']; cb=np.argwhere(m).mean(0)[::-1]+np.array([o[1],o[2]]); return (cb-ca)/4.
if __name__=='__main__':
    top=int(sys.argv[1]); N=int(sys.argv[2]); only=set(sys.argv[3].split(',')) if len(sys.argv)>3 else None; t=time.time(); P=[]
    for side in (1,2):
        for p in pickle.load(open(D+f'side{side}.pkl','rb')):
            if p['inkf']>.01 and min(p['mask'].shape)>36 and (only is None or p['sig'] in only): p['side']=side; P.append(p)
    P.sort(key=lambda p:max(p['mask'].shape)); print(len(P),'pieces',round(time.time()-t),'s',flush=True)
    hs=listed(P,top) if only is None else {(a,b):(.9,0) for a in range(len(P)) for b in range(a+1,len(P)) if P[a]['file']!=P[b]['file']}
    L=sorted(k for k in hs if P[k[0]]['side']!=P[k[1]]['side'] and not sigs(P[k[0]])&sigs(P[k[1]])); I,J=np.array(L).T; print(len(L),'cross-side pairs to try',flush=True)
    m,mu,sd=pickle.load(open(D+'real_model.pkl','rb')); sc=lambda f,h:float(m.decision_function(((np.array([feat(dict(f=f,hand=None))+[h]])-mu)/sd))[0])
    with mp.get_context('spawn').Pool(8) as pool:
        best,Tr=stage1(P,I,J,pool)
        per=np.array([sum(p['mask'].shape)/4 for p in P]); z=best/np.sqrt(np.minimum(per[I],per[J])); by=collections.defaultdict(list); k=set()
        for n,(i,j) in enumerate(L): by[i].append(n); by[j].append(n)
        for l in by.values(): l=np.array(l); k|=set(l[np.argsort(-best[l])[:30]])|set(l[np.argsort(-z[l])[:15]])
        keep=np.array(sorted(k)); print(len(keep),'for a close look',round(time.time()-t),'s',flush=True); res=close(P,I[keep],J[keep],best[keep],Tr[keep],pool); out=[]
        for r in res:
            i,j=L[keep[r[0]]]; h=hs[(i,j)]
            if r[4] is None: continue
            out.append(dict(i=int(i),j=int(j),a=P[i]['sig']+P[i]['sub'],b=P[j]['sig']+P[j]['sub'],sa=P[i]['side'],sb=P[j]['side'],turn=r[1],x=r[2],y=r[3],f=r[4],s=sc(r[4],h[0]),known=same(P[i],P[j]),hand=h))
        out.sort(key=lambda o:-o['s']); print(len(out),'measured',round(time.time()-t),'s; score over 0:',sum(o['s']>0 for o in out),flush=True)
        # 2. the other two photos of the best N
        bs=collections.defaultdict(list)
        for u,p in enumerate(P): bs[p['sig'],p['sub'],p['side']].append(u)
        L2=[];own=[]
        for n,o in enumerate(out[:N]):
            a,b=P[o['i']],P[o['j']]
            for i in bs[a['sig'],a['sub'],3-a['side']]:
                for j in bs[b['sig'],b['sub'],3-b['side']]:
                    if .6<P[i]['area']/a['area']<1.6 and .6<P[j]['area']/b['area']<1.6: L2.append((i,j)); own.append(n)
        I2,J2=np.array(L2).T; print(len(L2),'second-face fits for',len(set(own)),'pairs',flush=True)
        b2,T2=stage1(P,I2,J2,pool,False); res2=close(P,I2,J2,b2,T2,pool)
    B={}
    for n,dd,x,y,f in res2:
        if f is None: continue
        o=out[own[n]]; a,b=P[I2[n]],P[J2[n]]; v=rel(a,b,(dd,x,y)); u=rel(P[o['i']],P[o['j']],(o['turn'],o['x'],o['y'])); q=[float(np.hypot(v[0]+u[0],v[1]-u[1])),float(np.hypot(v[0]-u[0],v[1]+u[1]))]; off=min(q)
        c=dict(over='side' if q[0]<q[1] else 'top',off=off,tw=abs(dd+o['turn']),f=f,turn=dd,x=x,y=y,i=int(I2[n]),j=int(J2[n]),s=sc(f,o['hand'][0]))
        if own[n] not in B or off<B[own[n]]['off']: B[own[n]]=c
    for n,o in enumerate(out[:N]): o['back']=B.get(n)
    S=[o for o in out[:N] if o['back'] and o['back']['off']<6 and o['back']['tw']<=5 and min(o['f']['L'],o['back']['f']['L'])>=28]
    for o in S: o['tot']=o['s']+o['back']['s']
    S.sort(key=lambda o:-o['tot']); used=sorted({u for o in S[:400] for u in (o['i'],o['j'],o['back']['i'],o['back']['j'])})
    pickle.dump(dict(out=[{k:v for k,v in o.items()} for o in out],strong=S,pieces={u:P[u] for u in used},names=[(p['sig'],p['sub'],p['side'],p['file']) for p in P]),open(D+('cross.pkl' if only is None else 'cross_test.pkl'),'wb'))
    print('done',round(time.time()-t),'s;',len(S),'pairs hold on both faces; total over 15:',sum(o['tot']>15 for o in S),'over 10:',sum(o['tot']>10 for o in S))
    for n,o in enumerate(S[:80]): print(n,o['a'],'side',o['sa'],'+',o['b'],'side',o['sb'],'| total %.1f'%o['tot'],'| L %.0f / %.0f mm'%(o['f']['L'],o['back']['f']['L']),'| off %.1f mm'%o['back']['off'],'| strokes',o['f']['strokes'],o['back']['f']['strokes'],'| KNOWN' if o['known'] else '','| hand place',o['hand'][1])
