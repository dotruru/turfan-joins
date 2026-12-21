"""why did a search never measure a pair? lost2.py SIDE a+b ... : is each piece in the list the search used, is the pair listed by handwriting, and where does it stand after the coarse first stage among each fragment's candidates (join2.py keeps, per fragment, the 30 best by score and the 15 best for their size). reads only; writes nothing"""
import numpy as np,pickle,sys,collections,multiprocessing as mp
from join2 import stage1,listed,D
if __name__=='__main__':
    side=int(sys.argv[1]); A=pickle.load(open(D+f'side{side}.pkl','rb')); P=[p for p in A if p['inkf']>.01 and min(p['mask'].shape)>36]; P.sort(key=lambda p:max(p['mask'].shape)); nm=lambda p:p['sig']+p['sub']; want=[tuple(x.split('+')) for x in sys.argv[2:]]; names={x for w in want for x in w}
    for x in sorted(names): print(x,'on side',side,'| all pieces (area mm2, ink share, shape, sure):',[(round(p['area']),round(p['inkf'],3),p['mask'].shape,round(p['sure'],2)) for p in A if nm(p)==x],'| kept for the search:',sum(nm(p)==x for p in P),flush=True)
    hs=listed(P,100); L=sorted(hs); F={i for i,p in enumerate(P) if nm(p) in names}; sub=[n for n,(i,j) in enumerate(L) if i in F or j in F]; I,J=np.array([L[n] for n in sub]).T; print(len(L),'pairs listed by handwriting;',len(sub),'of them touch these fragments',flush=True)
    with mp.get_context('spawn').Pool(8) as pool: best,Tr=stage1(P,I,J,pool,False)
    per=np.array([sum(p['mask'].shape)/4 for p in P]); z=best/np.sqrt(np.minimum(per[I],per[J])); by=collections.defaultdict(list)
    for n,(i,j) in enumerate(zip(I,J)): by[int(i)].append(n); by[int(j)].append(n)
    for a,b in want:
        hit=[n for n,(i,j) in enumerate(zip(I,J)) if {nm(P[i]),nm(P[j])}=={a,b}]
        if not hit: print(a,b,'NOT listed by handwriting on this side (or a piece is missing): never tried'); continue
        for n in hit:
            print(a,b,'pieces',int(I[n]),int(J[n]),'hand',hs[int(I[n]),int(J[n])],'| first-stage score',round(float(best[n]),1),'for its size',round(float(z[n]),2),'turn/shift',Tr[n])
            for f in (int(I[n]),int(J[n])):
                l=np.array(by[f]); r1=int((best[l]>best[n]).sum())+1; r2=int((z[l]>z[n]).sum())+1; print('    among the',len(l),'candidates of',nm(P[f]),': place',r1,'by score (kept if <=30), place',r2,'for size (kept if <=15) ->','KEPT' if r1<=30 or r2<=15 else 'dropped','| 30th best score',round(float(np.sort(best[l])[::-1][min(29,len(l)-1)]),1))
