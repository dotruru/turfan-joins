"""how far off parallel are the text lines at the fitted pose: true joins (2008 key, found by the front fit) against false fits (control run, hands that do not match)"""
import pickle,numpy as np,sys,gc
from linedir import linedir
def run(f,pick,n):
    R=pickle.load(open(f,'rb')); P,out=R['P'],R['out']; sel=sorted([o for o in out if pick(o)],key=lambda o:-o['s'])[:n]; cache={}; rows=[]
    def d(i):
        if i not in cache: cache[i]=linedir(P[i])
        return cache[i]
    for o in sel:
        da,sa,na=d(o['i']); db,sb,nb=d(o['j']); rows.append((float(o['turn'])-(db-da),o['s'],min(sa,sb),min(na,nb),o['a'],o['b']))
    del R,P,out; gc.collect(); return rows
T=run('../data/ranked1.pkl',lambda o:o['known'] and o['s']>8,400); print('true joins with front score over 8:',len(T))
D=run('../data/ranked_decoy.pkl',lambda o:o['s']>5 and not o.get('known'),400); print('false fits with score over 5:',len(D))
pickle.dump((T,D),open('../data/linecal.pkl','wb'))
for nm,R in (('TRUE',T),('FALSE',D)):
    for lab,ok in (('all',lambda r:True),('both pieces 3+ lines and a clear direction',lambda r:r[3]>=3 and r[2]>=1.8)):
        m=np.abs([r[0] for r in R if ok(r)]); 
        if len(m)==0: continue
        print(f"{nm:5s} {lab:44s} n {len(m):3d} | median {np.median(m):.2f} | under 1: {100*(m<1).mean():3.0f}% | 1 to 1.75: {100*((m>=1)&(m<1.75)).mean():3.0f}% | 1.75 to 2.75: {100*((m>=1.75)&(m<2.75)).mean():3.0f}% | 2.75 to 4: {100*((m>=2.75)&(m<4)).mean():3.0f}% | over 4: {100*(m>=4).mean():3.0f}%")
