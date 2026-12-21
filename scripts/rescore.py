"""a score fitted on REAL joins: which of the experts' pairs touch was judged by eye; everything else in the search counts as wrong. tested on joins it has not seen."""
import pickle,numpy as np,sys
from sklearn.linear_model import LogisticRegression
import warnings; warnings.filterwarnings('ignore')
TOUCH={(2290,2347),(740,745),(819,2627),(1443,1496),(885,2944),(2806-2000,2843),(1227,6488),(3044,3133),(825,2927),(1252,2766)}
from truth import sigs
def feat(o,hand=True):
    f=o['f']; L=f['L']; h=o['hand']; return [np.log(L),np.log(f['Lall']),np.log(1+f['Lw']),f['gsd'],abs(f['gap']-.2),f['opp'],f['inkr'],np.clip(f['inkz'],-2,5),np.log(1+f['inkboth']),f['inkone']/L,np.log(1+f['ov']),np.log(f['ov']/L+.02),np.log(f['bend']+.1),np.log(f['chord']),f['chord']/L,np.log(max(1,f['merit'])),np.sqrt(f['per']),min(f['strokes'],6)]
def key(F,o): return tuple(sorted((min(sigs(F['P'][o['i']])),min(sigs(F['P'][o['j']])))))
def hand(F):
    H=pickle.load(open('../data/hand.pkl','rb')); ix={k:i for i,k in enumerate(H['keys'])}; return lambda o:max((float(H['M'][ix[a]]@H['M'][ix[b]]) for a in sigs(F['P'][o['i']]) for b in sigs(F['P'][o['j']]) if a in ix and b in ix),default=0)
if __name__=='__main__':
    side=sys.argv[1]; F=pickle.load(open(f'../data/join_all{side}.pkl','rb')); O=F['out']; K=[key(F,o) for o in O]; X=np.array([feat(o) for o in O]); h=hand(F); X=np.c_[X,[h(o) for o in O]]; y=np.array([k in TOUCH and o['f']['L']>20 for k,o in zip(K,O)]); mu,sd=X.mean(0),X.std(0); Z=(X-mu)/sd; kn=np.array([o['known'] for o in O]); rng=np.random.default_rng(0); print(len(O),'true joins in here',y.sum())
    neg=np.flatnonzero(~y&~kn); w=lambda tr:LogisticRegression(C=.05,class_weight='balanced',max_iter=3000).fit(Z[tr],y[tr])
    for t in np.flatnonzero(y): tr=np.r_[[i for i in np.flatnonzero(y) if K[i]!=K[t]],neg[::3]]; s=w(tr).decision_function(Z); print('  unseen join',K[t],'place',int((s>s[t]).sum())+1,'of',len(O),'L',round(O[t]['f']['L']),'ink',round(O[t]['f']['inkr'],2))
    m=w(np.r_[np.flatnonzero(y),neg]); s=m.decision_function(Z)
    for o,v in zip(O,s): o['s']=float(v)
    pickle.dump((m,mu,sd),open('../data/real_model.pkl','wb')) if side=='1' else None
    F['out']=sorted(O,key=lambda o:-o['s']); pickle.dump(F,open(f'../data/ranked{side}.pkl','wb'))
    for n,o in enumerate(F['out'][:40]): print(n,o['a'],o['b'],round(o['s'],2),'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2),'ov',round(o['f']['ov'],1),'KNOWN' if o['known'] else '',o['hand'])
    c=np.array([o['known'] for o in F['out']]); print('known in top 50/200/1000',c[:50].sum(),c[:200].sum(),c[:1000].sum())
