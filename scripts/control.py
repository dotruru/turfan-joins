"""same scoring and same back check for the control pairs. writes data/ranked_decoy.pkl, data/checked_decoy.pkl"""
import pickle,numpy as np,subprocess,sys
from rescore import feat,hand
F=pickle.load(open('../data/join_decoy1.pkl','rb')); h=hand(F); m,mu,sd=pickle.load(open('../data/real_model.pkl','rb')); X=np.array([feat(o)+[h(o)] for o in F['out']]); X0=X.copy(); s=m.decision_function((X-mu)/sd)
R=pickle.load(open('../data/ranked1.pkl','rb')); hr=hand(R); med=np.median([hr(o) for o in R['out'][::20]]); X0[:,-1]=med; s0=m.decision_function((X0-mu)/sd)     # s0: pretend the handwriting agreed, so only edges and ink are judged
for o,a,b in zip(F['out'],s,s0): o['s']=float(b); o['s_hand']=float(a)
F['out'].sort(key=lambda o:-o['s']); pickle.dump(F,open('../data/ranked_decoy.pkl','wb'))
for o in F['out'][:15]: print(o['a'],o['b'],round(o['s'],1),'with handwriting',round(o['s_hand'],1),'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2))
r=np.array([o['s'] for o in R['out']]); d=np.array([o['s'] for o in F['out']]); print('pairs looked at closely',len(r),len(d))
for t in (12,10,8,6,4): print('score over',t,'| similar handwriting',int((r>t).sum()),'| control',int((d>t).sum()))
