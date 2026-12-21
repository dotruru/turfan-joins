"""side-2 variant of rescore.py: scores the BACK search (data/join_all2.pkl) with the model ALREADY fitted on the front search (data/real_model.pkl). No refit. writes data/ranked2.pkl. rescore2.py [IN OUT] (defaults join_all2 ranked2)"""
import pickle,numpy as np,sys
import warnings; warnings.filterwarnings('ignore')
from rescore import feat,hand,key,TOUCH
if __name__=='__main__':
    src,dst=(sys.argv[1:3]+['join_all2','ranked2'])[:2] if len(sys.argv)>2 else ('join_all2','ranked2')
    import os; assert not os.path.exists(f'../data/{dst}.pkl'),dst+' exists, not overwriting'
    F=pickle.load(open(f'../data/{src}.pkl','rb')); O=F['out']; h=hand(F); m,mu,sd=pickle.load(open('../data/real_model.pkl','rb'))
    X=np.array([feat(o)+[h(o)] for o in O]); s=m.decision_function((X-mu)/sd)
    for o,v in zip(O,s): o['s']=float(v)
    F['out']=sorted(O,key=lambda o:-o['s']); pickle.dump(F,open(f'../data/{dst}.pkl','wb'),4)
    print(len(O),'scored; score over',[(t,int((s>t).sum())) for t in (12,10,8,6,4)])
    for n,o in enumerate(F['out'][:40]): print(n,o['a'],o['b'],round(o['s'],2),'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2),'ov',round(o['f']['ov'],1),'KNOWN' if o['known'] else '',o['hand'])
    c=np.array([o['known'] for o in F['out']]); print('known in top 50/200/1000',c[:50].sum(),c[:200].sum(),c[:1000].sum())
    seen=set()
    for n,o in enumerate(F['out']):
        k=key(F,o)
        if k in TOUCH and k not in seen: seen.add(k); print('TOUCH',k,o['a'],o['b'],'best place',n+1,'of',len(O),'score',round(o['s'],2),'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2))
    print('TOUCH pairs not measured at all on side 2:',sorted(TOUCH-seen))
