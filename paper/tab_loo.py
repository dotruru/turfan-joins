"""Table: the score with each known join held out in turn (the only test of the score on a join it was not fitted on).
Repeats the leave-one-out loop of scripts/rescore.py on ../data/join_all1.pkl without writing anything to data/.
Run from paper/: ../.venv/bin/python tab_loo.py -> tables/loo.json  (about 6 GB of memory)"""
import sys,os,json,pickle; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from rescore import feat,key,hand,TOUCH
F=pickle.load(open('../data/join_all1.pkl','rb')); O=F['out']; K=[key(F,o) for o in O]; X=np.array([feat(o) for o in O]); h=hand(F); X=np.c_[X,[h(o) for o in O]]
y=np.array([k in TOUCH and o['f']['L']>20 for k,o in zip(K,O)]); mu,sd=X.mean(0),X.std(0); Z=(X-mu)/sd; kn=np.array([o['known'] for o in O]); neg=np.flatnonzero(~y&~kn)
w=lambda tr:LogisticRegression(C=.05,class_weight='balanced',max_iter=3000).fit(Z[tr],y[tr]); rows=[]
for t in np.flatnonzero(y):
    tr=np.r_[[i for i in np.flatnonzero(y) if K[i]!=K[t]],neg[::3]]; s=w(tr).decision_function(Z); rows.append(dict(pair='U %d + U %d'%K[t],place=int((s>s[t]).sum())+1,contact_mm=float(O[t]['f']['L']),ink=float(O[t]['f']['inkr'])))
rows.sort(key=lambda r:r['place']); out=dict(n_measured=len(O),n_positive=int(y.sum()),n_negative=int(len(neg)),n_known_not_used=int((kn&~y).sum()),rows=rows,in_top_50=sum(r['place']<=50 for r in rows),in_top_1000=sum(r['place']<=1000 for r in rows))
for r in rows: print(r)
print({k:v for k,v in out.items() if k!='rows'}); os.chdir('../paper'); json.dump(out,open('tables/loo.json','w'),indent=1)
