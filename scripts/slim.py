"""split pages.pkl into one lean file per side"""
import pickle
from hand import good
P=pickle.load(open('../data/pages.pkl','rb'))
for i,p in enumerate(P): p['id']=i
for s in (1,2):
    Q=[p for p in P if p['side']==s and good(p)]; pickle.dump(Q,open(f'../data/side{s}.pkl','wb'),4); print(s,len(Q))
