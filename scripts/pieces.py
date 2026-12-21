"""the full piece list in the order cross.py uses (cross.pkl keeps only the pieces of its strong pairs)"""
import pickle
D='../data/'
def load(want=None):
    P=[]
    for side in (1,2):
        for p in pickle.load(open(D+f'side{side}.pkl','rb')):
            if p['inkf']>.01 and min(p['mask'].shape)>36: p['side']=side; P.append(p)
    P.sort(key=lambda p:max(p['mask'].shape)); return P if want is None else {n:p for n,p in enumerate(P) if p['sig'] in want}
