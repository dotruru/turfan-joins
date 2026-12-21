"""save the top strong pairs with only the pieces they need, so later scripts load in a second instead of reading the 4 GB file. writes ../data/top.pkl = list of dicts {a,b,o,A1,B1,A2,B2} (A1/B1 = front pieces, A2/B2 = back pieces)"""
import pickle,sys
F=pickle.load(open('../data/strong.pkl','rb')); N=int(sys.argv[1]) if len(sys.argv)>1 else 60; T=[]
for o in F['out'][:N]:
    k=o['back']; T.append(dict(a=o['a'],b=o['b'],o=o,A1=F['P1'][o['i']],B1=F['P1'][o['j']],A2=F['P2'][k['i']] if 'i' in k else None,B2=F['P2'][k['j']] if 'j' in k else None))
print(len(T),[ (t['a'],t['b']) for t in T[:5]], sorted(F['out'][0]['back'].keys()))
pickle.dump(T,open('../data/top.pkl','wb'))
