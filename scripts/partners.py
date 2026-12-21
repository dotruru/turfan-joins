"""for every piece in the top strong pairs: its best few partners on the front list (place, score). a piece that fits two partners almost equally = stack tear (pages torn together), so the edge cannot say which page it came from."""
import pickle,collections,sys
F=pickle.load(open('../data/strong.pkl','rb')); N=int(sys.argv[1]) if len(sys.argv)>1 else 40
top=[(o['a'],o['b'],o['tot']) for o in F['out'][:N]]; want={x for a,b,_ in top for x in (a,b)}; del F
J=pickle.load(open('../data/ranked1.pkl','rb'))['out']; print('pairs on the front list',len(J),flush=True)
best=collections.defaultdict(list)
for r,o in enumerate(J):
    for x,y in ((o['a'],o['b']),(o['b'],o['a'])):
        if x in want and len(best[x])<6: best[x].append((r+1,y,round(float(o['s']),1),round(float(o['f']['L']))))
pickle.dump((top,dict(best)),open('../data/partners.pkl','wb'))
for a,b,t in top:
    print(f'\n{a}+{b} total {t:.1f}')
    for x in (a,b): print('   ',x,'->',', '.join(f'{y} (place {r}, score {s}, {L} mm)' for r,y,s,L in best[x][:4]))
