"""how does the list do on joins the experts already made? (2008 concordance: several signatures under one catalogue number)"""
import json,pickle,re,collections,sys
V=json.load(open('../data/vohd.json')); G=collections.defaultdict(set); cat=collections.defaultdict(set)
for (n,s),v in V:
    for x in v: G[tuple(x)].add(n); cat[n].add(tuple(x))
def sigs(p): return {int(z) for z in re.findall(r'u(\d{4})',p['sig'])}
def same(a,b): return any(cat[x]&cat[y] for x in sigs(a) for y in sigs(b))
if __name__=='__main__':
    F=pickle.load(open(f'../data/found{sys.argv[1]}.pkl','rb')); P,O=F['P'],F['out']; have={s for p in P for s in sigs(p)}; pairs={(a,b) for g in G.values() for a in g for b in g if a<b and a in have and b in have}
    print(len(pairs),'pairs the 2008 catalogue files together and we have photos of'); seen=set()
    for n,o in enumerate(O):
        if same(P[o['i']],P[o['j']]) and not sigs(P[o['i']])&sigs(P[o['j']]):
            k=(o['a'],o['b']); 
            if n<3000: print(n,o['a'],o['b'],round(o['p'],3),'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2))
            seen.add(k)
    for t in (50,100,200,500): c=[(bool(cat[min(sigs(P[o['i']]))]),bool(cat[min(sigs(P[o['j']]))]),same(P[o['i']],P[o['j']])) for o in O[:t]]; print(t,'both catalogued',sum(a and b for a,b,_ in c),'same entry',sum(z for *_,z in c),'one or none catalogued',sum(not(a and b) for a,b,_ in c))
