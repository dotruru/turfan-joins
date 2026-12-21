"""Step 0 for every table: read the big search outputs once and keep only the numbers (no images).
Reads  ../data/checked.pkl (first search, top 3000 with the second-face fit), ../data/checked_decoy.pkl (control), ../data/cross.pkl (cross-side search).
Writes tables/slim.json. Run from paper/ with ../.venv/bin/python slim.py"""
import pickle,json,numpy as np
def num(o,keys): return {k:(float(o[k]) if isinstance(o[k],(int,float,np.floating,np.integer)) else o[k]) for k in keys if k in o}
FK=['L','Lall','inkr','ov','strokes','merit','gap']
def row(o,extra=()):
    c=o.get('back'); r=dict(a=o['a'],b=o['b'],s=float(o['s']),known=bool(o.get('known',False)),hand=[float(o['hand'][0]),int(o['hand'][1])] if o.get('hand') else None,turn=float(o['turn']),f=num(o['f'],FK))
    for k in extra:
        if k in o: r[k]=o[k] if not isinstance(o[k],(np.floating,np.integer)) else float(o[k])
    if c: r['back']=dict(over=c['over'],off=float(c['off']),tw=float(c['tw']),s=float(c['s']),turn=float(c['turn']),f=num(c['f'],FK))
    else: r['back']=None
    return r
out={}
for name,fn in (('first','../data/checked.pkl'),('control','../data/checked_decoy.pkl')):
    F=pickle.load(open(fn,'rb')); out[name]=dict(n_checked=len(F['out']),rows=[row(o,('s_hand',)) for o in F['out']]); print(name,len(F['out']),flush=True); del F
F=pickle.load(open('../data/cross.pkl','rb')); print('cross keys',list(F.keys()),len(F['out']),len(F['strong']))
out['cross']=dict(n_measured=len(F['out']),strong=[row(o,('sa','sb','tot')) for o in F['strong']],scores=[round(float(o['s']),3) for o in F['out']])
# every measured cross pair that involves a piece of the two main candidates or of the three-piece group, for the rival counts
want=('u2116','u1547','u2670','u2478','u3579','u1855','u1424')
out['cross']['involving']=[dict(a=o['a'],b=o['b'],sa=o.get('sa'),sb=o.get('sb'),s=float(o['s']),L=float(o['f']['L'])) for o in F['out'] if any(o['a'].startswith(w) or o['b'].startswith(w) for w in want)]
json.dump(out,open('tables/slim.json','w')); print('written')
