"""Table: the control run, scored fairly.
As run on 13 Dec: control pairs (unlike handwriting) had their FIRST-face score computed with the handwriting term set to the median of the real search
(control.py), but their SECOND-face score with their real, low handwriting similarity (back_decoy.py). Real pairs got their real, high similarity on both faces.
So "0 control pairs pass" was helped by the handwriting term. This script recomputes three versions from the stored features, with no refit:
  A  as run
  B  control scored with median handwriting on BOTH faces; real pairs as run
  C  handwriting set to the same median on both faces for BOTH groups (edges and ink only)
Reads ../data/ranked1.pkl (for the median, as control.py does), ../data/checked.pkl, ../data/checked_decoy.pkl, ../data/real_model.pkl. Writes tables/control.json.
Run from paper/: ../.venv/bin/python tab_control.py   (needs about 10 GB of memory, 3 to 5 minutes)"""
import sys,os,json,pickle,gc; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np
from rescore import feat,hand
m,mu,sd=pickle.load(open('../data/real_model.pkl','rb'))
R=pickle.load(open('../data/ranked1.pkl','rb')); hr=hand(R); med=float(np.median([hr(o) for o in R['out'][::20]])); nreal=len(R['out']); front_real=np.array([o['s'] for o in R['out']]); del R; gc.collect()
sc=lambda f,h:float(m.decision_function(((np.array([feat(dict(f=f,hand=None))+[h]])-mu)/sd))[0])
def strict(rows,key): return sorted([r for r in rows if r['ok']],key=lambda r:-r[key])
def load(path):
    F=pickle.load(open(path,'rb')); rows=[]
    for o in F['out']:
        c=o.get('back'); r=dict(a=o['a'],b=o['b'],s1=float(o['s']),s1_edges=sc(o['f'],med),ok=False,h=float(o['hand'][0]) if o.get('hand') else None)
        if c: r.update(s2=float(c['s']),s2_edges=sc(c['f'],med),ok=bool(c['off']<6 and c['tw']<=5 and min(o['f']['L'],c['f']['L'])>=28),L=[float(o['f']['L']),float(c['f']['L'])])
        rows.append(r)
    del F; gc.collect(); return rows
real=load('../data/checked.pkl'); ctl=load('../data/checked_decoy.pkl')
def count(rows,f): v=np.array([f(r) for r in rows if r['ok']]); return dict(holding=int(len(v)),over15=int((v>15).sum()),over12=int((v>12).sum()),over10=int((v>10).sum()),max=float(v.max()))
out=dict(median_handwriting=med,coef_handwriting_per_sd=float(m.coef_[0][-1]),sd_handwriting=float(sd[-1]),
  A_as_run=dict(real=count(real,lambda r:r['s1']+r['s2']),control=count(ctl,lambda r:r['s1']+r['s2'])),
  B_control_fair=dict(real=count(real,lambda r:r['s1']+r['s2']),control=count(ctl,lambda r:r['s1']+r['s2_edges'])),
  C_edges_only=dict(real=count(real,lambda r:r['s1_edges']+r['s2_edges']),control=count(ctl,lambda r:r['s1_edges']+r['s2_edges'])))
out['control_first_face_check']=float(max(abs(r['s1']-r['s1_edges']) for r in ctl))   # should be ~0: control.py already used the median on the first face
out['B_control_top']=[(r['a'],r['b'],round(r['s1'],1),round(r['s2_edges'],1),round(r['s1']+r['s2_edges'],1),[round(x) for x in r['L']]) for r in strict(ctl,'s1') if r['s1']+r['s2_edges']>10]
out['B_control_top'].sort(key=lambda t:-t[4])
ce=sorted([r for r in real if r['ok']],key=lambda r:-(r['s1_edges']+r['s2_edges'])); out['C_real_list']=[(r['a'],r['b'],round(r['s1_edges']+r['s2_edges'],1)) for r in ce if r['s1_edges']+r['s2_edges']>15]
t=next(r for r in real if (r['a'],r['b'])==('u2116','u1547')); out['u2116_u1547']=dict(as_run=[t['s1'],t['s2']],edges_only=[t['s1_edges'],t['s2_edges']],handwriting=t['h'],
  control_first_face_scores_above_its_first_face=int(sum(r['s1']>t['s1'] for r in ctl)),real_first_face_scores_above=int((front_real>t['s1']).sum()),n_real_measured=nreal)
out['handwriting_of_strict_real']=[round(r['h'],3) for r in real if r['ok'] and r['s1']+r['s2']>15]; out['handwriting_of_control_median']=float(np.median([r['h'] for r in ctl if r['h'] is not None]))
os.chdir('../paper'); json.dump(out,open('tables/control.json','w'),indent=1)
for k in ('A_as_run','B_control_fair','C_edges_only'): print(k,out[k])
print('first-face check (should be 0):',out['control_first_face_check']); print('B: control pairs over 10:',out['B_control_top']); print('C: real pairs over 15 with handwriting neutral:',len(out['C_real_list']),out['C_real_list']); print(out['u2116_u1547']); print('median handwriting',med,'control median',out['handwriting_of_control_median'],'coef',out['coef_handwriting_per_sd'],'sd',out['sd_handwriting'])
