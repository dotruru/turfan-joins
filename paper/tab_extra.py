"""Table: checks asked for by the referee read of 14 Dec 2026. All from stored search output, no refit.
 1 how often the second-face fit lands in the mirror place, real search against control
 2 real against control with handwriting neutral on both faces, by total and by contact length
 3 other partners of U 2116 and U 1547 in the first search
 4 how many of the ten joins the score was fitted on pass the strict rule
 5 which strict pairs of the second search were also measured (as wrong examples) in the first
Reads ../data/ranked1.pkl, checked.pkl, checked_decoy.pkl, real_model.pkl; tables/strict_cross.csv, known_labels.csv. Writes tables/extra.json.
Run from paper/: ../.venv/bin/python tab_extra.py   (about 10 GB of memory, a few minutes)"""
import sys,os,json,pickle,gc,csv,re; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np
from rescore import feat,hand,key,TOUCH
m,mu,sd=pickle.load(open('../data/real_model.pkl','rb')); out={}
R=pickle.load(open('../data/ranked1.pkl','rb')); hr=hand(R); med=float(np.median([hr(o) for o in R['out'][::20]]))
sc=lambda f:float(m.decision_function(((np.array([feat(dict(f=f,hand=None))+[med]])-mu)/sd))[0])
# 3 rivals in the first search
riv={}
for o in R['out']:
    for k in ('u2116','u1547'):
        if k in (o['a'],o['b']) and {o['a'],o['b']}!={'u2116','u1547'}: riv.setdefault(k,[]).append((float(o['s']),o['a'] if o['b']==k else o['b'],float(o['f']['L'])))
out['rivals_first_search']={k:dict(n=len(v),best=sorted(v,reverse=True)[:3]) for k,v in riv.items()}
# 5 cross-side right pairs measured in the first search
meas={frozenset((o['a'],o['b'])):(float(o['s']),bool(o['known'])) for o in R['out']}
lab=[l for l in csv.DictReader(open('../paper/tables/known_labels.csv')) if l['search']=='cross-side' and l['grade']!='contradicted']
out['cross_right_pairs_in_first_search']={l['a']+'+'+l['b']:meas.get(frozenset((l['a'],l['b']))) for l in lab}
keys1={key(R,o):o for o in R['out']}; touch_in=[k for k in TOUCH if k in keys1 and keys1[k]['f']['L']>20]
del R,meas; gc.collect()
def load(path):
    F=pickle.load(open(path,'rb')); rows=[]
    for o in F['out']:
        c=o.get('back'); r=dict(a=o['a'],b=o['b'],k=tuple(sorted(int(re.match(r'u(\d+)',x).group(1)) for x in (o['a'],o['b']))),has=bool(c),e1=sc(o['f']),L1=float(o['f']['L']),s1=float(o['s']))
        if c: r.update(e2=sc(c['f']),s2=float(c['s']),L2=float(c['f']['L']),off=float(c['off']),tw=float(c['tw']))
        rows.append(r)
    del F; gc.collect(); return rows
real=load('../data/checked.pkl'); ctl=load('../data/checked_decoy.pkl')
def mirror(rows):
    b=[r for r in rows if r['has']]; ok=[r for r in b if r['off']<6 and r['tw']<=5]; long=[r for r in b if min(r['L1'],r['L2'])>=28]; lo=[r for r in long if r['off']<6 and r['tw']<=5]
    return dict(checked=len(rows),with_second_fit=len(b),in_mirror_place=len(ok),share=len(ok)/len(b),both_contacts_28mm=len(long),of_those_in_mirror_place=len(lo),share_long=len(lo)/len(long),turn_ok_share=float(np.mean([r['tw']<=5 for r in b])))
out['mirror_test']=dict(real=mirror(real),control=mirror(ctl))
strict=lambda rows:[r for r in rows if r['has'] and r['off']<6 and r['tw']<=5 and min(r['L1'],r['L2'])>=28]
def band(rows,lo,hi,thr): return int(sum(lo<=min(r['L1'],r['L2'])<hi and r['e1']+r['e2']>thr for r in strict(rows)))
out['neutral_handwriting']={g:dict(over15=band(rows,0,1e9,15),over10=band(rows,0,1e9,10),between10and15=band(rows,0,1e9,10)-band(rows,0,1e9,15),
    contact_under45_over10=band(rows,28,45,10),contact_under45_over15=band(rows,28,45,15),contact_35to45_over10=band(rows,35,45,10),contact_45plus_over10=band(rows,45,1e9,10),max=float(max(r['e1']+r['e2'] for r in strict(rows)))) for g,rows in (('real',real),('control',ctl))}
t=next(r for r in real if {r['a'],r['b']}=={'u2116','u1547'}); out['u2116_u1547']=dict(first_face_neutral=t['e1'],second_face_neutral=t['e2'],control_first_face_neutral_above=int(sum(r['e1']>t['e1'] for r in ctl)),real_first_face_neutral_above_in_top3000=int(sum(r['e1']>t['e1'] for r in real)))
# real pairs failing the mirror test although total over 15 and 28 mm
out['real_over15_long_failing_mirror']=int(sum(1 for r in real if r['has'] and min(r['L1'],r['L2'])>=28 and r['s1']+r['s2']>15 and not(r['off']<6 and r['tw']<=5)))
# 4 fitted joins
by={r['k']:r for r in real}; fj=[]
for k in sorted(touch_in):
    r=by.get(k); fj.append(dict(pair='U %d + U %d'%k,second_face_checked=bool(r and r['has']),off_mm=r.get('off') if r else None,min_contact=min(r['L1'],r.get('L2',0)) if r and r['has'] else None,total=(r['s1']+r['s2']) if r and r['has'] else None,
        strict=bool(r and r['has'] and r['off']<6 and r['tw']<=5 and min(r['L1'],r['L2'])>=28 and r['s1']+r['s2']>15)))
out['fitted_joins']=fj; out['fitted_joins_passing_strict']=sum(f['strict'] for f in fj)
os.chdir('../paper'); json.dump(out,open('tables/extra.json','w'),indent=1)
for k,v in out.items(): print(k,json.dumps(v)[:900])
