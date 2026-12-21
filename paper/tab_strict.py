"""Table: pairs that pass the strict rule, in the first search, the control run and the cross-side search.
Rule (strong.py): second face within 6 mm of the mirror place, turn difference <= 5 deg, contact >= 28 mm on both faces; total = s(face 1) + s(face 2); strict = total > 15.
Reads tables/slim.json. Writes tables/strict_first.csv, strict_cross.csv, and prints counts."""
import json,csv,re
S=json.load(open('tables/slim.json'))
def holds(r): c=r['back']; return bool(c) and c['off']<6 and c['tw']<=5 and min(r['f']['L'],c['f']['L'])>=28
def tot(r): return r['s']+r['back']['s']
res={}
for name in ('first','control'):
    R=S[name]['rows']; H=[r for r in R if holds(r)]; st=sorted([r for r in H if tot(r)>15],key=lambda r:-tot(r)); res[name]=st
    print(f"{name}: {len(R)} pairs checked on the second face; {sum(1 for r in R if r['back'])} got a second-face fit; {len(H)} hold on both faces; {len(st)} with total > 15; highest total among holding pairs: {max(tot(r) for r in H):.1f}")
    for t in (15,12,10,8,5): print(f"   total > {t}: {sum(tot(r)>t for r in H)}")
w=csv.writer(open('tables/strict_first.csv','w')); w.writerow('rank a b total s_face1 s_face2 contact1_mm contact2_mm second_face_off_mm turn_diff_deg flip hand_cos hand_place in_2008_key'.split())
for n,r in enumerate(res['first'],1): c=r['back']; w.writerow([n,r['a'],r['b'],round(tot(r),1),round(r['s'],1),round(c['s'],1),round(r['f']['L']),round(c['f']['L']),round(c['off'],1),c['tw'],c['over'],round(r['hand'][0],3) if r['hand'] else '',r['hand'][1]+1 if r['hand'] else '',int(r['known'])])
for n,r in enumerate(res['first'],1): c=r['back']; print(n,r['a'],r['b'],round(tot(r),1),'=',round(r['s'],1),'+',round(c['s'],1),'| L',round(r['f']['L']),round(c['f']['L']),'| off',round(c['off'],1),'| KNOWN' if r['known'] else '')
# cross-side: 'strong' holds both orderings of a pair; keep the better
C=S['cross']; best={}
for r in C['strong']:
    k=tuple(sorted((r['a'],r['b'])))
    if k not in best or r['tot']>best[k]['tot']: best[k]=r
B=sorted(best.values(),key=lambda r:-r['tot']); st=[r for r in B if r['tot']>15]
print(f"cross: {C['n_measured']} pairs measured closely; {len(C['strong'])} entries / {len(B)} distinct pairs hold on both faces; {len(st)} with total > 15")
assert all(holds(r) for r in C['strong']), 'some cross strong entries break the rule'
assert all(abs(r['tot']-tot(r))<1e-6 for r in C['strong'])
w=csv.writer(open('tables/strict_cross.csv','w')); w.writerow('rank a side_a b side_b total s_face1 s_face2 contact1_mm contact2_mm second_face_off_mm turn_diff_deg flip hand_place'.split())
for n,r in enumerate(st,1): c=r['back']; w.writerow([n,r['a'],r['sa'],r['b'],r['sb'],round(r['tot'],1),round(r['s'],1),round(c['s'],1),round(r['f']['L']),round(c['f']['L']),round(c['off'],1),c['tw'],c['over'],r['hand'][1]]); print(n,r['a'],'s',r['sa'],'+',r['b'],'s',r['sb'],round(r['tot'],1),'=',round(r['s'],1),'+',round(c['s'],1),'| L',round(r['f']['L']),round(c['f']['L']),'| off',round(c['off'],1),c['over'])
print('below the cut, 10 to 15:',[(r['a'],r['b'],round(r['tot'],1)) for r in B if 10<r['tot']<=15])
