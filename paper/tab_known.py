"""Table: the strict pairs whose answer is known from the literature. Joins tables/strict_first.csv and tables/strict_cross.csv (computed from the search output)
with tables/known_labels.csv (written by hand from the catalogue text; quotes checked against the page text on 13 Dec 2026, see notes/methods-log.md).
Run from paper/: ../.venv/bin/python tab_known.py -> prints, writes tables/known.csv"""
import csv,collections
L=list(csv.DictReader(open('tables/known_labels.csv'))); S={}
for r in csv.DictReader(open('tables/strict_first.csv')): S[frozenset((r['a'],r['b'])),'same-side']=r
for r in csv.DictReader(open('tables/strict_cross.csv')): S[frozenset((r['a'],r['b'])),'cross-side']=r
out=[]
for l in L:
    r=S[frozenset((l['a'],l['b'])),l['search']]; out.append(dict(pair='U %d + U %s'%(int(l['a'][1:]),l['b'][1:].lstrip('0').replace('ae','a-e')),search=l['search'],total=r['total'],contact_mm=r['contact1_mm']+' / '+r['contact2_mm'],grade=l['grade'],source=l['source'],in_2008_key=l['in_2008_key'],training_role=l['training_role'],wording=l['wording'],note=l['note']))
w=csv.DictWriter(open('tables/known.csv','w',newline=''),fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
g=collections.Counter(o['grade'] for o in out); t=collections.Counter((o['grade']=='contradicted',o['training_role']) for o in out)
print(len(out),'strict pairs with an answer in the literature'); [print('  %2d  %s'%(v,k)) for k,v in g.most_common()]
right=[o for o in out if o['grade']!='contradicted']; print('right (same leaf, neighbours):',len(right),'| contradicted:',len(out)-len(right))
print('of the right ones: fitted as positives',sum(o['training_role']=='positive' for o in right),'| counted as negatives when the score was fitted',sum(o['training_role']=='negative' for o in right),'| not in the fitting data',sum(o['training_role']=='not in training' for o in right))
print('right ones in the 2008 key:',sum(o['in_2008_key']=='yes' for o in right)); print('distinct leaves among the right ones:',len({o['source'].split(' (')[0].split(';')[0] for o in right}))
