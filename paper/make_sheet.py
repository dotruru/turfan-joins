"""The spreadsheet for specialists: every candidate join, every strict pair with a known answer, and the pairs just under the cut-off.
Numbers come from tables/strict_first.csv, strict_cross.csv, circle.json, slim.json (all computed from the search output); catalogue notes are written by hand below.
Run from paper/: ../.venv/bin/python make_sheet.py -> ../release-v2/candidates.xlsx and three CSV files"""
import csv,json,re
from openpyxl import Workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter
IM=json.load(open('../data/images.json')); B='https://turfan.bbaw.de/dta/u/'
Q={'u2478':'00028617','u2670':'00028811','u3579':'00029879','u2116':'00028255','u1547':'00027619','u1314':'00027347','u1315':'00027348','u5393':'00031804','u6144':'00032584'}
def nice(n): m=re.match(r'u0*(\d+)(.*)',n); return 'U '+m.group(1)+({'ae':'a-e'}.get(m.group(2),m.group(2)))
def photo(n,side):
    f=[f for f in IM if re.fullmatch(n+r'(seite%d|%s)\.jpg'%(side,'recto' if side==1 else 'verso'),f)]; assert len(f)==1,(n,side,f); return f[0]
def links(n): return ' ; '.join(B+'images/'+photo(n,s) for s in (1,2))
def qal(*ns): return ' ; '.join('%s: https://qalamos.net/receive/DE2458Book_manuscript_%s'%(nice(n),Q[n]) for n in ns if n in Q)
F={frozenset((r['a'],r['b'])):r for r in csv.DictReader(open('tables/strict_first.csv'))}
X={frozenset((r['a'],r['b'])):r for r in csv.DictReader(open('tables/strict_cross.csv'))}
C=json.load(open('tables/circle.json'))
def row(a,b,**k):
    key=frozenset((a,b)); r=F.get(key) or X.get(key); cross=key in X and key not in F
    if r:
        a,b=r['a'],r['b']; sa,sb=(int(r['side_a']),int(r['side_b'])) if cross else (1,1)
        d=dict(total=float(r['total']),s1=float(r['s_face1']),s2=float(r['s_face2']),c1=float(r['contact1_mm']),c2=float(r['contact2_mm']),off=float(r['second_face_off_mm']),hand=int(r['hand_place']),strict='yes')
    else: sa,sb=k.pop('sides'); d=k.pop('nums')
    f1='%s + %s'%(photo(a,sa),photo(b,sb)); f2='%s + %s'%(photo(a,3-sa),photo(b,3-sb))
    return dict(pieces=nice(a)+' + '+nice(b),search='side 1 with side 2' if cross or not r else 'same sides',face_1_photos=f1,face_2_photos=f2,total_score=d['total'],score_face_1=d['s1'],score_face_2=d['s2'],contact_mm_face_1=d['c1'],contact_mm_face_2=d['c2'],second_face_off_mm=d['off'],handwriting_place=d.get('hand',''),passes_strict_rule=d['strict'],
                status=k.get('status',''),catalogue=k.get('cat',''),what_supports_it=k.get('pro',''),doubts=k.get('con',''),what_to_check=k.get('check',''),qalamos=qal(a,b),photo_links_a=links(a),photo_links_b=links(b),right_wrong=k.get('verdict',''),verdict_from=k.get('by',''),comment=k.get('comment',''))
p2=C['pair2']
CAND=[
 row('u2116','u1547',status='MAIN candidate 1',cat='U 1547: VOHD 13,13 no. 045 (Raschmann 2000), Golden Light Sutra, chapter 2, manuscript B 9; ed. Zieme, BT XVIII (1996). U 2116: KOHD digital record 00001611, "Unidentifizierter buddhistischer Text". No partner named in either.',
     pro='Edges fit on both faces. The catalogue readings of U 2116 and Zieme\'s of U 1547 follow the order of the Chinese (T 665, 404c11-19) across the two pieces on both faces. A pen stroke runs across the tear in line 5 of the front. Layout agrees with the sister leaf Mainz 1011 + U 1449 + U 1998 (VOHD 13,15 no. 725).',
     con='The letters at the tear have not been read; the record reads that line "///[ ] ärdini[g". The record of U 2116 sees a right margin and no ruling; the red circle is not visible on U 2116 on the photo. Text lines about 2 degrees off parallel at the fitted pose. The stroke is partly why the search found the pair.',
     check='U 2116 Seite 1, line 5, from the torn edge to "ärdini": is the first stroke the end of a final t, and is anything written between it and "ärdini"? Compare the whole "tört" in U 1547 recto line 6. Then the blank strip of U 2116: any red arc or line?'),
 row('u2670','u2478',status='MAIN candidate 2, first tear',cat='U 2478: KOHD digital record 00001857 (Raschmann), "[Buddhistischer Text]", find mark T II 605; describes parts of the string-hole circle at the break edge. U 2670: Qalamos stub, find mark T II D 537. No partner named.',
     pro='Edges fit on both faces. The two arcs of a thin drawn circle lie on one circle of 29 to 29.5 mm. The ruled top line runs across the tear as one straight line. The last line of U 2670 crosses the tear twice.',
     con='No reading across the tear exists. Every leaf of such a book has circle and ruling in the same place; a neighbouring leaf torn in the same stack would fit as well. Find marks differ: T II 605 (U 2478, on the glass label only) and T II D 537 (U 2670). The circle fit confirms the placement to 1 to 2 mm, not better.',
     check='U 2478 Seite 1 line 5 is read "[ ]KLʾR : (P) [ b]urhan" with its beginning missing. In the join the beginning stands on U 2670 seite 2. Does it read on?'),
 row('u3579','u2670',sides=(1,2),nums=dict(total=p2['s'][0]+p2['s'][1],s1=p2['s'][0],s2=p2['s'][1],c1=p2['L'][0],c2=p2['L'][1],off=p2['off'],strict='no: contact on one face is 23 mm, under the 28 mm minimum'),status='MAIN candidate 2, second tear',cat='U 3579: Qalamos stub, no find mark, not in any catalogue volume opened. U 2670: as above.',
     pro='The circle fitted to the other two pieces predicts where the line must be on U 3579; the darkest thin line there lies +0.3 mm and 0.0 mm from it on the two faces. Placed by outline alone U 3579 lands in the same place. Four lines of U 2670 run on into U 3579.',
     con='Below the strict cut-off; I saw it only when listing rivals of U 2670. Paper of U 3579 looks greyer on the photo: the hue difference is matched by the ruler in the same photo, the lightness difference is not. Sideways step of the lines at the tear up to 1.4 mm on one face and 3.8 mm on the other. Stack question as above.',
     check='The four lines that run from U 2670 into U 3579, on either face. Paper colour and thickness on the originals.'),
 row('u1349','u1313',verdict='wrong',by='a specialist, December 2026',comment='Find marks from two places; paper, scribes and passages differ; the lines do not read on.',status='rejected by a specialist',cat='VOHD 13,24 nos. 352 and 329, both in section 2.2.3.4 (unidentified, unplaced fragments of the Faxiang compendium); no join recorded.',pro='Five text lines appear to run across the tear in line. Red margin lines 185 to 186 mm apart in the join; catalogue text height of this book 18.0 to 19.3 cm.',con='Find marks differ (T I; glass sticker T II Xant.). Paper yellowish against brownish. Lines 1.8 degrees off parallel. Neighbouring leaf cannot be excluded.',check=''),
 row('u1315','u1314',verdict='wrong',by='a specialist, December 2026',comment='Paper colours differ on the originals; the hands differ; line lengths do not fit; both pieces have a true leaf edge.',status='rejected by a specialist',cat='VOHD 13,24 nos. 331 and 330, both in section 2.2.3.4 (unidentified, unplaced fragments of the Faxiang compendium); no join recorded.',pro='In the fit the line the catalogue prints as "ikinti T/[" (U 1315 A line 6) is continued by the line it prints as "t]ugum až[un" (U 1314 B line 1).',con='On one face the text lines step 3 to 4 mm sideways at the tear. Paper yellowish against beige.',check=''),
 row('u6144','u5393',status='weaker candidate',cat='U 5393: KOHD digital record 00000922, "[Buddhistischer Erzähltext]", find mark T I alpha. U 6144: Qalamos stub.',pro='Three text lines appear to run on within 1.5 mm on both faces; the red margin line within 2 mm.',con='The two faces were fitted 3.6 mm apart. Burn traces: possibly a stack.',check='Read the three lines across the tear.'),
 row('u4412','u4359',status='weaker candidate (block print)',cat='VOHD 13,19 (Yakup and Knüppel 2007) nos. 184 and 151, Aparimitāyus-sūtra. Neither entry names the other. Both pieces are edited in Yakup 2016 (BT 36), not seen.',pro='Line spacing 1.9 cm and margin 2.9 cm agree. (The assistant\'s comparison with complete copies, nos. 233 and 149, puts the line ends in consecutive lines of one verse; not checked by a reader.)',con='Two prints from one block share all of this. Only the edge fit says one leaf.',check='BT 36 (Yakup 2016), concordances.'),
 row('u4058','u4012',status='weaker candidate (block print)',cat='VOHD 13,19 nos. 169 and 123. U 4058 "nicht genau zu bestimmen". Both pieces are edited in Yakup 2016 (BT 36), not seen.',pro='The catalogue prints U 4012 line 1 as ending "tınl(ı)g[-lar" and U 4058 line 1 as "[ ] l\'r bo ["; whether one continues the other has not been read. Same line spacing, find mark T I on both.',con='"yedärü yoka[du" (U 4058 line 3) not placed.',check='Lines 3 and 4 across the join; BT 36.'),
 row('u4366','u4226',status='the catalogue speaks against (block print)',cat='VOHD 13,19 nos. 179 and 145.',pro='Edges on both sides of the sheet.',con='The catalogue puts U 4366 at an earlier passage. Line spacing 1.8 against 1.7 cm.',check='BT 36.'),
 row('u4228','u4056',status='the catalogue speaks against (block print)',cat='VOHD 13,19 nos. 8 and 11, Sitātapatrā-dhāraṇī. Each entry names the other as a "zeilengleiche Parallele" (another copy).',pro='A top and a middle piece of one page would also carry the same lines.',con='Line spacing 1.7 against about 1.9 cm; glass labels T II T 637 and T I 665.',check='Whether the two are one sheet or two copies.'),
 row('u5119','u5127',verdict='right',by='a specialist, December 2026, by reading across the tear',comment='U 5119 is the upper part. Its line 4 runs on into line 2 of U 5127 ("birök" + "kim"); "ik" in its line 5 is completed on U 5127.',status='CONFIRMED by a specialist',cat='U 5119: KOHD digital record 00001028, unidentified Buddhist text, one side written; ed. Uzunkaya 2023 without a partner. U 5127: VOHD 13,12 no. 524, a piece of the Saddharmapuṇḍarīka-sūtra, written on one side, identification Oda (2000) p. 136.',pro='Long contact on the written face. If U 5127 is rightly identified, U 5119 belongs to the same leaf of the Lotus Sutra.',con='One side is blank, so the second face confirms the outline only.',check=''),
 row('u5748','u5741',status='weaker candidate',cat='Neither found in any source opened. Both carry find mark T II Y 18.',pro='Same find mark; long contact.',con='Lines 2.75 degrees off parallel by one method, 1.2 by another.',check='Read across the tear.'),
 row('u2829','u2891',status='weaker candidate',cat='Neither found. Both carry find mark T II S 32a.',pro='Same find mark.',con='Contact on one face only 32 mm.',check='Read across the tear.'),
 row('u3810','u3780',status='weaker candidate',cat='Neither found. Possibly Maitrisimit, Sängim manuscript (by labels only); VOHD 13,11 not opened.',pro='Edges and both faces.',con='Not identified.',check='VOHD 13,11 (Laut and Wilkens 2017).'),
 row('u2671','u3033',status='weaker candidate, weak',cat='Neither found. Glass labels T II D 541 and T II T 1758 (two sites, if read rightly).',pro='Edges and both faces; red writing on both.',con='Short contact (34 mm); labels from two sites.',check='Find marks on the originals.'),
 row('u3738','u3709',status='weaker candidate, weak',cat='Neither found. Glass labels "S 2 B No 300" and "T II S 2 B No 318".',pro='Edges and both faces.',con='Text lines 4 degrees apart on one face.',check=''),
 row('u6560','u0764',status='weaker candidate, weak',cat='U 764: KOHD digital record 00001195, unidentified Buddhist text, leaf 48, T II S 32a. U 6560: not found.',pro='Edges and both faces.',con='Short contact (29 / 30 mm); total exactly at the cut-off; paper colours differ.',check=''),
 row('u4877','u4849',status='the catalogue speaks against; NOT claimed',cat='KOHD digital record 00001237 (Raschmann): the cataloguer considered this join and set it aside ("kann wohl ... ausgeschlossen werden").',pro='Edges fit along 81 / 102 mm.',con='The leaves of this book are torn along the same line: U 4877 also fits U 4850 mirrored. The cataloguer doubts it on the shape of a letter.',check=''),
 row('u3064','u4850',status='NOT claimed',cat='Same manuscript as the row above. U 3064 not found.',pro='Edges and both faces.',con='Same stack tear as the row above.',check=''),
]
KN=[]
for l in csv.DictReader(open('tables/known.csv')): KN.append(dict(pieces=l['pair'],search=l['search'],total_score=float(l['total']),contact_mm=l['contact_mm'],answer='WRONG' if l['grade']=='contradicted' else 'right',catalogue_wording_grade=l['grade'],source=l['source'],quoted=l['wording'],in_2008_concordance=l['in_2008_key'],role_when_score_was_fitted=l['training_role'],note=l['note'],right_wrong='',comment=''))
S=json.load(open('tables/slim.json')); NEAR=[]
def strictish(r,lo,hi):
    c=r.get('back'); 
    return c and c['off']<6 and c['tw']<=5 and min(r['f']['L'],c['f']['L'])>=28 and lo<r['s']+c['s']<=hi
def near(rows,cross):
    seen=set()
    for r in sorted(rows,key=lambda r:-(r['s']+(r['back']['s'] if r.get('back') else -99))):
        if strictish(r,10,15):
            k=frozenset((r['a'],r['b']))
            if k in seen: continue
            seen.add(k); NEAR.append(dict(pieces=nice(r['a'])+' + '+nice(r['b']),search='side 1 with side 2' if cross else 'same sides',total_score=round(r['s']+r['back']['s'],1),contact_mm='%d / %d'%(round(r['f']['L']),round(r['back']['f']['L'])),second_face_off_mm=round(r['back']['off'],1),examined='no',right_wrong='',comment=''))
near(S['first']['rows'],False); near(S['cross']['strong'],True)
EXPL=[('pieces','Shelf numbers as in the Digital Turfan Archive (Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin - Preussischer Kulturbesitz, Orientabteilung).'),
 ('search','"same sides": seite1 with seite1 and seite2 with seite2. "side 1 with side 2": seite1 of one piece with seite2 of the other (the archive does not always photograph the same face as seite1).'),
 ('face_1_photos / face_2_photos','The two photographs fitted together on each face (file names of the archive).'),
 ('total_score, score_face_1, score_face_2','Output of the scoring formula for each face, and their sum. The formula was fitted on known joins; the strict rule asks for a sum over 15. A score is not a probability.'),
 ('contact_mm','Length along which the two outlines follow each other (within 1 mm), on each face.'),
 ('second_face_off_mm','How far the fit on the second face lies from the mirror image of the fit on the first face. Under 6 mm is required.'),
 ('handwriting_place','Place of the partner among all shelf numbers ordered by handwriting similarity to this piece (1 = most similar). Only the first 100 were searched.'),
 ('passes_strict_rule','Second face within 6 mm and 5 degrees of the mirror place, contact at least 28 mm on both faces, sum of scores over 15.'),
 ('status','MAIN candidate, weaker candidate, confirmed, rejected, or NOT claimed. A specialist has judged three rows (one right, two wrong). Every other row is a candidate join only: nobody has read the text across the tear, and a neighbouring leaf torn in the same stack fits just as well.'),
 ('catalogue','What I found in the catalogue volumes and records I could open (VOHD 13,12-13,24 on disk, 1,446 archived KOHD digital records, Qalamos read by hand for nine pieces on 13 Dec 2026). "Not found" does not mean unpublished.'),
 ('right_wrong, verdict_from, comment','Verdicts received so far. Empty where there is none.'),
 ('sheet "known pairs"','The 20 strict pairs whose answer is in the literature: 18 right, 2 wrong. "quoted" is the catalogue wording the label rests on.'),
 ('sheet "under the cut-off"','Pairs that hold on both faces with a sum between 10 and 15. Not examined.')]
wb=Workbook(); head=Font(bold=True); fill=PatternFill('solid',fgColor='EEEEEE'); wrap=Alignment(wrap_text=True,vertical='top')
def sheet(ws,rows,widths):
    cols=list(rows[0]); ws.append(cols)
    for r in rows: ws.append([round(r[c],1) if isinstance(r[c],float) else r[c] for c in cols])
    for i,c in enumerate(cols,1):
        ws.cell(1,i).font=head; ws.cell(1,i).fill=fill; ws.column_dimensions[get_column_letter(i)].width=widths.get(c,14)
    for row in ws.iter_rows(min_row=1):
        for c in row: c.alignment=wrap
    ws.freeze_panes='B2'
W={'pieces':22,'face_1_photos':30,'face_2_photos':30,'status':24,'catalogue':60,'what_supports_it':60,'doubts':60,'what_to_check':50,'qalamos':40,'photo_links_a':46,'photo_links_b':46,'comment':40,'source':40,'quoted':60,'note':40,'catalogue_wording_grade':28,'passes_strict_rule':20}
ws=wb.active; ws.title='candidates'; sheet(ws,CAND,W); sheet(wb.create_sheet('known pairs'),KN,W); sheet(wb.create_sheet('under the cut-off'),NEAR,W)
ws=wb.create_sheet('columns explained'); ws.append(['column','meaning'])
for a,b in EXPL: ws.append([a,b])
ws.column_dimensions['A'].width=34; ws.column_dimensions['B'].width=120
for row in ws.iter_rows():
    for c in row: c.alignment=wrap
ws['A1'].font=head; ws['B1'].font=head
wb.save('../release-v2/candidates.xlsx')
for nm,rows in (('candidates',CAND),('known-pairs',KN),('under-the-cut-off',NEAR)):
    w=csv.DictWriter(open('../release-v2/%s.csv'%nm,'w',newline=''),fieldnames=list(rows[0])); w.writeheader(); w.writerows([{k:(round(v,1) if isinstance(v,float) else v) for k,v in r.items()} for r in rows])
print(len(CAND),'candidate rows;',len(KN),'known pairs;',len(NEAR),'under the cut-off:',[r['pieces']+' %.1f'%r['total_score'] for r in NEAR])
