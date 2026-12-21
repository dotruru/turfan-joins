"""T4: small end-to-end smoke test on ten photos. It calls the scripts' own functions; no matching logic is rewritten here.
Run from release/code/tests:  ../../../.venv/bin/python test_smoke.py        (needs ../data with img/, pages.pkl, top.pkl, cross.pkl)

(a) cut the ten photos again: seg.pieces -> parts.look (weights from ../models/parts.pt) -> recut.finish -> recut.mirror.
    recut.py does this inside its `if __name__=='__main__'` block, so the few lines of glue between prep, look, finish and mirror
    are repeated here (marked GLUE); the multiprocessing pool is replaced by a plain loop.
(b) compare every re-cut piece with the stored piece of the same photo and component number in data/pages.pkl.
(c) stage-2 fit for U 2116 + U 1547 (side 1, side 2) and U 2670 side 1 + U 2478 side 2, on the pieces cut in (a), three ways:
    1. fine.measure at the stored placement (no search);
    2. fine.settle started from the stored placement, then fine.measure;
    3. from nothing: join2.stage1 for this one pair, then join2.close (= fine.prep, fine.settle, fine.measure), as join2.py, back.py and cross.py call them.
    The stage-1 placement itself is not stored anywhere (only the stage-1 score f['s1'] and the settled turn, x, y are), so 3. recomputes it.
Writes tests/smoke_result.json. Writes nothing in data/."""
import os,sys,time,json,pickle,gc,collections
HERE=os.path.dirname(os.path.abspath(__file__)); S=os.path.join(HERE,'..','scripts'); os.chdir(S); sys.path.insert(0,S)     # the scripts expect to run inside scripts/
import numpy as np,cv2,torch
import seg,feat,parts,recut,fine as F,join2,rescore
from back import rel
FILES=['u2116seite1.jpg','u2116seite2.jpg','u1547seite1.jpg','u1547seite2.jpg','u2478seite1.jpg','u2478seite2.jpg','u2670seite1.jpg','u2670seite2.jpg','u3579seite1.jpg','u3579seite2.jpg']
OUT={}; T0=time.time()
def say(*a): print(*a,flush=True)

# ---------- (a) re-cut ----------
t=time.time(); d0=parts.D; parts.D='../models/'; net=parts.load(); parts.D=d0          # the copied weights, loaded by parts.load itself
fs=[str(seg.D/'img'/f) for f in FILES]; P=[]; why=collections.Counter(); todo=[]
for f,d,w in map(recut.prep,fs):                                                       # GLUE: recut.py lines 48-53, one batch, no pool
    if d is None: why[w]+=1; continue
    q=d.pop('small')
    if q.shape[0]*q.shape[1]>4e6: why['huge']+=1; continue
    pr=parts.look(net,q); todo.append((f,d,[(pr[c]*255).astype(np.uint8) for c in (1,2)]))
for r in map(recut.finish,todo): P+=r; why['photos without a page']+=not r
recut.mirror(P)                                                                        # GLUE ends
say(f'(a) {len(FILES)} photos -> {len(P)} pieces, skipped {dict(why)}; device {parts.dev}; {time.time()-t:.1f} s')
OUT['a']=dict(photos=len(FILES),pieces=len(P),skipped=dict(why),device=parts.dev,seconds=round(time.time()-t,1))

# ---------- (b) against data/pages.pkl ----------
t=time.time(); PG=pickle.load(open('../data/pages.pkl','rb')); say(f'(b) pages.pkl loaded: {len(PG)} pieces, {time.time()-t:.0f} s')
want=set(FILES); old=[]
for p in PG:
    if p['file'] in want: q=dict(p); q['mate_id']=None if p['mate'] is None else (PG[p['mate']]['file'],int(PG[p['mate']]['k'])); old.append(q)
n_all=len(PG); del PG; gc.collect()
def canvas(p):
    """mask put back in the frame of the whole photo at 4 px/mm, for pieces whose boxes differ"""
    s=feat.R/p['scale']; W,H=p['size']; Z=np.zeros((round(H*s)+8,round(W*s)+8),bool); x,y=round(p['box'][0]*s),round(p['box'][1]*s); m=p['mask']; h,w=min(m.shape[0],Z.shape[0]-y),min(m.shape[1],Z.shape[1]-x); Z[y:y+h,x:x+w]=m[:h,:w]; return Z
def iou(a,b): return float((a&b).sum()/max(1,(a|b).sum()))
byk={(p['file'],int(p['k'])):p for p in old}; rows=[]; seen=set()
for i,p in enumerate(P):
    key=(p['file'],int(p['k'])); o=byk.get(key); r=dict(file=p['file'],k=int(p['k']),box=[int(v) for v in p['box']],shape=list(p['mask'].shape),area_mm2=round(p['area'],1))
    if o is None: r.update(stored='NO STORED PIECE WITH THIS NUMBER',iou=None)
    else:
        seen.add(key); same=p['mask'].shape==o['mask'].shape and tuple(int(v) for v in p['box'])==tuple(int(v) for v in o['box'])
        mate=None if p['mate'] is None else (P[p['mate']]['file'],int(P[p['mate']]['k']))
        r.update(stored_box=[int(v) for v in o['box']],same_box=bool(same),iou=iou(p['mask'],o['mask']) if same else iou(canvas(p),canvas(o)),mask_px_differ=int((p['mask']!=o['mask']).sum()) if same else None,
                 ink_max_diff=int(np.abs(p['ink'].astype(int)-o['ink'].astype(int)).max()) if same else None,area_stored=round(o['area'],1),sure=[round(p['sure'],4),round(o['sure'],4)],
                 both=[None if p['both'] is None else round(p['both'],4),None if o['both'] is None else round(o['both'],4)],same_mate=mate==o['mate_id'],scale=[float(p['scale']),float(o['scale'])],ang=[int(p['ang']),int(o['ang'])])
    rows.append(r)
    say(f"   {r['file']:18s} piece {r['k']} box {r['box']} area {r['area_mm2']:7.1f} mm2 | IoU with stored {r['iou'] if r['iou'] is None else round(r['iou'],4)} | "+(r.get('stored') or f"same box {r['same_box']}, mask pixels that differ {r['mask_px_differ']}, largest ink difference {r['ink_max_diff']}, sure {r['sure']}, both {r['both']}, same mate {r['same_mate']}"))
miss=[k for k in byk if k not in seen]; say(f'   stored pieces of these photos: {len(old)} (of {n_all} in pages.pkl); re-cut: {len(P)}; stored but not re-cut: {miss}')
OUT['b']=dict(pieces=rows,stored=len(old),stored_not_recut=[list(k) for k in miss],min_iou=min((r['iou'] for r in rows if r['iou'] is not None),default=None))

# ---------- (c) stage 2 ----------
new={(p['file'],int(p['k'])):p for p in P}
class Serial:                                                                          # stands in for the multiprocessing pool that stage1 and close expect
    def map(self,f,it,chunk=None): return [f(x) for x in it]
    def imap_unordered(self,f,it,chunk=None): return (f(x) for x in it)
m,mu,sd=pickle.load(open('../models/real_model.pkl','rb'))
def score(f,h): return float(m.decision_function(((np.array([rescore.feat(dict(f=f,hand=None))+[h]])-mu)/sd))[0])    # the expression of cross.py line 23 and back.py line 24
g=lambda p:(p['mask'],p['ink'].astype(np.float32)/255)
KEYS=('L','gap','ov','strokes','merit')
def fit(tag,sa,sb,o):
    """sa, sb: the stored pieces of the fixed and the moved fragment; o: the stored result (turn, x, y, f, s, hand)"""
    a=new.get((sa['file'],int(sa['k']))); b=new.get((sb['file'],int(sb['k']))); src='pieces cut in (a)'
    if a is None or b is None: a,b,src=sa,sb,'STORED pieces (no re-cut piece with this number)'
    h=o['hand'][0] if o.get('hand') else .9; st=dict(s1=float(o['f']['s1']),turn=float(o['turn']),x=float(o['x']),y=float(o['y']),s=float(o['s']),**{k:float(o['f'][k]) for k in KEYS}); R=dict(tag=tag,pieces=src,stored=st)
    PA=F.prep(*g(a),0.); B=F.prep(*g(b),st['turn'])
    f1=F.measure(PA,B,st['x'],st['y']); R['at_stored_placement']=None if f1 is None else dict(turn=st['turn'],x=st['x'],y=st['y'],s=score(dict(f1,s1=st['s1']),h),**{k:float(f1[k]) for k in KEYS})
    B2,dd,x,y,v=F.settle(PA,*g(b),st['turn'],st['x']+B['m'].shape[1]/2,st['y']+B['m'].shape[0]/2); f2=F.measure(PA,B2,x,y)
    R['settled_from_stored']=None if f2 is None else dict(turn=float(dd),x=float(x),y=float(y),s=score(f2,h),**{k:float(f2[k]) for k in KEYS})
    pool=Serial(); I,J=np.array([0]),np.array([1]); best,Tr=join2.stage1([a,b],I,J,pool,False); res=join2.close([a,b],I,J,best,Tr,pool); R['stage1']=dict(score=float(best[0]),turn=float(Tr[0][0]),tx=float(Tr[0][1]),ty=float(Tr[0][2]))
    if res: n,dd3,x3,y3,f3=res[0]; R['from_nothing']=dict(s1=float(f3['s1']),turn=float(dd3),x=float(x3),y=float(y3),s=score(f3,h),**{k:float(f3[k]) for k in KEYS}); R['_pose']=(a,b,(dd3,x3,y3))
    else: R['from_nothing']=None
    say(f'\n   {tag}  [{src}]')
    say('      %-34s %7s %6s %8s %8s %8s %6s %7s %7s %7s %7s'%('','stage1','turn','x','y','contact','gap','overlap','strokes','merit','score'))
    for nm,k in (('stored in the search output','stored'),('1. measured at the stored placement','at_stored_placement'),('2. settled again from stored','settled_from_stored'),('3. stage 1 + stage 2 from nothing','from_nothing')):
        z=R[k]
        if z is None: say('      %-34s no contact run found'%nm); continue
        say('      %-34s %7s %+6.1f %8.1f %8.1f %8.2f %+6.2f %7.2f %7d %7.1f %+7.2f'%(nm,'%.2f'%z['s1'] if 's1' in z else '',z['turn'],z['x'],z['y'],z['L'],z['gap'],z['ov'],z['strokes'],z['merit'],z['s']))
    say('      units: turn deg; x, y in px at 4 px/mm (place of the moved piece in the frame of the fixed one); contact mm; gap mm; overlap mm2')
    return R
t=time.time(); T=pickle.load(open('../data/top.pkl','rb')); tt=next(x for x in T if (x['a'],x['b'])==('u2116','u1547')); o=tt['o']; del T
say('(c) stage-2 fits'); C=[]
r1=fit('U 2116 + U 1547, side 1 (first search, front)',tt['A1'],tt['B1'],o); r2=fit('U 2116 + U 1547, side 2 (second-face check of back.py)',tt['A2'],tt['B2'],dict(o['back'],hand=o['hand']))
if r1.get('_pose') and r2.get('_pose'):                                                # the mirror-place test, as back.py lines 23 and 30
    u=rel(*r1['_pose']); v=rel(*r2['_pose']); q=[float(np.hypot(v[0]+u[0],v[1]-u[1])),float(np.hypot(v[0]-u[0],v[1]+u[1]))]; off=min(q); tw=abs(r2['_pose'][2][0]+r1['_pose'][2][0])
    r2['mirror']=dict(off_mm=off,turn_diff=float(tw),over='side' if q[0]<q[1] else 'top',stored_off_mm=float(o['back']['off']),stored_turn_diff=float(o['back']['tw']),stored_over=o['back']['over'],total=r1['from_nothing']['s']+r2['from_nothing']['s'],stored_total=float(o['tot']))
    say(f"\n   mirror-place test from the two new fits: second face {off:.2f} mm off (stored {o['back']['off']:.2f}), turn difference {tw:.1f} (stored {o['back']['tw']:.1f}), flip over {r2['mirror']['over']} (stored {o['back']['over']}); total {r2['mirror']['total']:.2f} (stored {o['tot']:.2f})")
Fc=pickle.load(open('../data/cross.pkl','rb')); oc=max((x for x in Fc['strong'] if (x['a'],x['sa'],x['b'],x['sb'])==('u2670',1,'u2478',2)),key=lambda x:x['tot']); pa,pb=Fc['pieces'][oc['i']],Fc['pieces'][oc['j']]; del Fc
r3=fit('U 2670 side 1 + U 2478 side 2 (cross-side search)',pa,pb,oc)
for r in (r1,r2,r3): r.pop('_pose',None); C.append(r)
# largest difference between the stored numbers and each recomputation, over stage-1 score, turn, x, y, contact, gap, overlap, strokes, merit, score
for r in C:
    r['max_abs_diff']={k:(None if r[k] is None else max(abs(r[k][q]-r['stored'][q]) for q in r[k])) for k in ('at_stored_placement','settled_from_stored','from_nothing')}; say(f"   largest difference from the stored numbers, {r['tag']}: {r['max_abs_diff']}")
# control: the same code on two pieces that are not a pair (handwriting feature set to .9, as stack4.py does)
pool=Serial(); a,b=new[('u2116seite1.jpg',1)],new[('u2670seite1.jpg',1)]; I,J=np.array([0]),np.array([1]); best,Tr=join2.stage1([a,b],I,J,pool,False); res=join2.close([a,b],I,J,best,Tr,pool)
OUT['control']=dict(pair='u2116 side 1 + u2670 side 1',stage1=float(best[0]),result=None if not res else dict(turn=float(res[0][1]),x=float(res[0][2]),y=float(res[0][3]),s=score(res[0][4],.9),**{k:float(res[0][4][k]) for k in KEYS}))
say('   control, not a pair (U 2116 side 1 + U 2670 side 1): stage-1 score %.2f; '%best[0]+('no contact run' if not res else 'turn %+.1f, contact %.2f mm, gap %+.2f, overlap %.2f mm2, strokes %d, merit %.1f, score %+.2f'%(res[0][1],res[0][4]['L'],res[0][4]['gap'],res[0][4]['ov'],res[0][4]['strokes'],res[0][4]['merit'],OUT['control']['result']['s'])))
OUT['c']=C; OUT['seconds_total']=round(time.time()-T0,1); say(f'\n(c) {time.time()-t:.0f} s; all {time.time()-T0:.0f} s')
json.dump(OUT,open(os.path.join(HERE,'smoke_result.json'),'w'),indent=1,default=float)
