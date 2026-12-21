"""Table: the pen stroke at the tear of U 2116 + U 1547 (front; line 5 of U 2116 = line 1 of U 1547), measured in the joined frame at 8 px/mm,
and the tail of the complete word in line 6 of U 1547 for comparison.
Set by eye: the column bands (x ranges) and the row windows. Computed: everything else, for two darkness thresholds (ink = darker than 0.55 or 0.70 of the paper).
A plain tail or bare stroke is followed along its left edge (teeth stand on the left). It ends where the left edge steps out from the bar's own left edge
by 0.5 mm (first widening) or by 1.5 mm (first clear tooth) on three rows running. Both lengths are given.
Run from paper/: ../.venv/bin/python tab_stroke.py -> prints, writes tables/stroke.json"""
import sys,os,json; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np,cv2,big
IA,MA,IB,MB=big.comp('u2116','u1547',1)     # A = U 2116, B = U 1547, at the placement the search chose
def rows(I,M,x0,x1,th):
    g=cv2.cvtColor(I,cv2.COLOR_BGR2GRAY).astype(float); paper=np.median(g[M]); ink=(g<th*paper)&M; S=ink[:,x0:x1]; w=S.sum(1)/8.
    lo=np.array([np.nonzero(r)[0].min()+x0 if r.any() else -1 for r in S]); return w,lo,M[:,x0:x1].sum(1)/8.
def run(lo,y0,step,base,out,need=3):
    """walk from row y0 in direction step while the stroke's left edge stays within `out` px of `base`; stop when it is further out on `need` rows running"""
    y=y0; k=0; last=y0
    while 0<y<len(lo)-1:
        if lo[y]<0: break
        if lo[y]<base-out: k+=1
        else: k=0; last=y
        if k>=need: break
        y+=step
    return last
out={}
for th in (.55,.70):
    r={}
    w,lo,pw=rows(IB,MB,1225,1300,th); end=int(np.nonzero(w[380:540]>0)[0].max())+380; base=np.median(lo[end-60:end-12]); a=run(lo,end-12,-1,base,4); b=run(lo,end-12,-1,base,12); z=np.nonzero(pw[end:end+40]==0)[0]
    r['whole_tail_mm']=[(end-a+1)/8,(end-b+1)/8]; r['whole_tail_rows']=[b,a,end]; r['whole_tail_end_to_crack_mm']=float(z[0])/8 if len(z) else None; r['whole_tail_width_last_mm']=float(np.median(w[end-8:end+1])); r['whole_tail_width_mid']=float(np.median(w[a:end-8]))
    w1,lo1,_=rows(IB,MB,525,600,th); e1=int(np.nonzero(w1[440:600]>0)[0].max())+440; base1=np.median(lo1[e1-36:e1-4]); a1=run(lo1,e1-4,-1,base1,4); b1=run(lo1,e1-4,-1,base1,12); r['cut_tail_mm']=[(e1-a1+1)/8,(e1-b1+1)/8]; r['cut_tail_rows']=[b1,a1,e1]; r['cut_tail_width']=float(np.median(w1[a1:e1+1]))
    w2,lo2,_=rows(IA,MA,560,625,th); s2=int(np.nonzero(w2[e1-16:e1+80]>0)[0][0])+e1-16; base2=np.median(lo2[s2+4:s2+36]); wid=run(lo2,s2+4,1,base2,4); tooth=run(lo2,s2+4,1,base2,12)
    r['bare_mm']=[(wid-s2+1)/8,(tooth-s2+1)/8]; r['bare_width']=float(np.median(w2[s2+4:wid])); r['bare_rows']=[s2,wid,tooth]
    r['gap_along_line_mm']=(s2-e1-1)/8; r['sideways_left_edge_mm']=float(base2-base1)/8
    r['across_tear_mm']=[(wid-a1+1)/8,(tooth-b1+1)/8]; out[f'ink<{th}']=r
    print(f"ink darker than {th} of paper (each length: to the first 0.5 mm widening / to the first 1.5 mm tooth):")
    print(f"  complete word (line 6): tail {r['whole_tail_mm'][0]:.1f} / {r['whole_tail_mm'][1]:.1f} mm, width {r['whole_tail_width_mid']:.1f} mm narrowing to {r['whole_tail_width_last_mm']:.1f} in its last mm; the paper ends (crack) {r['whole_tail_end_to_crack_mm']} mm after it")
    print(f"  at the tear: tail on U 1547 {r['cut_tail_mm'][0]:.1f} / {r['cut_tail_mm'][1]:.1f} mm (width {r['cut_tail_width']:.1f}); gap {r['gap_along_line_mm']:.2f} mm; left edges {r['sideways_left_edge_mm']:+.2f} mm apart sideways; bare stroke on U 2116 {r['bare_mm'][0]:.1f} / {r['bare_mm'][1]:.1f} mm (width {r['bare_width']:.1f})")
    print(f"  whole stroke across the tear: {r['across_tear_mm'][0]:.1f} / {r['across_tear_mm'][1]:.1f} mm")
# The complete word: the edge rule above is defeated by a brown stain beside the bar (it reads the stain as ink and stops early).
# Set by eye instead: the last tooth ends between rows 408 and 417, the ink ends at row 510 -> 11.6 to 12.8 mm. The tail ends less than 1 mm before a crack.
out['complete_word_by_eye']=dict(tail_rows=[[408,417],510],tail_mm=[(510-417)/8,(510-408)/8],note='edge rule fails on a stain; start of tail set by eye; ends 0.6 to 0.75 mm before a crack in the paper')
print('complete word, by eye: tail %.1f to %.1f mm; the automatic values printed above for the complete word are NOT used'%tuple(out['complete_word_by_eye']['tail_mm']))
os.chdir('../paper'); json.dump(out,open('tables/stroke.json','w'),indent=1)
