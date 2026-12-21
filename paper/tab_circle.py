"""Table: the drawn circle on U 2478 + U 2670 + U 3579, recomputed from the search output and the photos.
Run from paper/:  ../.venv/bin/python tab_circle.py   -> prints, and writes tables/circle.json
Uses the project's own modules in ../scripts (three, circlefit, ring, pieces, fillmask, fine). Nothing here was used by the search."""
import sys,os,json,pickle; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np,cv2
import three,crossview,pieces,fillmask,circlefit as cf,ring,fine as F
from scipy import ndimage as nd
OUT={}
Fc=pickle.load(open('../data/cross.pkl','rb')); P={n:fillmask.fixed(p) for n,p in pieces.load({'u2670','u2478','u3579'}).items()}
o1=crossview.strict(Fc,15.)[2]; assert {o1['a'],o1['b']}=={'u2670','u2478'}; b1=dict(o1['back'],a=o1['a'],b=o1['b'])
C2=[o for o in Fc['out'] if {o['a'],o['b']}=={'u3579','u2670'} and o.get('back')]; o2=max(C2,key=lambda o:o['s']); b2=dict(o2['back'],a=o2['a'],b=o2['b'])
print('pair 1:',o1['a'],'side',o1['sa'],'+',o1['b'],'side',o1['sb'],'scores %.1f + %.1f, contact %.0f / %.0f mm, second face %.1f mm from mirror place, flip %s'%(o1['s'],b1['s'],o1['f']['L'],b1['f']['L'],b1['off'],b1['over']))
print('pair 2:',o2['a'],'side',o2['sa'],'+',o2['b'],'side',o2['sb'],'scores %.1f + %.1f, contact %.0f / %.0f mm, second face %.1f mm from mirror place, flip %s, turn diff %.1f'%(o2['s'],b2['s'],o2['f']['L'],b2['f']['L'],b2['off'],b2['over'],b2['tw']))
OUT['pair1']=dict(s=[o1['s'],b1['s']],L=[o1['f']['L'],b1['f']['L']],off=b1['off']); OUT['pair2']=dict(s=[o2['s'],b2['s']],L=[o2['f']['L'],b2['f']['L']],off=b2['off'],n_entries=len(C2))
same=(o1['sa'] if o1['a']=='u2670' else o1['sb'])==(o2['sa'] if o2['a']=='u2670' else o2['sb'])
faces=((o1 if same else b1,o2),(b1 if same else o1,b2))
def rms(pts,c): return float(np.sqrt(np.mean((np.hypot(pts[:,0]-c[0],pts[:,1]-c[1])-c[2])**2)))/8
def assemble(p1,p2):
    L1,I3,M3,iou,ang=three.three(P,p1,p2,'u2670'); IA,MA,IB,MB=L1; pc={p1['a']:(IA,MA),p1['b']:(IB,MB),'u3579':(I3,M3)}
    D=np.maximum.reduce([nd.distance_transform_edt(~m) for _,m in pc.values()]); yx=np.unravel_index(np.argmin(D),D.shape); return pc,(yx[1],yx[0]),iou
def controls(pc,c):
    z=[]
    for rad in (4,6,8):
        for k in range(12):
            a=np.radians(30*k); d=ring.dip(*pc['u3579'],(c[0]+rad*8*np.cos(a),c[1]+rad*8*np.sin(a),c[2]))
            if d: z.append(d[1])
    return z
for fi,(p1,p2) in enumerate(faces):
    side={p1['a']:p1.get('sa'),p1['b']:p1.get('sb')}
    pc,meet,iou=assemble(p1,p2); R={}
    ov={k:float((pc['u3579'][1]&pc[k][1]).sum())/64 for k in ('u2670','u2478')}
    a=cf.arc_on(*pc['u2670'],meet); b=cf.arc_on(*pc['u2478'],meet)
    ca,cb=a[0],b[0]; c=cf.geo(np.vstack([a[1],b[1]]),b[0]); both=np.vstack([a[1],b[1]])
    d3=ring.dip(*pc['u3579'],c); z=controls(pc,c)
    # reference: the same dip measure on the two pieces the circle was fitted to
    ref={k:ring.dip(*pc[k],c) for k in ('u2670','u2478')}
    R.update(shared_piece_overlap=float(iou),overlap_mm2=ov,arc_u2670=dict(r_mm=ca[2]/8,rms_mm=rms(a[1],ca),n=len(a[1])),arc_u2478=dict(r_mm=cb[2]/8,rms_mm=rms(b[1],cb),n=len(b[1])),centre_dist_mm=float(np.hypot(ca[0]-cb[0],ca[1]-cb[1]))/8,joint=dict(diam_mm=2*c[2]/8,rms_mm=rms(both,c),rms_u2670=rms(a[1],c),rms_u2478=rms(b[1],c)),u3579=dict(off_mm=d3[0],z=d3[1],deg=d3[2]) if d3 else None,control=dict(n_tries=36,n_usable=len(z),median=float(np.median(z)) if z else None,max=float(max(z)) if z else None,n_ge=int(sum(v>=d3[1] for v in z)) if d3 else None),ref={k:(dict(off_mm=v[0],z=v[1],deg=v[2]) if v else None) for k,v in ref.items()})
    # how sharp are the two tests? (a) move the arc of U 2478 by 1 or 2 mm before fitting one circle; (b) move the predicted circle by 1, 2, 3 mm on U 3579
    sens={}
    for mm in (1,2):
        v=[rms(np.vstack([a[1],b[1]+np.array([mm*8*np.cos(np.radians(30*k)),mm*8*np.sin(np.radians(30*k))])]),cf.geo(np.vstack([a[1],b[1]+np.array([mm*8*np.cos(np.radians(30*k)),mm*8*np.sin(np.radians(30*k))])]),b[0])) for k in range(12)]
        sens[f'{mm}mm']=dict(min=min(v),max=max(v),n_better=int(sum(x<rms(both,c) for x in v)))
    nearc={}
    for mm in (1,2,3):
        zz=[]
        for k in range(12):
            d=ring.dip(*pc['u3579'],(c[0]+mm*8*np.cos(np.radians(30*k)),c[1]+mm*8*np.sin(np.radians(30*k)),c[2]))
            if d: zz.append(d[1])
        nearc[f'{mm}mm']=dict(n=len(zz),median=float(np.median(zz)) if zz else None,max=float(max(zz)) if zz else None,n_ge=int(sum(x>=d3[1] for x in zz)) if d3 else None)
    R.update(two_arc_sensitivity=sens,near_controls=nearc)
    print('  sharpness (a): rms of one circle through both arcs when U 2478 is moved first:',{k:(round(v['min'],2),round(v['max'],2),v['n_better']) for k,v in sens.items()},'(min, max, how many of 12 directions fit better than unmoved)')
    print('  sharpness (b): the predicted circle moved 1, 2, 3 mm on U 3579:',{k:(v['n'],v['median'] and round(v['median'],1),v['max'] and round(v['max'],1),v['n_ge']) for k,v in nearc.items()},'(usable, median, max, as strong as the real one)')
    print(f'\nFACE {fi+1}: shared piece laid on itself, overlap/union {iou:.3f}; U 3579 overlaps U 2670 by {ov["u2670"]:.1f} mm2, U 2478 by {ov["u2478"]:.1f} mm2')
    print('  arc on U 2670 alone: radius %.2f mm, rms %.2f mm (%d px) | arc on U 2478 alone: radius %.2f mm, rms %.2f mm (%d px) | centres %.1f mm apart'%(ca[2]/8,rms(a[1],ca),len(a[1]),cb[2]/8,rms(b[1],cb),len(b[1]),R['centre_dist_mm']))
    print('  one circle through both arcs: diameter %.1f mm, rms %.2f mm'%(2*c[2]/8,rms(both,c)))
    print('  on U 3579 (not used in the fit): darkest thin line %+.2f mm from the predicted radius, stands out %.1f spreads, over %.0f deg of clean paper'%d3 if d3 else '  no usable paper on U 3579')
    print('  control, same circle moved 4, 6, 8 mm in 12 directions: %d of 36 usable; median %.1f, max %.1f; as strong as the real one: %d'%(len(z),np.median(z),max(z),R['control']['n_ge']))
    print('  reference, same measure on the fitted pieces:',{k:(round(v[0],2),round(v[1],1),v[2]) if v else None for k,v in ref.items()})
    # robustness: place U 3579 against U 2670 by the OUTLINE ONLY (no ink term), searching a window of +-10 mm and turns -6..6 about the search's placement
    A_,B_=P[p2['i']],P[p2['j']]; g=lambda p:(p['mask'],p['ink'].astype(np.float32)/255); PA=F.prep(*g(A_),0.); best=None
    B0=F.prep(*g(B_),float(p2['turn'])); m0=F.merit(PA,B0,float(p2['x']),float(p2['y'])); ca0=np.argwhere(PA['m']).mean(0)[::-1]; rel0=(np.argwhere(B0['m']).mean(0)[::-1]+np.array([p2['x'],p2['y']])-ca0)/4.
    for dturn in range(-6,7):
        B=F.prep(*g(B_),float(dturn)); cb_=np.argwhere(B['m']).mean(0)[::-1]
        for X in np.arange(-40,41,2):
            for Y in np.arange(-40,41,2):
                x=ca0[0]+rel0[0]*4+X-cb_[0]; y=ca0[1]+rel0[1]*4+Y-cb_[1]; v=F.merit(PA,B,x,y)
                if best is None or v>best[0]: best=(v,dturn,x,y,B,cb_)
    v,dturn,x,y,B,cb_=best
    for _ in range(4):
        for X in (-1,0,1):
            for Y in (-1,0,1):
                u=F.merit(PA,B,x+X,y+Y)
                if u>v: v,x,y=u,x+X,y+Y
    rel1=(cb_+np.array([x,y])-ca0)/4.; shift=float(np.hypot(*(rel1-rel0)))
    p2o=dict(p2,turn=float(dturn),x=float(x),y=float(y)); pc2,meet2,_=assemble(p1,p2o); d3o=ring.dip(*pc2['u3579'],c)
    R['outline_only']=dict(merit_search=m0,merit_best=v,turn_search=float(p2['turn']),turn_best=float(dturn),shift_mm=shift,u3579=dict(off_mm=d3o[0],z=d3o[1],deg=d3o[2]) if d3o else None)
    print('  outline-only placement of U 3579 (window +-10 mm, turns -6..6): merit %.1f (search placement %.1f), turn %+d (search %+.0f), centre moved %.2f mm; ring on U 3579 then: %s'%(v,m0,dturn,p2['turn'],shift,('%+.2f mm, %.1f spreads, %.0f deg'%d3o) if d3o else 'none'))
    OUT[f'face{fi+1}']=R
os.chdir('../paper'); json.dump(OUT,open('tables/circle.json','w'),indent=1,default=float); print('\nwritten tables/circle.json')
