"""does the red string-hole circle drawn on piece b run on across the tear onto piece a?
1. fit centre + radius of the red ring on b ALONE (a is not looked at)
2. read the same ring on a: contrast at that radius, against a's own radial profile and against rings of the same radius about every other centre nearby (the null)
3. pictures: redness of both pieces with and without the fitted circle, and the ring unrolled (angle across, radius down)
ring2.py a b   (join frame from top.pkl, 8 px/mm; the frame comes from the edge fit, which never used colour)"""
import cv2,numpy as np,pickle,sys
from scipy import ndimage as nd
import big
from geom import inkof
import os; PX=8.; S='../out/'; os.makedirs(S,exist_ok=True)
def redmap(I,M):
    """redness of bare paper against the paper within 4 mm, for one piece. returns d (float), ok (bool)"""
    k,r=inkof(I,M); lab=cv2.cvtColor(I.astype(np.float32)/255,cv2.COLOR_BGR2LAB); a=lab[...,1]
    ok=nd.binary_erosion(M,iterations=6)&~nd.binary_dilation(k,iterations=3)&~nd.binary_dilation(r,iterations=5)
    w=ok.astype(np.float32); s=PX*4; loc=cv2.GaussianBlur(a*w,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),1e-3); return a-loc,ok
class Piece:
    def __init__(s,I,M): s.d,s.ok=redmap(I,M); yy,xx=np.nonzero(s.ok); s.x,s.y,s.v=xx.astype(np.float32),yy.astype(np.float32),s.d[yy,xx]
    def prof(s,cx,cy,r0=18.,r1=42.,st=.25):
        r=np.hypot(s.x-cx,s.y-cy)/PX; b=np.floor((r-r0)/st).astype(int); n=int((r1-r0)/st); m=(b>=0)&(b<n); return np.bincount(b[m],s.v[m],n),np.bincount(b[m],None,n),r0+st*(np.arange(n)+.5)
    def contrast(s,cx,cy,R,need=120):
        """mean redness within 0.4 mm of radius R minus the mean of the two bands 1 to 2 mm either side"""
        sm,ct,rr=s.prof(cx,cy); on=np.abs(rr-R)<.4; off=((np.abs(rr-R)>1.)&(np.abs(rr-R)<2.2))
        if ct[on].sum()<need or ct[off].sum()<need: return np.nan,int(ct[on].sum())
        return sm[on].sum()/ct[on].sum()-sm[off].sum()/ct[off].sum(),int(ct[on].sum())
def fit(p,cx0,cy0,span=8.,st=.5,radii=np.arange(25,35.01,.25)):
    best=None; allv=[]
    for dx in np.arange(-span,span+.01,st):
        for dy in np.arange(-span,span+.01,st):
            sm,ct,rr=p.prof(cx0+dx*PX,cy0+dy*PX)
            for R in radii:
                on=np.abs(rr-R)<.4; off=((np.abs(rr-R)>1.)&(np.abs(rr-R)<2.2))
                if ct[on].sum()<400 or ct[off].sum()<400: continue
                v=sm[on].sum()/ct[on].sum()-sm[off].sum()/ct[off].sum(); allv.append(v)
                if best is None or v>best[0]: best=(v,dx,dy,R,int(ct[on].sum()))
    allv=np.array(allv); return best,allv
def unroll(pa,pb,MA,MB,cx,cy,R,name):
    """ring unrolled: angle across (0.25 deg), radius down (R-8 .. R+8 mm at 8 px/mm). redness stretched; which piece: strip on top (a = dark, b = light)"""
    th=np.deg2rad(np.arange(0,360,.25)); rr=np.arange(R-8,R+8,1/PX); T,Rr=np.meshgrid(th,rr); X=(cx+Rr*PX*np.cos(T)).astype(np.float32); Y=(cy+Rr*PX*np.sin(T)).astype(np.float32)
    out=np.full(T.shape+(3,),255,np.uint8); src=np.zeros(T.shape,np.uint8)
    for n,(p,M) in enumerate(((pa,MA),(pb,MB))):
        d=cv2.remap(p.d.astype(np.float32),X,Y,cv2.INTER_LINEAR,borderValue=0); ok=cv2.remap(p.ok.astype(np.uint8),X,Y,cv2.INTER_NEAREST,borderValue=0)>0
        g=np.clip(128+d*14,0,255).astype(np.uint8); out[ok]=np.dstack([255-g,255-g,np.full_like(g,255)])[ok] if False else cv2.applyColorMap(g,cv2.COLORMAP_INFERNO)[ok]; src[ok]=n+1
    keep=np.flatnonzero((src>0).any(0)); 
    if not len(keep): return None
    a0,a1=keep.min(),keep.max()+1; out=out[:,a0:a1]; src=src[:,a0:a1]; bar=np.full((14,out.shape[1],3),255,np.uint8); col=src.max(0); m1=(src==1).sum(0)>(src==2).sum(0); bar[:,(col>0)&m1]=(60,60,60); bar[:,(col>0)&~m1]=(170,200,235)
    ln=int(8*PX); out2=out.copy(); out2[ln-1:ln+1,::6]=(255,255,255)
    Z=np.vstack([bar,out,np.full((6,out.shape[1],3),255,np.uint8),bar,out2]); Z=cv2.resize(Z,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST); cv2.imwrite(S+f'ring_unrolled_{name}.png',Z); return (a0*.25,a1*.25),Z.shape
def picture(IA,MA,IB,MB,pa,pb,cx,cy,R,name):
    """the join with redness pushed up (a* x4), once plain and once with the fitted circle dotted in"""
    C=np.full(IA.shape,255,np.uint8); C[MA]=IA[MA]; C[MB&~MA]=IB[MB&~MA]; lab=cv2.cvtColor(C.astype(np.float32)/255,cv2.COLOR_BGR2LAB); d=np.zeros(MA.shape,np.float32); d[pa.ok]=pa.d[pa.ok]; d[pb.ok]=pb.d[pb.ok]
    lab[...,1]+=d*5.; lab[...,2]-=d*1.5; E=(np.clip(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),0,1)*255).astype(np.uint8); E[~(MA|MB)]=255
    D=E.copy()
    for t in np.arange(0,360,2.):
        x,y=int(round(cx+R*PX*np.cos(np.deg2rad(t)))),int(round(cy+R*PX*np.sin(np.deg2rad(t))))
        if 1<=x<D.shape[1]-1 and 1<=y<D.shape[0]-1: D[y-1:y+2,x-1:x+2]=(255,120,0)
    cv2.circle(D,(int(round(cx)),int(round(cy))),4,(255,120,0),-1)
    x0,x1=int(max(0,cx-R*PX-170)),int(min(C.shape[1],cx+R*PX+60)); y0,y1=int(max(0,cy-R*PX-60)),int(min(C.shape[0],cy+R*PX+60))
    Z=np.hstack([C[y0:y1,x0:x1],np.full((y1-y0,10,3),255,np.uint8),E[y0:y1,x0:x1],np.full((y1-y0,10,3),255,np.uint8),D[y0:y1,x0:x1]]); cv2.imwrite(S+f'ring_{name}.png',Z); return Z.shape
if __name__=='__main__':
    a,b=sys.argv[1:3]; res={}
    for side,name in((1,'front'),(2,'back')):
        IA,MA,IB,MB=big.comp(a,b,side); pa,pb=Piece(IA,MA),Piece(IB,MB)
        holes=nd.binary_fill_holes(MB)&~MB; l,n=nd.label(holes); sz=nd.sum(holes,l,range(1,n+1)); cy0,cx0=nd.center_of_mass(l==int(np.argmax(sz))+1)
        (v,dx,dy,R,npx),allv=fit(pb,cx0,cy0); cx,cy=cx0+dx*PX,cy0+dy*PX
        print(f'\n{name.upper()}: string hole of {b} at ({cx0/PX:.1f},{cy0/PX:.1f}) mm; largest hole {2*np.sqrt(sz.max()/np.pi)/PX:.1f} mm across')
        print(f'  ring fitted on {b} alone: centre ({dx:+.1f},{dy:+.1f}) mm from the hole, radius {R:.2f} mm, contrast {v*1000:+.1f} (x1000), {npx/PX:.0f} mm of arc-width pixels; that is {(v-allv.mean())/allv.std():+.1f} sd above all {len(allv)} tried rings, next best outside 1.5 mm/1 mm: ',end='')
        # runner-up away from the best
        print('see map')
        sm,ct,rr=pb.prof(cx,cy); pr=np.where(ct>100,sm/np.maximum(ct,1),np.nan); print('  b profile, radius:redness x1000 ->',' '.join(f'{r:.0f}:{x*1000:+.0f}' for r,x in zip(rr[2::4],nd.uniform_filter1d(np.nan_to_num(pr),3)[2::4])))
        # the same ring on a
        va,na=pa.contrast(cx,cy,R); sm,ct,rr=pa.prof(cx,cy); pra=np.where(ct>60,sm/np.maximum(ct,1),np.nan)
        print(f'  SAME ring read on {a}: contrast {va*1000:+.1f} (x1000) over {na} pixels (about {na/PX/.8/PX:.0f} mm of arc)')
        print('  a profile, radius:redness x1000/pixels ->',' '.join(f'{r:.0f}:{x*1000:+.0f}/{int(c)}' for r,x,c in zip(rr[2::4],nd.uniform_filter1d(np.nan_to_num(pra),3)[2::4],nd.uniform_filter1d(ct,3)[2::4]*3)))
        # null 1: other radii, same centre
        oth=[pa.contrast(cx,cy,q)[0] for q in np.arange(20,40.01,.5) if abs(q-R)>2.5]; oth=np.array([x for x in oth if not np.isnan(x)])
        if len(oth)>3: print(f'  null, other radii at this centre ({len(oth)}): mean {oth.mean()*1000:+.1f} sd {oth.std()*1000:.1f} max {oth.max()*1000:+.1f}  -> the predicted radius is {(va-oth.mean())/oth.std():+.1f} sd, beats {100*(oth<va).mean():.0f}%')
        # null 2: same radius, other centres (ring would cross a somewhere else)
        g=np.arange(-14,14.01,.5); Mp=np.full((len(g),len(g)),np.nan)
        for i,ddy in enumerate(g):
            for j,ddx in enumerate(g): Mp[i,j]=pa.contrast(cx+ddx*PX,cy+ddy*PX,R)[0]
        far=np.hypot(*np.meshgrid(g,g))>2.; z=Mp[far&~np.isnan(Mp)]; i,j=np.unravel_index(np.nanargmax(Mp),Mp.shape)
        print(f'  null, same radius about {len(z)} other centres within 14 mm: mean {z.mean()*1000:+.1f} sd {z.std()*1000:.1f} max {z.max()*1000:+.1f}  -> the predicted centre is {(va-z.mean())/z.std():+.1f} sd, beats {100*(z<va).mean():.1f}%')
        print(f'  best centre for a ring of this radius on {a} alone: ({g[j]:+.1f},{g[i]:+.1f}) mm from the centre fitted on {b} (contrast {Mp[i,j]*1000:+.1f})')
        hm=np.nan_to_num(Mp,nan=np.nanmin(Mp)); hm=((hm-hm.min())/(hm.max()-hm.min())*255).astype(np.uint8); hm=cv2.resize(cv2.applyColorMap(hm,cv2.COLORMAP_VIRIDIS),None,fx=8,fy=8,interpolation=cv2.INTER_NEAREST); c=hm.shape[0]//2; cv2.drawMarker(hm,(c,c),(255,255,255),cv2.MARKER_CROSS,24,2); cv2.imwrite(S+f'ring_map_{name}.png',hm)
        print('  pictures:',picture(IA,MA,IB,MB,pa,pb,cx,cy,R,name),unroll(pa,pb,MA,MB,cx,cy,R,name))
        res[name]=dict(cx=cx,cy=cy,R=R,vb=v,va=va,na=na)
    pickle.dump(res,open(S+'ring2.pkl','wb'))
