"""direction of every single text line of each piece in a joined picture, by fitting the line's axis (ink centroid per row block).
angle = atan(dx/dy) in degrees, positive = the line leans right going down. spine.py a b  -> prints, and scratchpad spine_<a>_<b>_<side>.jpg"""
import numpy as np,cv2,sys,big
from geom import inkof,layers
from scipy import ndimage as nd
S=big.S
def lines_of(ink,pitch=120):
    ys,xs=np.nonzero(ink); 
    if len(xs)<500: return None
    best=None
    for s in np.tan(np.deg2rad(np.arange(-9,9.01,.25))):
        u=xs-s*(ys-ys.mean()); pr=nd.gaussian_filter1d(np.bincount((u-u.min()).astype(int),minlength=int(np.ptp(u))+2).astype(float),3.); v=((pr-pr.mean())**2).sum()
        if best is None or v>best[0]: best=(v,s,pr,u.min())
    v,s,pr,u0=best; pk=[k for k in range(3,len(pr)-3) if pr[k]==pr[max(0,k-pitch//2):k+pitch//2].max() and pr[k]>.2*pr.max()]
    out=[]
    for k in pk:
        uk=k+u0; sk=s; ck=None
        for it in range(4):
            u=xs-sk*(ys-ys.mean()); sel=np.abs(u-uk)<42
            if sel.sum()<150: break
            yy,xx=ys[sel],xs[sel]; blk=(yy//8); ub=np.unique(blk); cy=np.array([yy[blk==b].mean() for b in ub]); cx=np.array([np.median(xx[blk==b]) for b in ub]); n=np.array([(blk==b).sum() for b in ub]); keep=n>=8; cy,cx=cy[keep],cx[keep]
            if len(cy)<12: break
            w=np.ones(len(cy))
            for _ in range(5):
                A=np.vstack([cy-ys.mean(),np.ones(len(cy))]).T; co=np.linalg.lstsq(A*w[:,None],cx*w,rcond=None)[0]; r=cx-A@co; sc=1.4826*np.median(np.abs(r))+1e-6; w=np.clip(1-(r/(4.5*sc))**2,0,1)
            sk=co[0]; uk=co[1]; ck=(cy,cx,co,r,w)
        if ck is None: continue
        cy,cx,co,r,w=ck; good=w>0; L=np.ptp(cy[good]); se=np.sqrt((r[good]**2).mean())/(np.sqrt(good.sum())*max(np.std(cy[good]),1)); 
        # two halves of the same line, to see a bend
        mid=np.median(cy[good]); halves=[]
        for selh in (cy<mid,cy>=mid):
            g2=good&selh
            if g2.sum()>=8 and np.ptp(cy[g2])>60: halves.append(float(np.rad2deg(np.arctan(np.polyfit(cy[g2],cx[g2],1)[0]))))
            else: halves.append(None)
        out.append(dict(x=float(co[1]),ang=float(np.rad2deg(np.arctan(co[0]))),se=float(np.rad2deg(se)),len=float(L),y0=float(cy[good].min()),y1=float(cy[good].max()),co=co,ym=float(ys.mean()),halves=halves))
    return float(np.rad2deg(np.arctan(s))),sorted(out,key=lambda d:d['x'])
def run(a,b,o1=None,o2=None,tag=''):
    t=next(t for t in big.top() if (t['a'],t['b'])==(a,b)); res={}
    for side,ka,kb,oo in ((1,'A1','B1',o1 or t['o']),(2,'A2','B2',o2 or t['o']['back'])):
        o=dict(oo); o['i'],o['j']=0,1; IA,MA,IB,MB=layers([t[ka],t[kb]],o); C=np.full(IA.shape,255,np.uint8); C[MA]=IA[MA]; C[MB&~MA]=IB[MB&~MA]; res[side]={}
        for nm,I,M,col in ((a,IA,MA,(200,60,0)),(b,IB,MB,(0,60,220))):
            ink,red=inkof(I,M); g=lines_of(ink)
            if g is None: continue
            glob,L=g; L=[l for l in L if l['len']>120]; res[side][nm]=(glob,L); ang=np.array([l['ang'] for l in L]); wt=np.array([l['len'] for l in L])
            print(f"side {side} {nm}: all lines together {glob:+.2f} | per line: "+' '.join(f"{l['ang']:+.1f}±{l['se']:.1f}({l['len']/8:.0f}mm)" for l in L)+f" | length-weighted mean {np.average(ang,weights=wt):+.2f}, spread {ang.std():.2f}")
            print('      upper/lower half of each line: '+' '.join(f"{'%+.1f'%l['halves'][0] if l['halves'][0] is not None else '  . '}/{'%+.1f'%l['halves'][1] if l['halves'][1] is not None else '  . '}" for l in L))
            for l in L:
                y0,y1=l['y0'],l['y1']; f=lambda y:int(round(l['co'][0]*(y-l['ym'])+l['co'][1])); cv2.line(C,(f(y0),int(y0)),(f(y1),int(y1)),col,2,cv2.LINE_AA)
        cv2.imwrite(f'{S}spine_{a}_{b}_{side}{tag}.jpg',C,[cv2.IMWRITE_JPEG_QUALITY,88])
        if a in res[side] and b in res[side]:
            ma=np.average([l['ang'] for l in res[side][a][1]],weights=[l['len'] for l in res[side][a][1]]); mb=np.average([l['ang'] for l in res[side][b][1]],weights=[l['len'] for l in res[side][b][1]]); print(f"   => side {side}: lines of {b} lean {mb-ma:+.2f} deg against lines of {a} in this placement")
    return res
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
