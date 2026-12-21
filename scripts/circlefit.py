"""does a ruled circle run across a proposed join? fit a circle to the thin dark line on each piece separately (RANSAC), in the joined frame, and compare.
used on U 2670 + U 2478; pieces come from joinlayers.layers (8 px/mm)"""
import numpy as np,cv2
from scipy import ndimage as nd
def ridge(I,M,lo=14):
    """thin dark lines (under about 0.6 mm wide) on the paper of one piece, away from thick ink and from the outline"""
    g=cv2.cvtColor(I,cv2.COLOR_BGR2GRAY).astype(np.float32); paper=np.median(g[M]); g[~M]=paper
    bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    thick=cv2.morphologyEx(((g<.62*paper)&M).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0
    t=(bh>lo)&M&~nd.binary_dilation(thick,iterations=6)&nd.binary_erosion(M,iterations=4)
    lab,n=nd.label(t,np.ones((3,3)))
    if n:
        sz=nd.sum(t,lab,range(1,n+1)); t=np.isin(lab,[i+1 for i,s in enumerate(sz) if s>=25])   # drop specks
    return t
def circ3(p):
    (x1,y1),(x2,y2),(x3,y3)=p; a=np.array([[x2-x1,y2-y1],[x3-x1,y3-y1]],float); b=.5*np.array([x2*x2-x1*x1+y2*y2-y1*y1,x3*x3-x1*x1+y3*y3-y1*y1])
    if abs(np.linalg.det(a))<1e-6: return None
    c=np.linalg.solve(a,b); return c[0],c[1],float(np.hypot(x1-c[0],y1-c[1]))
def ransac(pts,rlo,rhi,tol=1.5,n=6000,seed=0):
    rng=np.random.default_rng(seed); best=(0,None)
    for _ in range(n):
        c=circ3(pts[rng.choice(len(pts),3,replace=False)])
        if c is None or not rlo<=c[2]<=rhi: continue
        d=np.abs(np.hypot(pts[:,0]-c[0],pts[:,1]-c[1])-c[2]); k=int((d<tol).sum())
        if k>best[0]: best=(k,c)
    return best
def refine(pts,c,tol=2.,it=8):
    cx,cy,r=c
    for _ in range(it):
        d=np.hypot(pts[:,0]-cx,pts[:,1]-cy); q=pts[np.abs(d-r)<tol]
        if len(q)<10: break
        A=np.c_[2*q[:,0],2*q[:,1],np.ones(len(q))]; b=(q**2).sum(1); s=np.linalg.lstsq(A,b,rcond=None)[0]; cx,cy=s[0],s[1]; r=float(np.sqrt(s[2]+cx*cx+cy*cy))
    d=np.hypot(pts[:,0]-cx,pts[:,1]-cy); q=pts[np.abs(d-r)<tol]; ang=np.degrees(np.arctan2(q[:,1]-cy,q[:,0]-cx)); return (cx,cy,r),q,ang
def arc_cover(ang,bin=6):
    """how much of the full circle the inliers cover, in degrees"""
    h=np.histogram(ang,bins=np.arange(-180,181,bin))[0]; return int((h>0).sum()*bin)
def geo(q,c0,it=40):
    """circle by least distance to the points (Gauss-Newton), started at c0"""
    cx,cy,r=c0
    for _ in range(it):
        dx,dy=q[:,0]-cx,q[:,1]-cy; d=np.hypot(dx,dy); J=np.c_[-dx/d,-dy/d,-np.ones(len(q))]; s=np.linalg.lstsq(J,-(d-r),rcond=None)[0]; cx+=s[0]; cy+=s[1]; r+=s[2]
    return float(cx),float(cy),float(r)
def arc_on(I,M,near,reach=32*8,rlo=85,rhi=150):
    """the pixels of a drawn circle on one piece, looked for within `reach` px of the point `near`"""
    t=ridge(I,M); ys,xs=np.nonzero(t); p=np.c_[xs,ys].astype(float); q=p[np.hypot(p[:,0]-near[0],p[:,1]-near[1])<reach]
    if len(q)<30: return None
    k,c=ransac(q,rlo,rhi,n=20000)
    if c is None: return None
    c2,inl,ang=refine(q,c); return geo(inl,c2),inl
