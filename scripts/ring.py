"""is there a thin dark ring on a piece where a given circle predicts one?
unwrap the piece around the circle's centre, average the darkness over all angles where the circle runs over the piece,
and look for a narrow dip at the predicted radius. returns the offset of the deepest dip (mm) and how far it stands out (in spreads of the rest of the profile)"""
import numpy as np,cv2
from scipy import ndimage as nd
def profile(I,M,c,span=5.,pxmm=8.):
    g=cv2.cvtColor(I,cv2.COLOR_BGR2GRAY).astype(np.float32); paper=float(np.median(g[M])); thick=cv2.morphologyEx(((g<.62*paper)&M).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0
    ok=nd.binary_erosion(M,iterations=5)&~nd.binary_dilation(thick,iterations=5); th=np.radians(np.arange(0,360,.25)); rr=c[2]+np.arange(-span*pxmm,span*pxmm+.01,.5)
    X=(c[0]+np.outer(np.cos(th),rr)).astype(np.float32); Y=(c[1]+np.outer(np.sin(th),rr)).astype(np.float32)
    G=cv2.remap(g,X,Y,cv2.INTER_LINEAR,borderValue=paper); V=cv2.remap(ok.astype(np.float32),X,Y,cv2.INTER_NEAREST,borderValue=0)>.5
    rows=V.mean(1)>.85            # angles where the whole radial strip lies on clean paper of this piece
    if rows.sum()<40: return None
    G=G[rows]; G=G-nd.median_filter(G,size=(1,33))   # take out slow changes along the radius (33 samples = 2 mm)
    p=G.mean(0); off=(rr-c[2])/pxmm; return off,p,int(rows.sum())/4.
def dip(I,M,c,win=1.):
    r=profile(I,M,c)
    if r is None: return None
    off,p,deg=r; k=np.abs(off)<=win; i=np.argmin(np.where(k,p,np.inf)); rest=p[np.abs(off-off[i])>.6]; z=(np.median(rest)-p[i])/(1.4826*np.median(np.abs(rest-np.median(rest)))+1e-6); return float(off[i]),float(z),deg
