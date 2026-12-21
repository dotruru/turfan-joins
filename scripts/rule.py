"""is the red ruling visible on a piece, and where? averages redness DOWN the text columns (long averaging beats the JPEG colour blocks), separately for bands of height, and prints it against the ink columns.
rule.py file [y0mm y1mm]   -> profile across x in mm (piece frame, columns made vertical)"""
import sys,cv2,numpy as np
from scipy import ndimage as nd
import big
import os; S='../out/'; os.makedirs(S,exist_ok=True)
def load(f):
    p=next(t[k] for t in big.top() for k in ('A1','B1','A2','B2') if t[k]['file']==f)
    im=cv2.imread('../data/img/'+f); x,y,w,h=[int(v) for v in p['box']]; c=im[y:y+h,x:x+w]; s=float(p['scale']); m=cv2.resize(p['mask'].astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
    g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY).astype(float); paper=np.median(g[m]); ink=(g<.55*paper)&m; b,gg,r=[c[...,i].astype(float) for i in range(3)]; red=(r-gg>55)&(r-b>55)&m
    return c,m,ink,red,s
def upright(c,m,ink,red):
    best=(0,0); h,w=m.shape
    for t in np.arange(-8,8.01,.25):
        A=cv2.getRotationMatrix2D((w/2,h/2),t,1); r=cv2.warpAffine((ink|red).astype(np.float32),A,(w,h)); v=nd.gaussian_filter1d(r.sum(0),4).var()
        if v>best[0]: best=(v,t)
    t=best[1]; A=cv2.getRotationMatrix2D((w/2,h/2),t,1); W=lambda z,i=cv2.INTER_LINEAR:cv2.warpAffine(z,A,(w,h),flags=i,borderValue=0)
    return W(c),W(m.astype(np.uint8),cv2.INTER_NEAREST)>0,W(ink.astype(np.uint8),cv2.INTER_NEAREST)>0,W(red.astype(np.uint8),cv2.INTER_NEAREST)>0,t
def profile(c,m,ink,red,s,y0=None,y1=None):
    lab=cv2.cvtColor(c.astype(np.float32)/255,cv2.COLOR_BGR2LAB); a=lab[...,1]; ok=nd.binary_erosion(m,iterations=3)&~nd.binary_dilation(ink,iterations=2)&~nd.binary_dilation(red,iterations=4)
    if y0 is not None: ok[:int(y0*s)]=False; ok[int(y1*s):]=False
    w=ok.astype(np.float32); loc=cv2.GaussianBlur(a*w,(0,0),s*3)/np.maximum(cv2.GaussianBlur(w,(0,0),s*3),1e-3); d=(a-loc)*w
    n=ok.sum(0); pr=np.where(n>s*6,d.sum(0)/np.maximum(n,1),np.nan); return pr,n,(ink&m).sum(0)/s
if __name__=='__main__':
    f=sys.argv[1]; c,m,ink,red,s=load(f); c,m,ink,red,t=upright(c,m,ink,red); H,W=m.shape; print(f,'%.2f px/mm, turned %.2f deg, piece %.0f x %.0f mm'%(s,t,W/s,H/s))
    bands=[(None,None)]+([(float(sys.argv[2]),float(sys.argv[3]))] if len(sys.argv)>3 else [(0,H/s/2),(H/s/2,H/s)])
    P=[profile(c,m,ink,red,s,*b) for b in bands]; ik=nd.gaussian_filter1d(P[0][2],s*.5)
    cols=[x for x in range(3,W-3) if ik[x]==ik[max(0,x-int(s*7)):x+int(s*7)].max() and ik[x]>.15*ik.max()]; print('ink columns at mm:',[round(x/s,1) for x in cols])
    print('x mm | ink mm | redness x1000 (whole, then bands %s); * = local peak over +1.2'%str(bands[1:]))
    st=max(1,int(round(s*.5)))
    for x in range(0,W-st,st):
        row=[]
        for pr,n,_ in P:
            v=np.nanmean(pr[x:x+st]) if np.isfinite(pr[x:x+st]).any() else np.nan; row.append(v)
        mark=''.join('*' if (np.isfinite(v) and v*1000>1200) else ' ' for v in row)
        print('%5.1f | %4.1f | '%(x/s,ik[x:x+st].mean())+' '.join('%+6.0f'%(v*1000) if np.isfinite(v) else '   .  ' for v in row),mark)
