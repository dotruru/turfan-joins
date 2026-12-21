"""text-line axes of each piece in the joined frame (PCA of each line's ink), so the two pieces can be compared: direction, spacing, one grid. lines.py a b"""
import cv2,numpy as np,pickle,sys
from scipy import ndimage as nd
from geom import layers,inkof
from view import PXMM
def axes(ink,minlen=10):
    k=cv2.morphologyEx(ink.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(int(PXMM*2.2),int(PXMM*7))))   # join the letters of one line, not neighbouring lines
    l,n=nd.label(k); out=[]
    for i in range(1,n+1):
        yy,xx=np.nonzero((l==i)&ink)
        if len(yy)<50 or (yy.max()-yy.min())<minlen*PXMM: continue
        # robust line x = m*y + c through the ink (lines are near vertical)
        A=np.vstack([yy,np.ones_like(yy)]).T.astype(float); (m,c),*_=np.linalg.lstsq(A,xx.astype(float),rcond=None); out.append(dict(m=m,c=c,y0=yy.min(),y1=yy.max(),n=len(yy)))
    return out
def merge(ax,yref,tol=5):
    ax=sorted(ax,key=lambda a:a['m']*yref+a['c']); G=[]
    for a in ax:
        x=a['m']*yref+a['c']
        if G and abs(x-G[-1]['x'])<tol*PXMM: g=G[-1]; w=g['n']+a['n']; g['x']=(g['x']*g['n']+x*a['n'])/w; g['m']=(g['m']*g['n']+a['m']*a['n'])/w; g['n']=w; g['y0']=min(g['y0'],a['y0']); g['y1']=max(g['y1'],a['y1'])
        else: G.append(dict(x=x,m=a['m'],n=a['n'],y0=a['y0'],y1=a['y1']))
    return G
if __name__=='__main__':
    F=pickle.load(open('../data/strong.pkl','rb')); o=next(o for o in F['out'] if (o['a'],o['b'])==tuple(sys.argv[1:3])); out={}
    for name,P,x in(('FRONT',F['P1'],o),('BACK',F['P2'],o['back'])):
        IA,MA,IB,MB=layers(P,x); ka,ra=inkof(IA,MA); kb,rb=inkof(IB,MB); H=IA.shape[0]; yref=H/2; print('\n'+name)
        res=[]
        for nm,k in(('a',ka|ra),('b',kb|rb)):
            ax=axes(k); ang=np.degrees(np.arctan(np.average([a['m'] for a in ax],weights=[a['n'] for a in ax]))); G=merge(ax,yref); xs=np.array([g['x'] for g in G])/PXMM
            print(f' {nm}: {len(G)} lines, tilt {ang:+.2f} deg; x at mid height (mm):',np.round(xs,1),'spacing',np.round(np.diff(xs),1),'| extent y mm',[(round(g['y0']/PXMM),round(g['y1']/PXMM)) for g in G]); res.append((ang,xs,G))
        (aa,xa,Ga),(ab,xb,Gb)=res; print(f' tilt difference between the pieces: {aa-ab:+.2f} deg')
        d=np.median(np.concatenate([np.diff(xa),np.diff(xb)])); allx=np.concatenate([xa,xb]); k=np.round((allx-allx.min())/d); A=np.vstack([k,np.ones_like(k)]).T; (dd,x0),*_=np.linalg.lstsq(A,allx,rcond=None); print(f' one grid: spacing {dd:.2f} mm; index {k.astype(int)}; residual mm {np.round(allx-A@[dd,x0],1)}')
        out[name]=dict(xa=xa,xb=xb,Ga=Ga,Gb=Gb,d=dd,x0=x0,shape=IA.shape)
    import os; os.makedirs('../out/',exist_ok=True); pickle.dump(out,open('../out/lines.pkl','wb'))
