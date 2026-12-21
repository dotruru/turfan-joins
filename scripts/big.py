"""enlarged join pictures from the small file. big.py a b [zoom=2] -> scratchpad big_A_B_front.png / _back.png ; importable: comp(a,b,side) returns (IA,MA,IB,MB)"""
import cv2,numpy as np,pickle,sys
from geom import layers
import os; S='../out/'; os.makedirs(S,exist_ok=True)
_T=None
def top():
    global _T
    if _T is None: _T=pickle.load(open('../data/top.pkl','rb'))
    return _T
def fillink(t):
    """for pictures only: the cut-out masks have false holes inside thick black ink. Close every enclosed hole that is dark on the photo; keep the ones where the backdrop shows (string holes, worm holes)."""
    from scipy import ndimage as nd
    for k in ('A1','B1','A2','B2'):
        p=t[k]; m=p['mask']; im=cv2.imread('../data/img/'+p['file'].split('/')[-1]); x,y,w,h=[int(v) for v in p['box']]
        g=cv2.cvtColor(cv2.resize(im[y:y+h,x:x+w],(m.shape[1],m.shape[0]),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(float)
        holes=nd.binary_fill_holes(m)&~m; lab,n=nd.label(holes)
        if n: paper=np.median(g[m]); med=nd.median(g,lab,range(1,n+1)); p['mask']=m|np.isin(lab,[i+1 for i,v in enumerate(np.atleast_1d(med)) if v<.7*paper])
    for k in ('A1','B1','A2','B2'):
        # the same fault at the outline: narrow inlets that follow a line of black ink in from the edge
        p=t[k]; m=p['mask']; im=cv2.imread('../data/img/'+p['file'].split('/')[-1]); x,y,w,h=[int(v) for v in p['box']]
        g=cv2.cvtColor(cv2.resize(im[y:y+h,x:x+w],(m.shape[1],m.shape[0]),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(float)
        pad=8; mp=np.pad(m,pad); cand=(nd.binary_closing(mp,iterations=6)&~mp)[pad:-pad,pad:-pad]; lab,n=nd.label(cand)
        if not n: continue
        paper=np.median(g[m]); med=np.atleast_1d(nd.median(g,lab,range(1,n+1))); size=np.atleast_1d(nd.sum(cand,lab,range(1,n+1)))
        p['mask']=m|np.isin(lab,[i+1 for i in range(n) if med[i]<.6*paper and size[i]>=6])
    return t
def comp(a,b,side):
    t=next(t for t in top() if (t['a'],t['b'])==(a,b)); o=dict(t['o'] if side==1 else t['o']['back']); o['i'],o['j']=0,1
    return layers([t['A1'],t['B1']] if side==1 else [t['A2'],t['B2']],o)
def picture(a,b,side,z=2.,line=False):
    IA,MA,IB,MB=comp(a,b,side); C=np.full(IA.shape,255,np.uint8); C[MA]=IA[MA]; C[MB&~MA]=IB[MB&~MA]
    if z!=1: C=cv2.resize(C,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC)
    return C
if __name__=='__main__':
    a,b=sys.argv[1:3]; z=float(sys.argv[3]) if len(sys.argv)>3 else 2.
    for side,n in ((1,'front'),(2,'back')):
        C=picture(a,b,side,z); cv2.imwrite(f'{S}big_{a}_{b}_{n}.png',C); print(n,C.shape)
