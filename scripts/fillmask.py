"""for pictures only (the search never uses this): the cut-out masks have false holes inside thick black ink and false inlets along it.
close what is dark on the photo, keep real holes. same rule as big.fillink, for any piece"""
import cv2,numpy as np
from scipy import ndimage as nd
def fixed(p):
    m=p['mask'].copy(); im=cv2.imread('../data/img/'+p['file'].split('/')[-1]); x,y,w,h=[int(v) for v in p['box']]
    g=cv2.cvtColor(cv2.resize(im[y:y+h,x:x+w],(m.shape[1],m.shape[0]),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(float); paper=np.median(g[m])
    holes=nd.binary_fill_holes(m)&~m; lab,n=nd.label(holes)
    if n: med=np.atleast_1d(nd.median(g,lab,range(1,n+1))); m=m|np.isin(lab,[i+1 for i in range(n) if med[i]<.7*paper])
    pad=8; mp=np.pad(m,pad); cand=(nd.binary_closing(mp,iterations=6)&~mp)[pad:-pad,pad:-pad]; lab,n=nd.label(cand)
    if n: med=np.atleast_1d(nd.median(g,lab,range(1,n+1))); size=np.atleast_1d(nd.sum(cand,lab,range(1,n+1))); m=m|np.isin(lab,[i+1 for i in range(n) if med[i]<.6*paper and size[i]>=6])
    return dict(p,mask=m)
