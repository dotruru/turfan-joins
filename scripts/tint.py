"""close-up of a join with each piece outlined in its own colour (blue = first piece, red = second), so it is clear which paper belongs to which piece"""
import pickle,cv2,numpy as np
from scipy import ndimage as nd
def comp(IA,MA,IB,MB,box=None,zoom=2.,outline=True):
    C=np.full(IA.shape,255,np.uint8); C[MA]=IA[MA]; C[MB&~MA]=IB[MB&~MA]
    if box is None:
        near=MA&nd.binary_dilation(MB,iterations=12); ys,xs=np.nonzero(near); box=(max(0,xs.min()-110),max(0,ys.min()-40),min(C.shape[1],xs.max()+110),min(C.shape[0],ys.max()+40))
    x0,y0,x1,y1=[int(v) for v in box]; c=cv2.resize(C[y0:y1,x0:x1],None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
    if outline:
        for M,col in ((MA,(230,90,0)),(MB,(0,0,230))):
            m=cv2.resize(M[y0:y1,x0:x1].astype(np.uint8),None,fx=zoom,fy=zoom,interpolation=cv2.INTER_NEAREST)>0; e=m&~nd.binary_erosion(m,iterations=1); c[e]=col
    return c,box
