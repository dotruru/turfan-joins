"""the two pieces of a proposed join as separate layers in the joined frame (8 px/mm), same placing as view.join.
layers(P,o) -> (image A, mask A, image B, mask B)"""
import cv2,numpy as np,view
def layers(P,o):
    a,b=P[o['i']],P[o['j']]; qa,ma=view.cut(a); qb,mb=view.cut(b); k=view.PXMM/4.; pad=round(6*k)
    qa=cv2.copyMakeBorder(qa,pad,pad,pad,pad,cv2.BORDER_CONSTANT); ma=np.pad(ma,pad); qb=cv2.copyMakeBorder(qb,pad,pad,pad,pad,cv2.BORDER_CONSTANT); mb=np.pad(mb,pad)
    if abs(o['turn'])>.1: qb,mb=view.rot(qb,mb,o['turn'])
    X,Y=round(o['x']*k),round(o['y']*k); ox,oy=max(0,-X),max(0,-Y); W=max(ox+qa.shape[1],ox+X+qb.shape[1]); H=max(oy+qa.shape[0],oy+Y+qb.shape[0]); out=[]
    for q,m,x,y in ((qa,ma,ox,oy),(qb,mb,ox+X,oy+Y)):
        I=np.full((H,W,3),255,np.uint8); M=np.zeros((H,W),bool); I[y:y+q.shape[0],x:x+q.shape[1]][m]=q[m].astype(np.uint8); M[y:y+q.shape[0],x:x+q.shape[1]]=m; out+=[I,M]
    return out
