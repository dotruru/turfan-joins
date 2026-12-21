"""put three pieces together from two pairwise fits that share one piece.
frame = the first pair's frame; the second pair's frame is turned and moved so that the shared piece lies on itself"""
import pickle,cv2,numpy as np,joinlayers
def onto(Mfrom,Mto):
    """rigid move (2x3) that puts mask Mfrom on mask Mto: try angles, keep the best overlap"""
    cf=np.argwhere(Mfrom).mean(0)[::-1]; ct=np.argwhere(Mto).mean(0)[::-1]; best=(0,None)
    for ang in np.arange(-6,6.01,.25):
        A=cv2.getRotationMatrix2D((float(cf[0]),float(cf[1])),ang,1.); A[:,2]+=ct-cf
        w=cv2.warpAffine(Mfrom.astype(np.uint8),A,(Mto.shape[1],Mto.shape[0]),flags=cv2.INTER_NEAREST)>0; iou=(w&Mto).sum()/max((w|Mto).sum(),1)
        if iou>best[0]: best=(iou,A,ang)
    # refine the shift by a small search
    iou,A,ang=best
    for _ in range(2):
        for dx in range(-6,7):
            for dy in range(-6,7):
                B=A.copy(); B[:,2]+=(dx,dy); w=cv2.warpAffine(Mfrom.astype(np.uint8),B,(Mto.shape[1],Mto.shape[0]),flags=cv2.INTER_NEAREST)>0; v=(w&Mto).sum()/max((w|Mto).sum(),1)
                if v>best[0]: best=(v,B,ang)
        iou,A,ang=best
    return best
def three(P,o1,o2,shared):
    """o1, o2: placements (dicts with i,j,turn,x,y,a,b). returns images and masks of the three pieces in one frame, and the overlap check"""
    L1=joinlayers.layers(P,o1); L2=joinlayers.layers(P,o2); pad=700
    L1=[np.pad(x,((pad,pad),(pad,pad),(0,0)),constant_values=255) if x.ndim==3 else np.pad(x,pad) for x in L1]
    s1=1 if o1['a']==shared else 3; s2=1 if o2['a']==shared else 3; iou,A,ang=onto(L2[s2],L1[s1]); H,W=L1[1].shape
    oi=4-s2-1  # image index of the other piece in pair 2
    I3=cv2.warpAffine(L2[oi],A,(W,H),flags=cv2.INTER_CUBIC,borderValue=(255,255,255)); M3=cv2.warpAffine(L2[oi+1].astype(np.uint8),A,(W,H),flags=cv2.INTER_NEAREST)>0
    return L1,I3,M3,iou,ang
