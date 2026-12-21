"""photo -> fragments: cut-out mask, scale in px/mm (from the ruler), ink, line direction and pitch."""
import cv2, numpy as np, re, sys, pathlib
from scipy import ndimage as nd
D=pathlib.Path(__file__).resolve().parent.parent/'data'
def ruler(g):
    """px per mm from the ruler along one of the four sides: the strongest comb of ticks. returns (scale, strength)"""
    h,w=g.shape; best=(0,0)
    for side in range(4):
        G=np.rot90(g,side); hh,ww=G.shape; band=max(14,int(.16*hh))
        for a in range(0,band-5,3):
            s=G[a:a+5].astype(float).mean(0); s=s-cv2.blur(s[None],(41,1))[0]; s=np.clip(s,-40,40); n=len(s)
            if s.std()<2.5: continue
            F=np.abs(np.fft.rfft(s*np.hanning(n),8*n))**2; f=np.fft.rfftfreq(8*n); tot=F.sum()
            ok=(f>1/16)&(f<1/2.6); i=np.flatnonzero(ok)[np.argmax(F[ok])]; pw=F[max(0,i-12):i+13].sum()/tot
            v=pw*min(1,s.std()/8)
            if v>best[1]: best=(1/f[i],v)
    return best
def frame(im):
    """inside of the black frame, or the whole picture if there is none"""
    g=im.max(2); dark=(g<62).astype(np.uint8); h,w=g.shape; n,lab,st,_=cv2.connectedComponentsWithStats(dark,connectivity=4)
    for k in np.argsort(-st[:,4]):
        if k==0: continue
        x,y,ww,hh,a=st[k]
        if ww>.6*w and hh>.6*h and a<.5*ww*hh:
            m=(lab==k).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); ff=np.pad(m,1); holes=nd.binary_fill_holes(ff)[1:-1,1:-1]&(m==0); l2,n2=nd.label(holes)
            if n2:
                sz=nd.sum(holes,l2,range(1,n2+1)); j=int(np.argmax(sz))
                if sz[j]>.25*h*w: return nd.binary_fill_holes(l2==j+1),True
        break
    return np.ones((h,w),bool),False
def pieces(path,minmm2=60):
    im=cv2.imread(str(path))
    if im is None: return None
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); sc,st=ruler(g); inside,fr=frame(im); lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
    inn=cv2.erode(inside.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    L,a,b=cv2.split(lab); bgb=np.median(b[inn&(L>=np.percentile(L[inn],55))]) if inn.sum()>500 else 128
    warm=b-bgb; t=max(7,min(14,cv2.threshold(np.clip(warm[inn]*8,0,255).astype(np.uint8),0,255,cv2.THRESH_OTSU)[0]/8*.75)) if inn.sum()>500 else 9
    px=sc if sc else 6; Ls=cv2.GaussianBlur(L,(0,0),.6); wb=cv2.GaussianBlur(warm,(0,0),.12*px)
    pap=((wb>t)|(warm>t+3))&inn; bright=np.percentile(L[inn],90) if inn.sum()>500 else 230; dark=(Ls<min(112,bright*.55))&inn
    # ink on the paper belongs to the paper, also where a stroke runs off the torn edge: dark pixels within a pen's width of paper, but not shadow on the glass
    k1=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(round(1.3*px))+1,)*2); closed=cv2.morphologyEx(pap.astype(np.uint8),cv2.MORPH_CLOSE,k1)>0
    reach=cv2.dilate(pap.astype(np.uint8),np.ones((2*int(round(.5*px))+1,)*2,np.uint8))>0; m=pap|(dark&(closed|reach))
    hl,hn=nd.label(~m&inn)                                                                          # small dark holes are ink too
    if hn:
        hs=nd.sum(np.ones_like(hl),hl,range(1,hn+1)); hd=nd.mean(L,hl,range(1,hn+1)); fill=np.r_[False,(hs<6*px*px)&(hd<bright*.72)]; m=m|fill[hl]
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lb,s,_=cv2.connectedComponentsWithStats(m,connectivity=4); out=[]
    for k in range(1,n):
        x,y,w,h,ar=s[k]
        if ar<minmm2*px*px: continue
        c=(lb[y:y+h,x:x+w]==k).astype(np.uint8); cn,_=cv2.findContours(c,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cn=max(cn,key=cv2.contourArea); r=cv2.minAreaRect(cn); rect=cv2.contourArea(cn)/max(1,r[1][0]*r[1][1])
        LL=L[y:y+h,x:x+w]; ink=(LL<np.median(LL[c>0])-38)&(c>0); inkf=ink.sum()/ar
        edge=x<=3 or y<=3 or x+w>=im.shape[1]-3 or y+h>=im.shape[0]-3; ys,xs=np.nonzero(c); near=(~inn[max(0,y-3):y+h+3,max(0,x-3):x+w+3]).any()
        o=2*int(round(1.5*px))+1; Y0,Y1,X0,X1=max(0,y-o),min(L.shape[0],y+h+o),max(0,x-o),min(L.shape[1],x+w+o); full=(lb[Y0:Y1,X0:X1]==k).astype(np.uint8); ring=(cv2.dilate(full,np.ones((o,o),np.uint8))>0)&(cv2.dilate(full,np.ones((2*int(round(.5*px))+1,)*2,np.uint8))==0)&(L[Y0:Y1,X0:X1]>110)
        con=float(np.median(b[Y0:Y1,X0:X1][full>0])-np.median(b[Y0:Y1,X0:X1][ring])) if ring.sum()>30 else 0.  # warm paper on cool glass; a patch inside a bigger sheet has none of this
        label=(rect>.93 and near) or (rect>.96 and inkf<.1)
        out.append(dict(box=(x,y,w,h),mask=c,area=ar/px/px,rect=rect,ink=inkf,label=bool(label),con=con,near=bool(near)))
    return dict(im=im,scale=sc,conf=st,framed=fr,pieces=out)
if __name__=='__main__':
    import random,glob
    random.seed(int(sys.argv[1])); fs=random.sample(sorted(glob.glob(str(D/'img/*.jpg'))),24); S=np.full((4*340,6*330,3),255,np.uint8)
    for i,f in enumerate(fs):
        r=pieces(f); im=r['im'].copy()
        for p in r['pieces']:
            x,y,w,h=p['box']; cn,_=cv2.findContours(p['mask'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im[y:y+h,x:x+w],cn,-1,(0,0,255) if p['label'] else (0,200,0),max(2,im.shape[0]//200))
        s=320/max(im.shape[:2]); q=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y,x=(i//6)*340,(i%6)*330; S[y:y+q.shape[0],x:x+q.shape[1]]=q; cv2.putText(S,f"{pathlib.Path(f).stem[:18]} {r['scale']:.1f}px/mm {r['conf']:.2f}",(x+2,y+334),0,.4,(200,0,0),1)
    cv2.imwrite(sys.argv[2],S)
