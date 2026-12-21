"""picture of the three pieces U 2478 + U 2670 + U 3579 round one drawn circle. fig3.py -> ../notes/u2478-u2670-u3579-circle.jpg
the circle is fitted to U 2670 and U 2478 only; the picture shows where it falls on U 3579"""
import pickle,cv2,numpy as np,three,crossview,pieces,fillmask,circlefit as cf,ring
from scipy import ndimage as nd
from PIL import Image,ImageDraw,ImageFont
N='../notes/'; FT='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'; F=lambda s:ImageFont.truetype(FT,s)
INK=(45,45,45); GREY=(125,125,125); LIGHT=(175,175,175); RED=(196,38,38)
def pil(C): return Image.fromarray(cv2.cvtColor(C,cv2.COLOR_BGR2RGB))
def faces():
    Fc=pickle.load(open('../data/cross.pkl','rb')); P={n:fillmask.fixed(p) for n,p in pieces.load({'u2670','u2478','u3579'}).items()}
    o1=crossview.strict(Fc,15.)[2]; assert {o1['a'],o1['b']}=={'u2670','u2478'}; b1=dict(o1['back'],a=o1['a'],b=o1['b'])
    o2=max((o for o in Fc['out'] if {o['a'],o['b']}=={'u3579','u2670'} and o.get('back')),key=lambda o:o['s']); b2=dict(o2['back'],a=o2['a'],b=o2['b'])
    same=(o1['sa'] if o1['a']=='u2670' else o1['sb'])==(o2['sa'] if o2['a']=='u2670' else o2['sb']); out=[]
    for p1,p2 in ((o1 if same else b1,o2),(b1 if same else o1,b2)):
        L1,I3,M3,iou,ang=three.three(P,p1,p2,'u2670'); IA,MA,IB,MB=L1; pc={p1['a']:(IA,MA),p1['b']:(IB,MB),'u3579':(I3,M3)}
        D=np.maximum.reduce([nd.distance_transform_edt(~m) for _,m in pc.values()]); yx=np.unravel_index(np.argmin(D),D.shape); meet=(yx[1],yx[0])
        a=cf.arc_on(*pc['u2670'],meet); b=cf.arc_on(*pc['u2478'],meet); c=cf.geo(np.vstack([a[1],b[1]]),b[0]); d3=ring.dip(*pc['u3579'],c)
        al=MA|MB|M3; ys,xs=np.nonzero(al); x0,y0,x1,y1=xs.min()-12,ys.min()-12,xs.max()+12,ys.max()+12; C=np.full(IA.shape,255,np.uint8)
        for nm in ('u2478','u2670','u3579'):
            I,M=pc[nm]; m=M&(C.sum(2)==765); C[m]=I[m]
        box={nm:(np.nonzero(M)[1].min()-x0,np.nonzero(M)[0].min()-y0,np.nonzero(M)[1].max()-x0,np.nonzero(M)[0].max()-y0) for nm,(I,M) in pc.items()}
        out.append(dict(C=C[y0:y1,x0:x1],c=(c[0]-x0,c[1]-y0,c[2]),box=box,dip=d3)); print('face: circle diameter %.1f mm; on U 3579 the line is %+.2f mm from it (stands out %.1f)'%(2*c[2]/8,d3[0],d3[1]))
    return out
def dashed(d,c,z,ox,oy,col=RED,w=3,on=5.,off=7.):
    cx,cy,r=ox+c[0]*z,oy+c[1]*z,c[2]*z
    for a in np.arange(0,360,on+off): d.arc((cx-r,cy-r,cx+r,cy+r),a,a+on,fill=col,width=w)
def make():
    A,B=faces(); W=1500; z=min(690/A['C'].shape[1],690/B['C'].shape[1],900/A['C'].shape[0],900/B['C'].shape[0]); top=118
    sm=lambda C:cv2.resize(C,None,fx=z,fy=z,interpolation=cv2.INTER_AREA); a,b=sm(A['C']),sm(B['C']); h=max(a.shape[0],b.shape[0]); half=22*8; zz=686/(2*half)
    H=top+h+78+70+686+60+5*48+150; Z=Image.new('RGB',(W,H),(255,255,255)); d=ImageDraw.Draw(Z)
    for k,(X,im,lab,x0) in enumerate(((A,a,'front',40+(690-a.shape[1])//2),(B,b,'back',770+(690-b.shape[1])//2))):
        Z.paste(pil(im),(x0,top)); d.text((40+730*k,36),lab,font=F(34),fill=GREY)
        for nm,(bx0,by0,bx1,by1) in X['box'].items():
            t='U '+nm[1:]; f=F(26); w=d.textlength(t,font=f); cx=x0+(bx0+bx1)/2*z
            if nm=='u3579': d.text((cx-w/2,top+by1*z+10),t,font=f,fill=GREY)
            else: d.text((cx-w/2,top+by0*z-38),t,font=f,fill=GREY)
    y=top+h+78; d.line((40,y-22,W-40,y-22),fill=LIGHT,width=1); d.text((40,y),'the circle on the front, close up',font=F(34),fill=GREY); y+=70
    cx,cy,r=A['c']; C=cv2.copyMakeBorder(A['C'],half,half,half,half,cv2.BORDER_CONSTANT,value=(255,255,255)); x0,y0=int(round(cx)),int(round(cy)); crop=C[y0:y0+2*half,x0:x0+2*half]; crop=cv2.resize(crop,(686,686),interpolation=cv2.INTER_CUBIC)
    Z.paste(pil(crop),(40,y)); Z.paste(pil(crop),(774,y)); dashed(d,(half+cx-x0,half+cy-y0,r),zz,774,y)
    d.text((40,y+686+10),'as photographed',font=F(26),fill=GREY); d.text((774,y+686+10),'dashed: circle fitted to U 2478 and U 2670 only',font=F(26),fill=GREY); y+=686+72
    for i,(t,col) in enumerate((('Three pieces, kept under three numbers.',INK),('Each has part of a circle drawn where the binding string went.',INK),('Fitted edge to edge, the three parts make one circle, 29 mm across.',INK),('The line on U 3579 lies within 0.3 mm of the dashed circle, front and back.',INK),('U 3579 was placed by its torn edge only. The circle was not used.',INK))): d.text((40,y+i*48),t,font=F(34),fill=col)
    y+=5*48+16; d.text((40,y),'A candidate join found by the search. No expert has checked it.',font=F(30),fill=GREY)
    d.text((40,y+50),'U 2478, U 2670, U 3579. Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin',font=F(20),fill=LIGHT)
    Z=Z.crop((0,0,W,y+92)); Z.save(N+'u2478-u2670-u3579-circle.jpg',quality=90); print(Z.size)
if __name__=='__main__': make()
