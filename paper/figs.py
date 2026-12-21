"""Pictures for the paper and the check sheets. No words are drawn into the pictures except piece numbers, line tags and a 1 cm bar; captions and the credit line are set in the text.
Uses the original scripts' compositors (big.py, fig.py, fig3.py) unchanged. Run from paper/: ../.venv/bin/python figs.py -> fig/*.jpg"""
import sys,os; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np,cv2,big,fig,fig3
from PIL import Image,ImageDraw,ImageFont
O='../paper/fig/'; FT='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'; F=lambda s:ImageFont.truetype(FT,s); INK=(45,45,45); GREY=(110,110,110); RED=(196,38,38)
pil=lambda C:Image.fromarray(cv2.cvtColor(C,cv2.COLOR_BGR2RGB))
def bar(d,x,y,px_per_mm,mm=10,fs=40):
    d.line((x,y,x+mm*px_per_mm,y),fill=INK,width=4)
    for xx in (x,x+mm*px_per_mm): d.line((xx,y-10,xx,y+10),fill=INK,width=4)
    d.text((x+mm*px_per_mm+12,y-fs*.62),'1 cm' if mm==10 else '%d mm'%mm,font=F(fs),fill=INK)
def joined(side,tags,labels,name):
    C=big.picture('u2116','u1547',side,1.); h,w=C.shape[:2]; top=84; Z=Image.new('RGB',(w+40,h+top+76),(255,255,255)); Z.paste(pil(C),(20,top)); d=ImageDraw.Draw(Z)
    for n,(tx,ty),(lx,ly) in tags: d.line((20+tx,top+ty,20+lx,top+ly),fill=INK,width=2); fig.tag(d,20+tx,top+ty,n)
    for t,x in labels: d.text((x,10),t,font=F(46),fill=GREY)
    bar(d,30,h+top+44,8); Z.save(O+name,quality=90); print(name,Z.size)
joined(1,((1,(312,52),(312,112)),(2,(648,338),(598,418)),(3,(592,858),(592,800)),(4,(742,238),(724,300))),(('U 2116',200),('U 1547',900)),'u2116_front.jpg')
joined(2,((1,(190,1012),(190,968)),(2,(600,212),(600,262)),(3,(668,752),(628,668)),(4,(1296,112),(1300,166))),(('U 2116',200),('U 1547',900)),'u2116_back.jpg')
apart,tog=fig.closeup(); pil(apart).save(O+'u2116_tear_apart.jpg',quality=92); pil(tog).save(O+'u2116_tear_together.jpg',quality=92); print('tear',apart.shape,tog.shape)
# the complete word (line 6 of U 1547) and the stroke at the tear, same scale, 4x
IA,MA,IB,MB=big.comp('u2116','u1547',1); C=np.full(IA.shape,255,np.uint8); C[MB]=IB[MB]; C[MA]=IA[MA]; z=4
for nm,(y0,y1,x0,x1),marks in (('u2116_word_whole.jpg',(350,560,1195,1325),((408,''),(413.5,'tail begins'),(419,''),(510,'ink ends'))),('u2116_word_tear.jpg',(430,660,525,655),((487,'tail begins'),(539,'tear'),(594,'widens'),(612,'first tooth')))):
    c=cv2.resize(C[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC); Z=Image.new('RGB',(c.shape[1]+330,c.shape[0]),(255,255,255)); Z.paste(pil(c),(0,0)); d=ImageDraw.Draw(Z)
    for yy,t in marks:
        Y=(yy-y0)*z
        if t!='tail begins' or len(marks)==4 and marks[0][1]=='tail begins': d.line((c.shape[1]-40,Y,c.shape[1]+16,Y),fill=INK,width=3)
        d.text((c.shape[1]+26,Y-27),t,font=F(42),fill=INK)
    bar(d,c.shape[1]+24,c.shape[0]-30,8*z,mm=5)
    Z.save(O+nm,quality=92); print(nm,Z.size)
# three pieces
A,B=fig3.faces()
for X,nm in ((A,'three_front.jpg'),(B,'three_back.jpg')):
    Cc=X["C"]; top=66; Z=Image.new("RGB",(Cc.shape[1],Cc.shape[0]+top+84),(255,255,255)); Z.paste(pil(Cc),(0,top)); d=ImageDraw.Draw(Z)
    for k,(bx0,by0,bx1,by1) in X['box'].items():
        t='U '+k[1:]; w=d.textlength(t,font=F(40)); cx=(bx0+bx1)/2
        d.text((cx-w/2,top+by1+8) if k=='u3579' else (cx-w/2,top+by0-50),t,font=F(40),fill=GREY)
    bar(d,10,Cc.shape[0]+top+50,8); Z.save(O+nm,quality=90); print(nm,Z.size)
for X,tagn in ((A,'front'),(B,'back')):
    half=22*8; cx,cy,r=X['c']; Cc=cv2.copyMakeBorder(X['C'],half,half,half,half,cv2.BORDER_CONSTANT,value=(255,255,255)); x0,y0=int(round(cx)),int(round(cy)); crop=cv2.resize(Cc[y0:y0+2*half,x0:x0+2*half],(704,704),interpolation=cv2.INTER_CUBIC)
    pil(crop).save(O+f'three_circle_{tagn}_plain.jpg',quality=92); Z=pil(crop); d=ImageDraw.Draw(Z); fig3.dashed(d,(half+cx-x0,half+cy-y0,r),2.0,0,0); Z.save(O+f'three_circle_{tagn}_fit.jpg',quality=92)
# the archive's photographs as they are (reduced), for the check sheets
for f in ('u2116seite1','u2116seite2','u1547seite1','u1547seite2','u2478seite1','u2478seite2','u2670seite1','u2670seite2','u3579seite1','u3579seite2'):
    im=cv2.imread('../data/img/'+f+'.jpg'); k=900/max(im.shape[:2]); cv2.imwrite(O+'raw_'+f+'.jpg',cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,88])
print('done')
