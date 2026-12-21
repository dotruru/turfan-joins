"""pictures of the U 2116 + U 1547 finding for showing people. fig.py -> notes/u2116-u1547-reading.jpg, notes/u2116-u1547-linecount.jpg"""
import big,cv2,numpy as np,pickle
from PIL import Image,ImageDraw,ImageFont
import os; S='../out/'; os.makedirs(S,exist_ok=True); N='../notes/'
FT='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'; F=lambda s:ImageFont.truetype(FT,s)
INK=(45,45,45); GREY=(125,125,125); LIGHT=(175,175,175)
for _t in big.top():
    if (_t['a'],_t['b'])==('u2116','u1547'): big.fillink(_t)
def pil(C): return Image.fromarray(cv2.cvtColor(C,cv2.COLOR_BGR2RGB))
def tag(d,x,y,n,r=19):
    d.ellipse((x-r,y-r,x+r,y+r),fill=INK); f=F(24); w=d.textlength(str(n),font=f); d.text((x-w/2,y-15),str(n),font=f,fill=(255,255,255))
def closeup(z=2.25,box=(480,372,712,652),gap=110):
    """the shared line at the tear: apart and together"""
    IA,MA,IB,MB=big.comp('u2116','u1547',1); x0,y0,x1,y1=box
    def comp(dx):
        C=np.full(IA.shape[:2]+(3,),255,np.uint8); Cw=np.full((IA.shape[0],IA.shape[1]+dx,3),255,np.uint8); Cw[:,:IA.shape[1]][MA]=IA[MA]; sh=np.zeros_like(Cw); m2=np.zeros(Cw.shape[:2],bool); sh[:,dx:dx+IB.shape[1]]=IB[:,:Cw.shape[1]-dx]; m2[:,dx:dx+MB.shape[1]]=MB[:,:Cw.shape[1]-dx]; keep=m2&~np.pad(MA,((0,0),(0,dx)))if dx else m2&~MA; Cw[keep]=sh[keep]; return Cw
    a=comp(0)[y0:y1,x0:x1]; b=comp(gap)[y0:y1,x0:x1+gap]; up=lambda c:cv2.resize(c,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC); return up(b),up(a)
def reading():
    C=big.picture('u2116','u1547',1,1.); h,w=C.shape[:2]; W=1500; ox=(W-w)//2; top=120; apart,tog=closeup(); ch=apart.shape[0]
    H=top+h+40+380+70+ch+290; Z=Image.new('RGB',(W,H),(255,255,255)); Z.paste(pil(C),(ox,top)); d=ImageDraw.Draw(Z)
    d.text((50,36),'front of the page',font=F(34),fill=GREY)
    P=lambda x,y:(ox+x,top+y)
    # tags: (number, tag position, leader end)
    for n,(tx,ty),(lx,ly) in ((1,(312,52),(312,112)),(2,(648,338),(598,418)),(3,(592,858),(592,800)),(4,(742,238),(724,300))):
        d.line((*P(tx,ty),*P(lx,ly)),fill=INK,width=2); tag(d,*P(tx,ty),n)
    y=top+h+40; rows=((1,'like the land [of a Buddha], [lovely] to look at','如佛淨土','left piece'),(2,'four','四','right piece'),(3,'jewel','寶','left piece'),(4,'cushions [spread on them]','敷','right piece'))
    for i,(n,en,zh,pc) in enumerate(rows):
        yy=y+i*62; tag(d,70,yy+22,n); d.text((108,yy),en,font=F(34),fill=INK); d.text((930,yy),zh,font=F(34),fill=INK); d.text((1130,yy+4),pc,font=F(30),fill=GREY)
    y+=4*62+18; d.text((50,y),'Read 1, 2, 3, 4. That is the order of the Chinese original,',font=F(34),fill=INK); d.text((50,y+46),'and it passes back and forth between the two pieces.',font=F(34),fill=INK); y+=46
    y+=70; d.line((50,y,W-50,y),fill=LIGHT,width=1); y+=24
    d.text((50,y),'the tear between 2 and 3',font=F(30),fill=GREY); y+=52
    Z.paste(pil(apart),(50,y)); Z.paste(pil(tog),(50+apart.shape[1]+60,y)); d.text((50,y+ch+8),'apart',font=F(28),fill=GREY); d.text((50+apart.shape[1]+60,y+ch+8),'together: a pen stroke runs on across the tear',font=F(28),fill=GREY)
    y+=ch+62; d.text((50,y),'U 2116 (left, catalogued "unidentified") + U 1547 (right, Golden Light Sutra)',font=F(30),fill=INK)
    d.text((50,y+42),'Possible join, not yet checked by an expert. Each word as read in the Berlin catalogue (left piece)',font=F(26),fill=GREY)
    d.text((50,y+76),'and by P. Zieme, 1996 (right piece). Reading 2 and 3 together as "four jewels" is the proposal.',font=F(26),fill=GREY)
    d.text((50,y+116),'Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin',font=F(22),fill=LIGHT)
    Z=Z.crop((0,0,W,y+160)); Z.save(N+'u2116-u1547-reading.jpg',quality=92); return Z.size
def linecount():
    """top: intact left end of another leaf of the same book (Mainz 1011). bottom: our two pieces. same scale, same window round the string hole"""
    C=big.picture('u2116','u1547',1,1.); h,w=C.shape[:2]; W=1500; ox=(W-w)//2; R=pickle.load(open(S+'ring2.pkl','rb'))['front']
    M=cv2.imread('../data/img_mainz/mainz1011_seite1.jpg'); k=8/5.313; x0,y0,x1,y1=132,199,1036,900; Mc=cv2.resize(M[y0:y1,x0:x1],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); mh,mw=Mc.shape[:2]; mx=(W-mw)//2
    t1=150; t2=t1+mh+190; Z=Image.new('RGB',(W,t2+h+480),(255,255,255)); d=ImageDraw.Draw(Z)
    def nums(xs,y):
        for i,x in enumerate(xs):
            t=str(i+1); f=F(34); tw=d.textlength(t,font=f); d.text((x-tw/2,y),t,font=f,fill=INK if 6<=i+1<=8 else GREY)
    d.text((50,30),'another page of the same book',font=F(34),fill=GREY); Z.paste(pil(Mc),(mx,t1)); nums([mx+(x-x0)*k for x in (185,265,358,440,533,619,703,805,904,991)],t1-50)
    d.text((50,t2-120),'our two pieces, same scale',font=F(34),fill=GREY); Z.paste(pil(C),(ox,t2)); nums([ox+x for x in (52,188,312,456,590,722,842,966,1116,1252)],t2-50)
    cx,cy,r=ox+R['cx'],t2+R['cy'],R['R']*8
    for a in np.arange(0,360,3.):
        x,y=cx+r*np.cos(np.deg2rad(a)),cy+r*np.sin(np.deg2rad(a)); d.ellipse((x-2.2,y-2.2,x+2.2,y+2.2),fill=INK)
    y=t2+h+30
    for i,t in enumerate(('Lines are numbered from the first one that survives on each.','Top: the red ring round the string hole interrupts lines 6, 7 and 8.','Bottom: in the join the ring (dotted) would do the same,','and the blank strip of the left piece would lie inside it.','The record of the left piece takes that strip for the page margin.')):
        d.text((50,y+i*52),t,font=F(32),fill=INK)
    y+=5*52+24; d.text((50,y),'Top: Mainz 1011. Bottom: U 2116 + U 1547, possible join, not yet checked by an expert.',font=F(25),fill=GREY)
    d.text((50,y+36),'Dotted ring: 3 cm radius, as the catalogue gives, drawn round the string hole of the right piece.',font=F(25),fill=GREY)
    d.text((50,y+76),'Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin',font=F(22),fill=LIGHT)
    Z=Z.crop((0,0,W,y+120)); Z.save(N+'u2116-u1547-linecount.jpg',quality=92); return Z.size
def back():
    """the other face: the sands of the Ganges, and the line that runs from the left piece on to the right piece"""
    C=big.picture('u2116','u1547',2,1.); h,w=C.shape[:2]; W=1500; ox=(W-w)//2; top=110
    Z=Image.new('RGB',(W,top+h+620),(255,255,255)); Z.paste(pil(C),(ox,top)); d=ImageDraw.Draw(Z); d.text((50,36),'back of the page',font=F(34),fill=GREY)
    P=lambda x,y:(ox+x,top+y)
    for n,(tx,ty),(lx,ly) in ((1,(190,1012),(190,968)),(2,(600,212),(600,262)),(3,(668,752),(628,668)),(4,(1140,128),(1140,176))):
        d.line((*P(tx,ty),*P(lx,ly)),fill=INK,width=2); tag(d,*P(tx,ty),n)
    y=top+h+50; rows=((1,'Buddhas as many as the sands [of the Ganges]','恒河沙等諸佛','left piece'),(2,'the end of a verb: "... they deigned to"','','left piece'),(3,'a full stop, then "that ..."','','right piece'),(4,'like heavenly ... flowers of every kind','雨諸天花','right piece'))
    for i,(n,en,zh,pc) in enumerate(rows):
        yy=y+i*62; tag(d,70,yy+22,n); d.text((108,yy),en,font=F(34),fill=INK); d.text((930,yy),zh,font=F(34),fill=INK); d.text((1200,yy+4),pc,font=F(30),fill=GREY)
    y+=4*62+18
    for i,t in enumerate(('1 comes before 4, as in the Chinese original.','In the join, 2 and 3 are one line: it starts on the left piece and ends on the right piece.','The word "Buddha" is written in red: here in 1, and on the front of the right piece.')): d.text((50,y+i*46),t,font=F(32),fill=INK)
    y+=3*46+30; d.text((50,y),'U 2116 (left, catalogued "unidentified") + U 1547 (right, Golden Light Sutra)',font=F(30),fill=INK)
    d.text((50,y+42),'Possible join, not yet checked by an expert. Readings: Berlin catalogue; P. Zieme 1996.',font=F(26),fill=GREY)
    d.text((50,y+80),'Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin',font=F(22),fill=LIGHT)
    Z=Z.crop((0,0,W,y+125)); Z.save(N+'u2116-u1547-back.jpg',quality=92); return Z.size
def tail(z=3.0):
    """the complete word 'four' in line 6 of U 1547 next to the broken one at the tear (line 1 + U 2116 line 5), same scale, aligned where the tail begins"""
    IA,MA,IB,MB=big.comp('u2116','u1547',1); C=np.full(IA.shape,255,np.uint8); C[MB]=IB[MB]; C[MA]=IA[MA]
    T6,E6=408,510; T1=487; up=lambda c:cv2.resize(c,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC)
    above,below=205,160
    L=up(C[T6-above:T6+below,1195:1325]); R=up(C[T1-above:T1+below,525:655]); h=L.shape[0]; wL,wR=L.shape[1],R.shape[1]
    W=1500; top=150; xL=190; xR=xL+wL+330; H=top+h+420; Z=Image.new('RGB',(W,H),(255,255,255)); Z.paste(pil(L),(xL,top)); Z.paste(pil(R),(xR,top)); d=ImageDraw.Draw(Z)
    d.text((50,36),'the same word twice on the front',font=F(34),fill=GREY)
    d.text((xL,top-44),'written whole, 5 lines to the right',font=F(26),fill=GREY); d.text((xR,top-44),'at the tear, with the left piece attached',font=F(26),fill=GREY)
    y0=top+int(above*z); y1=top+int((above+E6-T6)*z)
    for y,lab in ((y0,'tail begins'),(y1,'tail ends')):
        for x in range(xL-40,xR+wR+40,14): d.line((x,y,x+7,y),fill=(60,60,60),width=2)
        d.text((xL+wL+48,y-34),lab,font=F(24),fill=INK)
    mm=(E6-T6)/8.; xm=xL+wL+150; d.line((xm,y0+6,xm,y1-6),fill=INK,width=3)
    for yy in (y0+6,y1-6): d.line((xm-9,yy,xm+9,yy),fill=INK,width=3)
    d.text((xm+16,(y0+y1)//2-16),'12 to 13 mm',font=F(26),fill=INK)   # bar drawn at 12.75 mm; measured 11.9 to 12.8 depending on where the letter body is taken to end
    # the tear on the right panel
    yt=top+int((above+542-T1)*z); d.line((xR+wR+10,yt,xR+wR+46,yt),fill=INK,width=3); d.text((xR+wR+54,yt-16),'tear',font=F(24),fill=INK)
    d.text((xR+wR+14,yt-112),'right piece',font=F(22),fill=GREY); d.text((xR+wR+14,yt-84),'U 1547',font=F(22),fill=GREY); d.text((xR+wR+14,yt+36),'left piece',font=F(22),fill=GREY); d.text((xR+wR+14,yt+64),'U 2116',font=F(22),fill=GREY)
    y=top+h+34
    for s in ('Left: the word "four" (tört), complete. Its last letter ends in a long plain tail.','Right: at the tear only the last letters of a word survive on the right-hand piece.','The editor restored it as the same word. Its tail is cut off by the tear.','The plain stroke that starts the left-hand piece is as long as the missing part,','and letters begin again where the tail should end.'):
        d.text((50,y),s,font=F(30),fill=INK); y+=46
    y+=14; d.text((50,y),'U 2116 + U 1547, possible join, not yet checked by an expert. Both words as read by P. Zieme, 1996;',font=F(24),fill=GREY)
    d.text((50,y+32),'the measuring is mine. The catalogue reads the next word on the left piece as "jewel" (ärdini).',font=F(24),fill=GREY); y+=32
    d.text((50,y+34),'Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin',font=F(22),fill=LIGHT)
    Z=Z.crop((0,0,W,y+80)); Z.save(N+'u2116-u1547-tail.jpg',quality=92); return Z.size

if __name__=='__main__':
    import sys
    print(tail()) if 'tail' in sys.argv else print(back()) if 'back' in sys.argv else print(reading(),linecount())
