"""one sheet of the open pairs (front and back of each), for showing to someone who can read them. openpairs.py -> notes/open-pairs.jpg"""
import big,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
FT='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'; F=lambda s:ImageFont.truetype(FT,s)
INK=(45,45,45); GREY=(125,125,125); LIGHT=(175,175,175)
PAIRS=[('u1349','u1313','Faxiang compendium (VOHD 13,24 nos. 352, 329): same manuscript, no join recorded','red margin lines 185 mm apart in the join; the book has 180 to 193 mm'),
 ('u4412','u4359','block print, Aparimitāyus sutra (VOHD 13,19 nos. 184, 151)','catalogue readings are consecutive lines of one verse'),
 ('u4058','u4012','block print (VOHD 13,19 nos. 169, 123)','U 4058 has syllables the cataloguer restored at the break of U 4012'),
 ('u4366','u4226','block print (VOHD 13,19 nos. 179, 145)','catalogue places U 4366 elsewhere, but calls its place undetermined'),
 ('u4228','u4056','block print, Sitātapatrā (VOHD 13,19 nos. 8, 11)','catalogued as two copies of one page; line spacing and find marks differ'),
 ('u3810','u3780','not found in any catalogue volume I could open','possibly the Sängim Maitrisimit (labels and look only)'),
 ('u5748','u5741','not found in any catalogue volume I could open','both carry the find mark T II Y 18'),
 ('u2829','u2891','not found in any catalogue volume I could open','both carry the find mark T II S 32a'),
 ('u2671','u3033','not found in any catalogue volume I could open','red writing on both; glass labels name two different sites'),
 ('u5119','u5127','U 5119: unidentified Buddhist text (KOHD digital); U 5127: not found','')]
def pil(C): return Image.fromarray(cv2.cvtColor(C,cv2.COLOR_BGR2RGB))
def fit(C,w,h):
    s=min(w/C.shape[1],h/C.shape[0],1.2); return cv2.resize(C,None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC)
def wrap(d,text,font,width):
    out=[]; cur=''
    for word in text.split():
        t=(cur+' '+word).strip()
        if d.textlength(t,font=font)<=width: cur=t
        else: out.append(cur); cur=word
    if cur: out.append(cur)
    return out
def nice(s): return 'U '+s[1:].lstrip('0')
if __name__=='__main__':
    T={(t['a'],t['b']):t for t in big.top()}; W=1500
    for a_,b_,_,_ in PAIRS: big.fillink(T[(a_,b_)])
    W=1500; cw,ch=440,330; rowh=ch+40; top=110
    Z=Image.new('RGB',(W,top+len(PAIRS)*rowh+90),(255,255,255)); d=ImageDraw.Draw(Z)
    d.text((50,30),'Other pairs whose torn edges fit on both faces. None has been checked by an expert.',font=F(28),fill=INK)
    d.text((50,70),'front',font=F(22),fill=GREY); d.text((50+cw+20,70),'back',font=F(22),fill=GREY)
    for n,(a,b,what,note) in enumerate(PAIRS):
        t=T[(a,b)]; y=top+n*rowh
        for k,side in enumerate((1,2)):
            C=fit(big.picture(a,b,side,1.),cw,ch); Z.paste(pil(C),(50+k*(cw+20),y+(ch-C.shape[0])//2))
        x=50+2*(cw+20)+10; o=t['o']
        d.text((x,y+40),f'{nice(a)} + {nice(b)}',font=F(34),fill=INK)
        d.text((x,y+92),'edges touch along %d mm (front), %d mm (back)'%(round(o['f']['L']),round(o['back']['f']['L'])),font=F(21),fill=GREY)
        for i,line in enumerate(wrap(d,what,F(21),W-x-40)+([''] if note else [])+wrap(d,note,F(21),W-x-40)):
            d.text((x,y+128+i*28),line,font=F(21),fill=INK if line else GREY)
        d.line((50,y+rowh-12,W-50,y+rowh-12),fill=(225,225,225),width=1)
    y=top+len(PAIRS)*rowh+10
    d.text((50,y),'Found by matching torn edges on photographs of the Digital Turfan Archive. Text read by nobody yet unless stated.',font=F(22),fill=GREY)
    d.text((50,y+32),'Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin',font=F(20),fill=LIGHT)
    Z.save('../notes/open-pairs.jpg',quality=90); print(Z.size)
