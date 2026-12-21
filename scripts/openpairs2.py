"""second sheet: the open pairs of the cross-side search (front and back of each). openpairs2.py -> notes/open-pairs-2.jpg"""
import pickle,cv2,numpy as np,crossview,joinlayers,fillmask
from PIL import Image,ImageDraw,ImageFont
from openpairs import pil,fit,wrap,nice,F,INK,GREY,LIGHT
PAIRS=[(4,'U 5393: Buddhist narrative, unidentified (KOHD digital record 00000922); U 6144: not found in any catalogue I could open','red margin line of one piece runs on into the other within 2 mm on both faces; three text lines run on within 1.5 mm'),
 (5,'both in VOHD 13,24 (nos. 331, 330) as separate pieces of unknown place; no join recorded','catalogue readings meet at the tear: "ikinti T/[" on U 1315, "t]ugum ažun" on U 1314. But on one face the text lines step 3 to 4 mm sideways at the tear'),
 (8,'not found in any catalogue I could open','glass labels S 2 B No 300 and T II S 2 B No 318; text lines 4 degrees apart on one face: weak'),
 (11,'U 764: unidentified Buddhist text (KOHD digital record 00001195); U 6560: not found','short contact, paper colours differ: weak')]
if __name__=='__main__':
    Fc=pickle.load(open('../data/cross.pkl','rb')); L=crossview.strict(Fc,15.); P={n:fillmask.fixed(p) for n,p in Fc['pieces'].items()}
    W=1500; cw,ch=440,330; rowh=ch+40; top=110; Z=Image.new('RGB',(W,top+len(PAIRS)*rowh+90),(255,255,255)); d=ImageDraw.Draw(Z)
    d.text((50,30),'More pairs whose torn edges fit on both faces. None has been checked by an expert.',font=F(28),fill=INK)
    d.text((50,70),'one face',font=F(22),fill=GREY); d.text((50+cw+20,70),'the other face',font=F(22),fill=GREY)
    for n,(k,what,note) in enumerate(PAIRS):
        o=L[k]; y=top+n*rowh
        for j,oo in enumerate((o,dict(o['back'],a=o['a'],b=o['b']))):
            IA,MA,IB,MB=joinlayers.layers(P,oo); C=np.full(IA.shape,255,np.uint8); C[MA]=IA[MA]; C[MB&~MA]=IB[MB&~MA]; al=MA|MB; ys,xs=np.nonzero(al); C=fit(C[ys.min():ys.max()+1,xs.min():xs.max()+1],cw,ch); Z.paste(pil(C),(50+j*(cw+20),y+(ch-C.shape[0])//2))
        x=50+2*(cw+20)+10; d.text((x,y+40),f"{nice(o['a'])} + {nice(o['b'])}",font=F(34),fill=INK)
        d.text((x,y+92),'edges touch along %d mm and %d mm'%(round(o['f']['L']),round(o['back']['f']['L'])),font=F(21),fill=GREY)
        for i,line in enumerate(wrap(d,what,F(21),W-x-40)+['']+wrap(d,note,F(21),W-x-40)): d.text((x,y+128+i*28),line,font=F(21),fill=INK)
        d.line((50,y+rowh-12,W-50,y+rowh-12),fill=(225,225,225),width=1)
    y=top+len(PAIRS)*rowh+10
    d.text((50,y),'Found by matching side 1 of one piece with side 2 of the other on photographs of the Digital Turfan Archive.',font=F(22),fill=GREY)
    d.text((50,y+32),'Depositum der BERLIN-BRANDENBURGISCHEN AKADEMIE DER WISSENSCHAFTEN in der Staatsbibliothek zu Berlin',font=F(20),fill=LIGHT)
    Z.save('../notes/open-pairs-2.jpg',quality=90); print(Z.size,[ (L[k]['a'],L[k]['b']) for k,_,_ in PAIRS])
