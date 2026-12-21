"""joins that hold on both sides. writes data/strong.pkl and contact sheets: front on top, back below"""
import pickle,cv2,numpy as np,sys,json
from show import cut
import view
from truth import cat,sigs
F=pickle.load(open('../data/checked.pkl','rb')); O=[]
for o in F['out']:
    c=o['back']
    if c and c['off']<6 and c['tw']<=5 and min(o['f']['L'],c['f']['L'])>=28: o['tot']=o['s']+c['s']; O.append(o)
O=[o for o in sorted(O,key=lambda o:-o['tot'])]; pickle.dump(dict(P1=F['P1'],P2=F['P2'],out=O),open('../data/strong.pkl','wb')); print(len(O))
for n,o in enumerate(O[:60]): print(n,o['a'],o['b'],round(o['tot'],1),'| front L',round(o['f']['L']),'ink',round(o['f']['inkr'],2),'| back L',round(o['back']['f']['L']),'ink',round(o['back']['f']['inkr'],2),'off',round(o['back']['off'],1),'| hand place',(o['hand'] or (0,0))[1]+1,'KNOWN' if o['known'] else '','| 2008:',[sorted(cat[s]) for s in (min(sigs(F['P1'][o['i']])),min(sigs(F['P1'][o['j']])))])
def sheet(L,out,S=460,C=4):
    R=-(-len(L)//C); Z=np.full((R*(2*S+30),C*S,3),255,np.uint8)
    for n,(k,o) in enumerate(L):
        for q,(P,x) in enumerate(((F['P1'],o),(F['P2'],o['back']))):
            c,_=view.join(P,x); s=min((S-10)/max(c.shape[:2]),1); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y,xx=(n//C)*(2*S+30)+q*S,(n%C)*S; Z[y:y+c.shape[0],xx:xx+c.shape[1]]=c
        cv2.putText(Z,f"{k} {o['a']}+{o['b']} {'KNOWN' if o['known'] else ''}",((n%C)*S+4,(n//C)*(2*S+30)+2*S+16),0,.5,(160,0,0),1)
    cv2.imwrite(out,Z,[1,88])
import os; T='../out/t/'; os.makedirs(T,exist_ok=True)
for a in range(0,32,8): sheet(list(enumerate(O))[a:a+8],T+f's{a}.jpg')
