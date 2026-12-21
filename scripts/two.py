"""two.py OUT a+b ... : fronts over backs, clean, for showing people"""
import pickle,sys,cv2,numpy as np
from show import cut
import view
F=pickle.load(open('../data/strong.pkl','rb')); by={o['a']+'+'+o['b']:o for o in F['out']}; L=[by[k] for k in sys.argv[2:]]; S=620; Z=np.full((2*S+110,len(L)*S,3),255,np.uint8)
for n,o in enumerate(L):
    for q,(P,x) in enumerate(((F['P1'],o),(F['P2'],o['back']))):
        c,_=view.join(P,x); s=min((S-40)/max(c.shape[:2]),1.3); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y=50+q*S+(S-c.shape[0])//2; xx=n*S+(S-c.shape[1])//2; Z[y:y+c.shape[0],xx:xx+c.shape[1]]=c
    t=f"{o['a'].upper()} + {o['b'].upper()}"; w=cv2.getTextSize(t,0,.9,2)[0][0]; cv2.putText(Z,t,(n*S+(S-w)//2,2*S+90),0,.9,(60,60,60),2,cv2.LINE_AA)
cv2.putText(Z,'front',(12,40),0,.9,(150,150,150),2,cv2.LINE_AA); cv2.putText(Z,'back',(12,S+70),0,.9,(150,150,150),2,cv2.LINE_AA); cv2.imwrite(sys.argv[1],Z,[1,92])
