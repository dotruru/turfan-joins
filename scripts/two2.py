"""side-2 variant of two.py: two2.py OUT a+b ... : fronts over backs, clean, for pairs in data/strong2.pkl (found from the BACK search, checked on the fronts). rows of 4.
env HEAD='text|text': lines printed across the top. env BIG=1: one pair per file at full size, OUT is then a prefix. env COLS=n"""
import pickle,sys,cv2,numpy as np,os
from show import cut
import view
F=pickle.load(open('../data/strong2.pkl','rb')); by={}
for o in F['out']:
    for k in (o['a']+'+'+o['b'],o['b']+'+'+o['a']): by.setdefault(k,o)          # out is sorted by total: the first one is the best
L=[by[k] for k in sys.argv[2:]]
if os.environ.get('BIG'):
    for o in L:
        for q,(P,x) in enumerate(((F['P1'],o['front']),(F['P2'],o))): c,_=view.join(P,x); cv2.imwrite(f"{sys.argv[1]}{o['a']}{o['b']}_{q}.jpg",c,[1,92])
    sys.exit()
hd=[t for t in os.environ.get('HEAD','').split('|') if t]; T=34*len(hd)+(16 if hd else 0)
S=620; C=min(int(os.environ.get('COLS',4)),len(L)); R=-(-len(L)//C); H=2*S+130; Z=np.full((T+R*H,C*S,3),255,np.uint8)
for n,t in enumerate(hd): cv2.putText(Z,t,(12,30+34*n),0,.8,(40,40,200) if n==0 else (90,90,90),2,cv2.LINE_AA)
for n,o in enumerate(L):
    r,cc=divmod(n,C); y0=T+r*H
    for q,(P,x) in enumerate(((F['P1'],o['front']),(F['P2'],o))):
        c,_=view.join(P,x); s=min((S-40)/max(c.shape[:2]),1.3); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y=y0+50+q*S+(S-c.shape[0])//2; xx=cc*S+(S-c.shape[1])//2; Z[y:y+c.shape[0],xx:xx+c.shape[1]]=c
    t=f"{o['a'].upper()} + {o['b'].upper()}"; w=cv2.getTextSize(t,0,.9,2)[0][0]; cv2.putText(Z,t,(cc*S+(S-w)//2,y0+2*S+85),0,.9,(60,60,60),2,cv2.LINE_AA)
    t=f"total {o['tot']:.1f} = back {o['s']:.1f} + front {o['front']['s']:.1f}, front lands {o['front']['off']:.1f} mm off"; w=cv2.getTextSize(t,0,.5,1)[0][0]; cv2.putText(Z,t,(cc*S+(S-w)//2,y0+2*S+112),0,.5,(120,120,120),1,cv2.LINE_AA)
    if cc==0: cv2.putText(Z,'front',(12,y0+40),0,.9,(150,150,150),2,cv2.LINE_AA); cv2.putText(Z,'back',(12,y0+S+70),0,.9,(150,150,150),2,cv2.LINE_AA)
cv2.imwrite(sys.argv[1],Z,[1,92])
