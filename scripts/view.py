"""paste a proposed join together from the original photos, both sides. python view.py SIDE OUT.jpg rank rank ..."""
import cv2,numpy as np,pickle,sys
from match import turn
D='../data/'; PXMM=8.
def cut(p):
    im=cv2.imread(D+'img/'+p['file']); x,y,w,h=p['box']; s=PXMM/p['scale']; q=cv2.resize(im[y:y+h,x:x+w],(round(w*s),round(h*s)),interpolation=cv2.INTER_CUBIC if s>1 else cv2.INTER_AREA); m=cv2.resize(p['mask'].astype(np.float32),(q.shape[1],q.shape[0]))>.5; return q,m
def rot(q,m,d):
    f=m.astype(np.float32); return np.dstack([turn(q[...,c].astype(np.float32),d) for c in range(3)]),turn(f,d)>.5
def join(P,o,gap=0):
    a,b=P[o['i']],P[o['j']]; qa,ma=cut(a); qb,mb=cut(b); k=PXMM/4.
    # fine.prep pads 6 px (4 px/mm) round each piece before turning; do the same so the shift means the same
    pad=round(6*k); qa=cv2.copyMakeBorder(qa,pad,pad,pad,pad,cv2.BORDER_CONSTANT); ma=np.pad(ma,pad); qb=cv2.copyMakeBorder(qb,pad,pad,pad,pad,cv2.BORDER_CONSTANT); mb=np.pad(mb,pad)
    if abs(o['turn'])>.1: qb,mb=rot(qb,mb,o['turn'])
    X,Y=o['x']*k,o['y']*k; X,Y=round(X),round(Y); ox,oy=max(0,-X),max(0,-Y); W=max(ox+qa.shape[1],ox+X+qb.shape[1]); H=max(oy+qa.shape[0],oy+Y+qb.shape[0]); C=np.full((H,W,3),255,np.uint8)
    for q,m,x,y in ((qa,ma,ox,oy),(qb,mb,ox+X,oy+Y)): r=C[y:y+q.shape[0],x:x+q.shape[1]]; r[m]=q[m].astype(np.uint8)
    out=C.copy(); z=np.zeros((H,W),np.uint8); z[oy:oy+ma.shape[0],ox:ox+ma.shape[1]][ma]=1; cn,_=cv2.findContours(z,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(out,cn,-1,(0,0,255),1); return C,out
def sheet(P,L,out,cols=4,S=470):
    R=-(-len(L)//cols); Z=np.full((R*(S+26),cols*S,3),255,np.uint8)
    for n,o in enumerate(L):
        c,_=join(P,o); s=min((S-10)/max(c.shape[:2]),1); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y,x=(n//cols)*(S+26),(n%cols)*S; Z[y:y+c.shape[0],x:x+c.shape[1]]=c; cv2.putText(Z,f"#{o.get('n',n)} {o['a']}+{o['b']} p{o['p']:.2f} L{o['f']['L']:.0f} ink{o['f']['inkr']:.2f}",(x+3,y+S+14),0,.42,(160,0,0),1)
    cv2.imwrite(out,Z)
if __name__=='__main__':
    F=pickle.load(open(D+f'found{sys.argv[1]}.pkl','rb')); L=[]
    for r in sys.argv[3:]:
        for n in (range(*map(int,r.split('-'))) if '-' in r else [int(r)]): o=F['out'][n]; o['n']=n; L.append(o)
    sheet(F['P'],L,sys.argv[2])
