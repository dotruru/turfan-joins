"""clean picture of one or more joins for showing people: ink-coloured holes filled, white background. show.py FILE OUT a+b a+b ..."""
import pickle,sys,cv2,numpy as np
import view
from scipy import ndimage as nd
_c=view.cut
def cut(p):
    q,m=_c(p); h=nd.binary_fill_holes(m)&~m; g=cv2.cvtColor(q,cv2.COLOR_BGR2GRAY); l,n=nd.label(h)
    if n:
        med=nd.median(g,l,range(1,n+1)); sz=nd.sum(h,l,range(1,n+1)); bg=np.median(g[~nd.binary_fill_holes(m)]) if (~m).any() else 0
        keep=[i+1 for i in range(n) if sz[i]<14*64]; m=m|np.isin(l,keep)          # small holes inside letters are ink, not missing paper
    return q,m
view.cut=cut
if __name__=='__main__':
    F=pickle.load(open(f'../data/{sys.argv[1]}.pkl','rb')); by={}
    for o in F['out']:
        k=o['a']+'+'+o['b']
        if k not in by or o['f']['L']>by[k]['f']['L']: by[k]=o
    S=700; L=[by[k] for k in sys.argv[3:]]; C=3; R=-(-len(L)//C); Z=np.full((R*(S+50)+10,C*S,3),255,np.uint8)
    for n,o in enumerate(L):
        c,_=view.join(F['P'],o); s=min((S-50)/max(c.shape[:2]),1.2); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y,x=(n//C)*(S+50)+15,(n%C)*S+(S-c.shape[1])//2; Z[y:y+c.shape[0],x:x+c.shape[1]]=c; t=f"{o['a'].upper()} + {o['b'].upper()}"; w=cv2.getTextSize(t,0,.8,2)[0][0]; cv2.putText(Z,t,((n%C)*S+(S-w)//2,(n//C)*(S+50)+S+20),0,.8,(60,60,60),2,cv2.LINE_AA)
    cv2.imwrite(sys.argv[2],Z,[1,92])
