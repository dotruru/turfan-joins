"""which string-hole piece goes with which left piece? fits every left piece against every hole piece on every pairing of photo sides
(seite1+seite1, seite1+seite2, seite2+seite1, seite2+seite2), because the archive does not always put the recto on seite1.
stack4.py LEFT1,LEFT2 HOLE1,HOLE2      e.g. stack4.py u1204,u1215 u0992,u1044"""
import pickle,sys,re,numpy as np,multiprocessing as mp
from join2 import stage1,close
from rescore import feat
if __name__=='__main__':
    Ls,Hs=sys.argv[1].split(','),sys.argv[2].split(',')
    P1=pickle.load(open('../data/ranked1.pkl','rb'))['P']; P2=pickle.load(open('../data/side2.pkl','rb'))
    def get(P,q): 
        L=[p for p in P if p.get('sig')==q]; return max(L,key=lambda p:p['area']) if L else None
    P=[];name=[]
    for q in Ls+Hs:
        for s,PP in ((1,P1),(2,P2)):
            p=get(PP,q); 
            if p is None: print('no cut-out for',q,'side',s); continue
            P.append(p); name.append((q,s))
    I,J,tag=[],[],[]
    for i,(qa,sa) in enumerate(name):
        for j,(qb,sb) in enumerate(name):
            if qa in Ls and qb in Hs: I.append(i); J.append(j); tag.append((qa,sa,qb,sb))
    I,J=np.array(I),np.array(J); print(len(I),'fits to run',flush=True)
    with mp.get_context('spawn').Pool(8) as pool: best,Tr=stage1(P,I,J,pool,False); res=close(P,I,J,best,Tr,pool)
    m,mu,sd=pickle.load(open('../data/real_model.pkl','rb')); out=[]
    for n,dd,x,y,f in res:
        s=float(m.decision_function(((np.array([feat(dict(f=f,hand=None))+[.9]])-mu)/sd))[0]) if f is not None else float('nan'); out.append((tag[n],s,f,dd,x,y))
    import os; os.makedirs('../out/',exist_ok=True); pickle.dump(dict(P=P,name=name,out=out,I=I,J=J),open('../out/stack4_%s.pkl'%Ls[0],'wb'))
    for (qa,sa,qb,sb),s,f,dd,x,y in sorted(out,key=lambda t:(t[0][0],t[0][2],t[0][1],t[0][3])):
        print(f"{qa} side {sa} + {qb} side {sb}: "+(f"score {s:+6.1f}  contact {f['L']:5.1f} mm  strokes {f['strokes']}  overlap {f['ov']:.0f} mm2" if f is not None else 'no contact'))
