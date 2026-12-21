"""is there a second way two pieces go together? search a window of placements (centre of b from centre of a, mm) on one face, settle, measure, score.
place.py a b    (uses ../data/top.pkl; CPU)"""
import sys,pickle,numpy as np,fine as F,big
from rescore import feat
MDL=pickle.load(open('../data/real_model.pkl','rb'))
g=lambda p:(p['mask'],p['ink'].astype(np.float32)/255)
def centre(m): return np.argwhere(m).mean(0)[::-1]
def best_in(PA,ca,b,win,turns=range(-4,5),step=2):
    """win=(dx0,dx1,dy0,dy1) mm: where b's centre may sit from a's centre"""
    out=None
    for d in turns:
        B=F.prep(*g(b),d); cb=centre(B['m']); xs=np.arange(win[0]*4,win[1]*4+1,step); ys=np.arange(win[2]*4,win[3]*4+1,step)
        for X in xs:
            for Y in ys:
                x,y=ca[0]+X-cb[0],ca[1]+Y-cb[1]; v=F.merit(PA,B,x,y)
                if out is None or v>out[0]: out=(v,d,x,y,B,cb)
    v,d,x,y,B,cb=out
    for _ in range(3):
        for X in (-1,0,1):
            for Y in (-1,0,1):
                u=F.merit(PA,B,x+X,y+Y)
                if u>v: v,x,y=u,x+X,y+Y
    f=F.measure(PA,B,x,y); rel=((cb+np.array([x,y]))-ca)/4.
    return dict(merit=v,turn=d,x=x,y=y,f=f,rel=rel)
def score(f,hand): 
    m,mu,sd=MDL; return float(m.decision_function(((np.array([feat(dict(f=f,hand=None))+[hand]])-mu)/sd))[0])
def show(tag,r,hand):
    f=r['f']
    if f is None: print(f"{tag:26s} merit {r['merit']:6.1f}  no contact run"); return None
    s=score(f,hand); print(f"{tag:26s} merit {r['merit']:6.1f} score {s:+6.1f}  contact {f['L']:5.1f} mm gap {f['gap']:+.2f}±{f['gsd']:.2f} overlap {f['ov']:4.0f} mm2 ink r {f['inkr']:+.2f} z {f['inkz']:+.1f} strokes {f['strokes']}  turn {r['turn']:+d}  b from a: ({r['rel'][0]:+.1f},{r['rel'][1]:+.1f}) mm"); return s
if __name__=='__main__':
    a,b=sys.argv[1:3]; t=next(t for t in big.top() if (t['a'],t['b'])==(a,b)); o=t['o']; hand=o['hand'][0] if o['hand'] else .9
    W=eval(sys.argv[3]) if len(sys.argv)>3 else None
    for side,ka,kb,oo in ((1,'A1','B1',o),(2,'A2','B2',o['back'])):
        A,Bp=t[ka],t[kb]; PA=F.prep(*g(A),0.); ca=centre(PA['m']); B=F.prep(*g(Bp),float(oo['turn'])); cb=centre(B['m']); relJ=((cb+np.array([float(oo['x']),float(oo['y'])]))-ca)/4.
        f=F.measure(PA,B,float(oo['x']),float(oo['y'])); print(f"\nSIDE {side}: the pipeline's placement: b from a ({relJ[0]:+.1f},{relJ[1]:+.1f}) mm, merit {F.merit(PA,B,float(oo['x']),float(oo['y'])):.1f}, contact {f['L']:.1f} mm, score {score(f,hand):+.1f}")
        if W:
            for tag,w in W[side].items(): r=best_in(PA,ca,Bp,w); show(tag,r,hand)
