"""ruling-grid test on every strong pair: do the text lines of the two pieces share one tilt and one grid? (not used by the matcher, except that ink continuing across the tear pulls shared lines together)"""
import pickle,numpy as np,sys,warnings
warnings.filterwarnings('ignore')
from geom import layers,inkof
from spine import tilt,spines
from view import PXMM
def test(P,x):
    IA,MA,IB,MB=layers(P,x); ka,ra=inkof(IA,MA); kb,rb=inkof(IB,MB)
    if ka.sum()<200 or kb.sum()<200: return None
    ta,tb=tilt(ka),tilt(kb); sa,_=spines(ka,ta); sb,_=spines(kb,tb)
    t=(ta+tb)/2; ja,_=spines(ka,t); jb,_=spines(kb,t)
    if len(ja)<1 or len(jb)<1 or len(ja)+len(jb)<3: return None
    ds=np.concatenate([np.diff(ja),np.diff(jb)]); 
    if len(ds)==0: return None
    d=np.median(ds); allx=np.concatenate([ja,jb]); k=np.round((allx-allx.min())/d); A=np.vstack([k,np.ones_like(k)]).T; (dd,x0),*_=np.linalg.lstsq(A,allx,rcond=None); r=allx-A@[dd,x0]
    ka_=set(k[:len(ja)].astype(int)); kb_=set(k[len(ja):].astype(int))
    return dict(dt=ta-tb,da=np.diff(sa).mean() if len(sa)>1 else np.nan,db=np.diff(sb).mean() if len(sb)>1 else np.nan,d=dd,rms=float(np.sqrt((r**2).mean())),mx=float(np.abs(r).max()),na=len(ja),nb=len(jb),shared=len(ka_&kb_))
if __name__=='__main__':
    F=pickle.load(open('../data/strong.pkl','rb')); N=int(sys.argv[1]) if len(sys.argv)>1 else 26; out=[]
    for n,o in enumerate(F['out'][:N]):
        f=test(F['P1'],o); b=test(F['P2'],o['back']); out.append((o['a'],o['b'],o['tot'],f,b))
        s=lambda z:'  --no lines--                                            ' if z is None else f"tilt diff {z['dt']:+.1f}  spacing a {z['da']:.1f} b {z['db']:.1f}  grid rms {z['rms']:.2f} max {z['mx']:.1f} mm  lines {z['na']}+{z['nb']} shared {z['shared']}"
        print(f"{n:2d} {o['a']}+{o['b']} tot {o['tot']:.1f} | FRONT {s(f)} | BACK {s(b)}",flush=True)
    pickle.dump(out,open('../data/grid.pkl','wb'))
