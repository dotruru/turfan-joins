"""look for the paper's laid lines (regular ribbing) in a photo: project the high-passed paper along slightly tilted directions, take the spectrum of the profile.
reports peaks in lines per cm; frequencies at multiples of 1/8 per pixel are JPEG block artefacts and are marked"""
import numpy as np,sys
from scipy import ndimage as nd
import os; S='../out/'; os.makedirs(S,exist_ok=True)
def peaks(hp,ok,sc,axis='y',lo=3.,hi=12.,tilts=np.arange(-8,8.01,.25)):
    """axis 'y': lines run along x (horizontal ribbing), profile along y. returns list of (ratio, lines/cm, tilt, jpeg?)"""
    if axis=='x': hp,ok=hp.T,ok.T
    h,w=hp.shape; ys,xs=np.nonzero(ok); v=hp[ys,xs]; out=[]; N=4096
    for a in tilts:
        u=ys-np.tan(np.deg2rad(a))*(xs-w/2); k=np.round(u-u.min()).astype(int); n=k.max()+1; s=np.bincount(k,weights=v,minlength=n); c=np.bincount(k,minlength=n).astype(float)
        good=c>.15*np.median(c[c>0]); pr=np.where(good,s/np.maximum(c,1)*np.sqrt(np.maximum(c,1)),0.)   # weight by sqrt(count): noise-equalised
        pr=pr-pr[good].mean()*good; win=np.hanning(n); P=np.abs(np.fft.rfft(pr*win,N))**2; f=np.fft.rfftfreq(N)*sc*10   # lines per cm
        sel=(f>=lo)&(f<=hi); bg=nd.median_filter(P,size=201)+1e-9; r=P/bg; i=np.flatnonzero(sel)[np.argmax(r[sel])]
        out.append((float(r[i]),float(f[i]),float(a),P,f,bg))
    return out
def report(nm,sc,axis):
    hp=np.load(S+f'laid_{nm}.npy'); ok=np.load(S+f'laid_{nm}_ok.npy'); R=peaks(hp,ok,sc,axis); R2=sorted(R,key=lambda r:-r[0]); jp=[k*sc*10/8 for k in (1,2)]
    best=R2[0]; P,f,bg=best[3:]; r=P/bg; sel=(f>=3)&(f<=12); idx=np.flatnonzero(sel); top=idx[np.argsort(-r[idx])][:60]; pk=[]
    for i in top:
        if all(abs(f[i]-q)>.25 for q,_ in pk): pk.append((float(f[i]),float(r[i])))
        if len(pk)>=5: break
    print(f"{nm} {'horizontal' if axis=='y' else 'vertical'} ribbing: strongest {best[1]:.2f} lines/cm at tilt {best[2]:+.2f} deg, {best[0]:.1f}x background | JPEG blocks would give {jp[0]:.2f} | other peaks at that tilt: "+', '.join(f'{a:.2f} ({b:.1f}x)' for a,b in pk[1:])+" | by tilt: "+' '.join(f'{a:+.0f}:{max(x[0] for x in R if abs(x[2]-a)<.6):.0f}' for a in (-6,-4,-2,0,2,4,6)))
    return best
if __name__=='__main__':
    for nm,sc in (('u2116_1',5.744),('u2116_2',5.739),('u1547_1',4.538),('u1547_2',4.542)):
        for ax in ('y','x'): report(nm,sc,ax)
