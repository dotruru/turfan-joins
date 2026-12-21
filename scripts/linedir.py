"""an independent check the search never used: are the text lines of the two pieces parallel at the fitted pose?
linedir(piece) = turn (deg) that makes the piece's lines upright (sharpest column profile of its ink).
miss = fitted turn of b - (dir b - dir a): 0 for a true join of undistorted pieces. calibrated on published joins."""
import numpy as np,cv2,pickle,re,sys
from scipy import ndimage as nd
def linedir(p,lo=-12,hi=12,rows=None):
    ink=p['ink'].astype(np.float32)/255*(p['mask']>0)
    if rows is not None: ink=ink.copy(); ink[:rows[0]]=0; ink[rows[1]:]=0
    h,w=ink.shape; res=[]
    for a in np.arange(lo,hi+.01,.25):
        r=cv2.warpAffine(ink,cv2.getRotationMatrix2D((w/2,h/2),a,1),(w,h)); pr=nd.gaussian_filter1d(r.sum(0),1.); res.append((float(((pr-pr.mean())**2).sum()),a))
    v=np.array([x[0] for x in res]); i=int(v.argmax()); a=res[i][1]
    # sharpness of the peak: how much better than 2 deg away; number of lines at the best angle
    off=[x[0] for x in res if abs(x[1]-a)>=2]; sharp=float(v[i]/(np.median(off)+1e-9)) if off else 0
    r=cv2.warpAffine(ink,cv2.getRotationMatrix2D((w/2,h/2),a,1),(w,h)); pr=nd.gaussian_filter1d(r.sum(0),2.); pk=[k for k in range(2,w-2) if pr[k]>pr[k-1] and pr[k]>=pr[k+1] and pr[k]>.35*pr.max()]
    return a,sharp,len(pk)
def miss(A,B,turn):
    da,sa,na=linedir(A); db,sb,nb=linedir(B); return float(turn)-(db-da)*0+0,da,db,sa,sb,na,nb
if __name__=='__main__':
    T=pickle.load(open('../data/top.pkl','rb')); num=lambda s:int(re.findall(r'\d+',s)[0])
    WRONG={(6344,2557),(992,1204)}; NO={(4877,4849),(3064,4850)}
    OPEN={(2116,1547),(1349,1313),(3810,3780),(5748,5741),(2671,3033),(2829,2891),(4412,4359),(4366,4226),(4058,4012),(4228,4056),(5119,5127)}
    rows=[]
    for t in T:
        o=t['o']
        if o['tot']<=15: continue
        k=(num(t['a']),num(t['b'])); kind='WRONG' if k in WRONG or k[::-1] in WRONG else 'no claim' if k in NO or k[::-1] in NO else 'open' if k in OPEN or k[::-1] in OPEN else 'PUBLISHED'
        r=[]
        for A,B,oo in ((t['A1'],t['B1'],o),(t['A2'],t['B2'],o['back'])):
            da,sa,na=linedir(A); db,sb,nb=linedir(B); r.append((float(oo['turn']),da,db,sa,sb,na,nb))
        rows.append((kind,t['a'],t['b'],o['tot'],r))
    # sign convention: try both, the right one puts published joins near zero
    for sg in (1,-1):
        d=[abs(x[0]-sg*(x[2]-x[1])) for k,a,b,tot,r in rows if k=='PUBLISHED' for x in r]; print('convention',sg,'published joins: median |miss| %.2f'%np.median(d),'mean %.2f'%np.mean(d))
    sg=1 if np.median([abs(x[0]-(x[2]-x[1])) for k,a,b,tot,r in rows if k=='PUBLISHED' for x in r])<np.median([abs(x[0]+(x[2]-x[1])) for k,a,b,tot,r in rows if k=='PUBLISHED' for x in r]) else -1
    for kind in ('PUBLISHED','open','WRONG','no claim'):
        print('\n'+kind)
        for k,a,b,tot,r in sorted(rows,key=lambda x:-x[3]):
            if k!=kind: continue
            print(f'  {a}+{b} total {tot:5.1f} |'+' |'.join(f' fit turn {x[0]:+5.1f} parallel at {sg*(x[2]-x[1]):+6.2f} miss {x[0]-sg*(x[2]-x[1]):+6.2f} (lines {x[5]},{x[6]}; sharp {x[3]:.1f},{x[4]:.1f})' for x in r))
    pickle.dump((sg,rows),open('../data/linedir.pkl','wb'))
