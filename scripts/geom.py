"""layout checks on a proposed join that the matcher never used: are the text lines of the two pieces parallel and on one ruling grid, and (for a pothi leaf) does the string-hole circle stay free of writing on the OTHER piece. geom.py a b [radius_mm]"""
import cv2,numpy as np,pickle,sys
from scipy import ndimage as nd
import view
from view import cut,rot,PXMM
def layers(P,o):
    a,b=P[o['i']],P[o['j']]; qa,ma=cut(a); qb,mb=cut(b); k=PXMM/4.; pad=round(6*k)
    qa=cv2.copyMakeBorder(qa,pad,pad,pad,pad,cv2.BORDER_CONSTANT); ma=np.pad(ma,pad); qb=cv2.copyMakeBorder(qb,pad,pad,pad,pad,cv2.BORDER_CONSTANT); mb=np.pad(mb,pad)
    if abs(o['turn'])>.1: qb,mb=rot(qb,mb,o['turn'])
    X,Y=round(o['x']*k),round(o['y']*k); ox,oy=max(0,-X),max(0,-Y); W=max(ox+qa.shape[1],ox+X+qb.shape[1]); H=max(oy+qa.shape[0],oy+Y+qb.shape[0]); out=[]
    for q,m,x,y in ((qa,ma,ox,oy),(qb,mb,ox+X,oy+Y)):
        I=np.full((H,W,3),255,np.uint8); M=np.zeros((H,W),bool); I[y:y+q.shape[0],x:x+q.shape[1]][m]=q[m].astype(np.uint8); M[y:y+q.shape[0],x:x+q.shape[1]]=m; out+=[I,M]
    return out
def inkof(I,M):
    g=cv2.cvtColor(I,cv2.COLOR_BGR2GRAY).astype(float); b,gg,r=[I[...,c].astype(float) for c in range(3)]; paper=np.median(g[M]); dark=(g<.55*paper)&M; red=(r-gg>55)&(r-b>55)&M
    return nd.binary_opening(dark,iterations=1),red
def angle(ink):
    best=(0,0)
    for t in np.arange(-8,8.01,.25):
        h,w=ink.shape; A=cv2.getRotationMatrix2D((w/2,h/2),t,1); r=cv2.warpAffine(ink.astype(np.float32),A,(w,h)); p=nd.gaussian_filter1d(r.sum(0),PXMM*.8); v=p.var()
        if v>best[0]: best=(v,t)
    return best[1]
def cols(ink,t):
    h,w=ink.shape; A=cv2.getRotationMatrix2D((w/2,h/2),t,1); r=cv2.warpAffine(ink.astype(np.float32),A,(w,h)); p=nd.gaussian_filter1d(r.sum(0),PXMM*1.6); pk=[x for x in range(2,w-2) if p[x]==p[max(0,x-int(PXMM*7)):x+int(PXMM*7)].max() and p[x]>.12*p.max()]
    return np.array(pk)/PXMM,p
if __name__=='__main__':
    F=pickle.load(open('../data/strong.pkl','rb')); o=next(o for o in F['out'] if (o['a'],o['b'])==tuple(sys.argv[1:3])); R=float(sys.argv[3]) if len(sys.argv)>3 else 30.
    for name,P,x in(('FRONT',F['P1'],o),('BACK',F['P2'],o['back'])):
        IA,MA,IB,MB=layers(P,x); ka,ra=inkof(IA,MA); kb,rb=inkof(IB,MB); print('\n'+name,'turn of b',float(x['turn']))
        ta,tb=angle(ka|ra),angle(kb|rb); print(' line direction, a: %.2f deg, b: %.2f deg, difference %.2f'%(ta,tb,ta-tb))
        t=(ta+tb)/2; ca,_=cols(ka|ra,t); cb,_=cols(kb|rb,t); print(' line positions mm, a:',np.round(ca,1),'spacing',np.round(np.diff(ca),1)); print(' line positions mm, b:',np.round(cb,1),'spacing',np.round(np.diff(cb),1))
        allc=np.sort(np.concatenate([ca,cb])); d=np.median(np.concatenate([np.diff(ca),np.diff(cb)])); k=np.round((allc-allc[0])/d); A=np.vstack([k,np.ones_like(k)]).T; (dd,x0),res,*_=np.linalg.lstsq(A,allc,rcond=None); fit=A@[dd,x0]; print(' one grid for both: spacing %.2f mm, residuals mm'%dd,np.round(allc-fit,1),'index',k.astype(int))
        for nm,c in(('a',ca),('b',cb)):
            if len(c)>2: kk=np.round((c-c[0])/d); AA=np.vstack([kk,np.ones_like(kk)]).T; (d1,_),*_=np.linalg.lstsq(AA,c,rcond=None); print('   own spacing of',nm,'%.2f mm'%d1)
        for nm,M,Mo,ko,ro in(('b',MB,MA,ka,ra),('a',MA,MB,kb,rb)):
            holes=nd.binary_fill_holes(M)&~M; l,n=nd.label(holes)
            if not n: continue
            sz=nd.sum(holes,l,range(1,n+1)); j=int(np.argmax(sz)); cy,cx=nd.center_of_mass(l==j+1); dia=2*np.sqrt(sz[j]/np.pi)/PXMM
            if dia<5: continue
            yy,xx=np.mgrid[:M.shape[0],:M.shape[1]]; inside=(xx-cx)**2+(yy-cy)**2<(R*PXMM)**2; own=(kb if nm=='b' else ka); 
            print(' largest hole in %s: diameter %.1f mm at (%.1f,%.1f) mm. circle radius %.0f mm:'%(nm,dia,cx/PXMM,cy/PXMM,R))
            print('   paper of the OTHER piece inside circle: %.0f mm2; its ink inside: %.1f mm2 of %.1f mm2 (%.1f%%), red inside %.1f mm2'%((Mo&inside).sum()/PXMM**2,(ko&inside).sum()/PXMM**2,ko.sum()/PXMM**2,100*(ko&inside).sum()/max(1,ko.sum()),(ro&inside).sum()/PXMM**2))
            print('   own ink inside circle: %.1f%% of its ink; ink density inside %.3f vs outside %.3f'%(100*(own&inside).sum()/max(1,own.sum()),(own&inside).sum()/max(1,(M&inside).sum()),(own&~inside).sum()/max(1,(M&~inside).sum())))
            print('   OTHER piece: ink density inside %.3f vs outside %.3f'%((ko&inside).sum()/max(1,(Mo&inside).sum()),(ko&~inside).sum()/max(1,(Mo&~inside).sum())))
