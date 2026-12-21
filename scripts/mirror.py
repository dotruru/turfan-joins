"""stack-break test. if two leaves of one folded book broke along one line, the upper half of one leaf fits the lower half of the OTHER leaf once mirrored. fit lower piece a against (1) its own upper piece, (2) the other leaf's upper piece mirrored left-right, (3) the other leaf's upper piece as it is. CPU only.
mirror.py a b c d   (pairs a+b and c+d as in strong.pkl)"""
import sys,pickle,numpy as np
import match as M
M.dev='cpu'
import join2 as J2, fine as F
J2.dev='cpu'
import big
class Pool:
    def map(self,f,it,chunk=None): return [f(x) for x in it]
    def imap_unordered(self,f,it,chunk=None): return (f(x) for x in it)
def piece(p,flip=False,rot=0):
    m=p['mask'].copy(); k=p['ink'].copy()
    if flip: m=m[:,::-1].copy(); k=k[:,::-1].copy()
    return dict(mask=m,ink=k)
def fit(pa,pb,label):
    P=[pa,pb]; I=np.array([0]); J=np.array([1]); pool=Pool(); best,Tr=J2.stage1(P,I,J,pool,False); res=J2.close(P,I,J,best,Tr,pool)
    if not res: print(f'{label:34s} no contact found'); return None
    n,dd,x,y,f=res[0]; print(f"{label:34s} contact {f['L']:5.1f} mm   gap mean {f['gap']:+.2f} sd {f['gsd']:.2f} mm   merit {f['merit']:6.1f}   overlap {f['ov']:.0f} mm2   turn {dd:+.0f}"); return f
if __name__=='__main__':
    a,b,c,d=sys.argv[1:5]; T={(t['a'],t['b']):t for t in big.top()}; t1,t2=T[a,b],T[c,d]
    for side,k1,k2 in ((1,'A1','B1'),(2,'A2','B2')):
        A,B,C,D=t1[k1],t1[k2],t2[k1],t2[k2]; print('\nSIDE',side)
        fit(piece(A),piece(B),f'{a} + {b} (own)')
        fit(piece(C),piece(D),f'{c} + {d} (own)')
        fit(piece(A),piece(D,True),f'{a} + {d} MIRRORED')
        fit(piece(C),piece(B,True),f'{c} + {b} MIRRORED')
        fit(piece(A),piece(D),f'{a} + {d} as it is')
        fit(piece(C),piece(B),f'{c} + {b} as it is')
        fit(piece(A,True),piece(B),f'{a} MIRRORED + {b} (control)')
        fit(piece(C,True),piece(D),f'{c} MIRRORED + {d} (control)')
