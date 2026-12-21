"""one sheet has one true placement. the search fits each face on its own; here: carry the placement found on one face over to the other face (mirror image)
and measure there how well the text lines of the two pieces run on into each other, and how much the pieces overlap.
faces.py N   (N = rank among the strict cross-side pairs)"""
import pickle,sys,numpy as np,cv2,crossview,joinlayers,spine,cross
from geom import inkof
from scipy import ndimage as nd
def carried(P,o_from,o_to,over):
    """placement for the pieces of o_to (i,j) that is the mirror image of the placement o_from"""
    v=cross.rel(P[o_from['i']],P[o_from['j']],(o_from['turn'],o_from['x'],o_from['y'])); u=np.array([-v[0],v[1]] if over=='side' else [v[0],-v[1]]); t=-o_from['turn']
    r0=cross.rel(P[o_to['i']],P[o_to['j']],(t,0.,0.)); d=(u-r0)*4.; return dict(o_to,turn=t,x=float(d[0]),y=float(d[1]))
def steps(IA,MA,IB,MB,minlen=60):
    """for every text line of A that reaches the tear: sideways distance (mm) to the nearest line of B there"""
    R=[]
    for I,M in ((IA,MA),(IB,MB)):
        ink,_=inkof(I,M); g=spine.lines_of(ink); R.append([l for l in (g[1] if g else []) if l['len']>minlen])
    near=MA&nd.binary_dilation(MB,iterations=16); ys,xs=np.nonzero(near); out=[]
    at=lambda l,y:l['co'][0]*(y-l['ym'])+l['co'][1]
    for la in R[0]:
        sel=np.abs(xs-np.array([at(la,y) for y in ys]))<70
        if sel.sum()<20 or not R[1]: continue
        yc=float(np.median(ys[sel])); d=min(((at(lb,yc)-at(la,yc))/8 for lb in R[1]),key=abs)
        if abs(d)<7: out.append(round(float(d),1))
    return out
if __name__=='__main__':
    F=pickle.load(open('../data/cross.pkl','rb')); P=F['pieces']; L=crossview.strict(F,15.)
    for n in [int(a) for a in sys.argv[1:]]:
        o=L[n]; b=dict(o['back'],a=o['a'],b=o['b']); print(o['a'],'+',o['b'],'| the two faces were fitted',round(b['off'],1),'mm apart; flip over',b['over'])
        for name,oo in (('face 1, its own fit',o),('face 1, fit carried over from face 2',carried(P,b,o,b['over'])),('face 2, its own fit',b),('face 2, fit carried over from face 1',carried(P,o,b,b['over']))):
            IA,MA,IB,MB=joinlayers.layers(P,oo); ov=(MA&MB).sum()/64.; gap=(nd.binary_dilation(MA,iterations=8)&nd.binary_dilation(MB,iterations=8)).sum()/64.
            print('   %-38s turn %+.1f | pieces overlap %5.1f mm2 | paper within 1 mm of each other %5.0f mm2 | line steps at the tear (mm): %s'%(name,oo['turn'],ov,gap,steps(IA,MA,IB,MB)))
