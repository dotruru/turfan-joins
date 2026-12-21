"""pictures of cross-side pairs: front and back join next to each other. crossview.py OUT.jpg n0 n1 [CUT] [file] -> strict pairs n0..n1-1 in the order of crossrep.py"""
import pickle,sys,cv2,numpy as np,view
def strict(F,CUT=15.):
    best={}
    for o in F['strong']:
        k=tuple(sorted((o['a'],o['b'])))
        if k not in best or o['tot']>best[k]['tot']: best[k]=o
    return [o for o in sorted(best.values(),key=lambda o:-o['tot']) if o['tot']>CUT]
def tile(F,o,S=560):
    out=[]
    for oo,lab in ((o,f"{o['a']} s{o['sa']} + {o['b']} s{o['sb']}  total {o['tot']:.1f}"),(dict(o['back'],a=o['a'],b=o['b']),f"other face  contact {o['f']['L']:.0f}/{o['back']['f']['L']:.0f} mm")):
        c,_=view.join(F['pieces'],oo); s=min((S-8)/max(c.shape[:2]),1.); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); Z=np.full((S+30,S,3),255,np.uint8); Z[:c.shape[0],:c.shape[1]]=c; cv2.putText(Z,lab,(4,S+20),cv2.FONT_HERSHEY_SIMPLEX,.55,(150,0,0),1,cv2.LINE_AA); out.append(Z)
    return np.hstack(out)
if __name__=='__main__':
    out,n0,n1=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); CUT=float(sys.argv[4]) if len(sys.argv)>4 else 15.; F=pickle.load(open(sys.argv[5] if len(sys.argv)>5 else '../data/cross.pkl','rb')); L=strict(F,CUT)[n0:n1]
    rows=[tile(F,o) for o in L]; pairs=[np.hstack(rows[i:i+2]) if i+1<len(rows) else np.hstack([rows[i],np.full_like(rows[i],255)]) for i in range(0,len(rows),2)]; cv2.imwrite(out,np.vstack(pairs),[cv2.IMWRITE_JPEG_QUALITY,85]); print(len(L),'pairs ->',out,np.vstack(pairs).shape)
