"""side-2 variant of strong.py: joins found from the BACK search that also hold on the front. same cut as strong.py (off<6 mm, turn<=5, L>=28 each side; strict = total>15). reads data/checked2.pkl, writes data/strong2.pkl. strong2.py [IN OUT]"""
import pickle,numpy as np,sys,os
from truth import cat,sigs
if __name__=='__main__':
    src,dst=sys.argv[1:3] if len(sys.argv)>2 else ('checked2','strong2'); assert not os.path.exists(f'../data/{dst}.pkl'),dst+' exists, not overwriting'
    F=pickle.load(open(f'../data/{src}.pkl','rb')); O=[]
    for o in F['out']:
        c=o['front']
        if c and c['off']<6 and c['tw']<=5 and min(o['f']['L'],c['f']['L'])>=28: o['tot']=o['s']+c['s']; O.append(o)
    O=sorted(O,key=lambda o:-o['tot']); pickle.dump(dict(P2=F['P2'],P1=F['P1'],out=O),open(f'../data/{dst}.pkl','wb'),4); print(len(O),'hold on both sides;',sum(o['tot']>15 for o in O),'with total over 15')
    for n,o in enumerate(O[:80]): print(n,o['a'],o['b'],round(o['tot'],1),'| back(search) s',round(o['s'],1),'L',round(o['f']['L']),'ink',round(o['f']['inkr'],2),'| front(check) s',round(o['front']['s'],1),'L',round(o['front']['f']['L']),'ink',round(o['front']['f']['inkr'],2),'off',round(o['front']['off'],1),'| hand place',(o['hand'] or (0,0))[1]+1,'KNOWN' if o['known'] else '','| 2008:',[sorted(cat[s]) for s in (min(sigs(F['P2'][o['i']])),min(sigs(F['P2'][o['j']])))])
