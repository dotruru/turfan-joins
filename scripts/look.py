"""look.py FILE OUT minL n : longest, best-inked joins from a join file"""
import pickle,sys
from view import sheet
def s2(f): return f['L']*(1+max(0,f['inkr']))*max(0,f['opp'])*min(1,f['bend']/1.0)-1.0*f['ov']
if __name__=='__main__':
    F=pickle.load(open(f'../data/{sys.argv[1]}.pkl','rb')); O=sorted(F['out'],key=lambda o:-s2(o['f'])); O=[o for o in O if o['f']['L']>float(sys.argv[3])][:int(sys.argv[4])]
    for n,o in enumerate(O): o['n']=n; print(n,o['a'],o['b'],round(o['p'],2),{k:round(v,2) for k,v in o['f'].items() if k in('L','gap','gsd','ov','inkr','inkz','bend','strokes','per')})
    sheet(F['P'],O,sys.argv[2],cols=4)
