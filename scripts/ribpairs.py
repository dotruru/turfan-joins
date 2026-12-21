"""paper ribbing of both pieces of each strict pair (first search), both faces. same density = same kind of paper; clearly different = different paper"""
import pickle,numpy as np,sys,ribs
from multiprocessing import Pool
def one(a):
    k,p=a
    try: r=ribs.of_piece(p,tilts=np.arange(-6,6.01,.5))
    except Exception as e: r=None
    return k,(None if r is None else (r['y']['f'],r['y']['tilt'],r['y']['ratio'],r['y']['jpeg'],r['paper_cm2']))
if __name__=='__main__':
    T=pickle.load(open('../data/top.pkl','rb')); jobs=[]
    for t in T:
        if t['o']['tot']<=15: continue
        for key in ('A1','B1','A2','B2'): jobs.append(((t['a'],t['b'],key),dict(file=t[key]['file'],box=t[key]['box'],mask=t[key]['mask'],scale=t[key]['scale'])))
    with Pool(6) as pool: res=dict(pool.map(one,jobs,chunksize=2))
    pickle.dump(res,open('../data/ribpairs.pkl','wb'))
    for t in sorted(T,key=lambda t:-t['o']['tot']):
        if t['o']['tot']<=15: continue
        row=[]
        for key in ('A1','A2','B1','B2'):
            r=res.get((t['a'],t['b'],key)); row.append('   none   ' if r is None else f"{r[0]:4.2f}/{r[2]:3.0f}{'*' if r[2]>=25 else ' '}{'J' if r[3] else ' '}")
        print(f"{t['a']}+{t['b']} total {t['o']['tot']:5.1f} | {t['a']}: {row[0]} {row[1]} | {t['b']}: {row[2]} {row[3]}")
