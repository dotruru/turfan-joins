"""Table: U 2116 + U 1547 at the pose the edge fit chose (turn 5 degrees) and at the turn where the text lines of the two pieces are parallel (about 3 degrees).
Scores the stored fits in ../data/u2116_par_pose.pkl with the stored formula (../data/real_model.pkl); handwriting similarity 0.9227 as in the search.
Run from paper/: ../.venv/bin/python tab_pose.py -> tables/pose.json"""
import sys,os,json,pickle; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np
from rescore import feat
m,mu,sd=pickle.load(open('../data/real_model.pkl','rb')); D=pickle.load(open('../data/u2116_par_pose.pkl','rb')); H=0.9226971864700317; out={}
for (side,turn),o in sorted(D.items()):
    s=float(m.decision_function(((np.array([feat(dict(f=o['f'],hand=None))+[H]])-mu)/sd))[0]); out[f'face{side}_turn{turn:+.1f}']=dict(score=s,contact_mm=o['f']['L'],gap_mm=o['f']['gap'],overlap=o['f']['ov']); print(side,turn,'score %.1f contact %.1f mm gap %.2f mm'%(s,o['f']['L'],o['f']['gap']))
os.chdir('../paper'); json.dump(out,open('tables/pose.json','w'),indent=1)
