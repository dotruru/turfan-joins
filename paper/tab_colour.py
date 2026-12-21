"""Table: paper colour of U 2478, U 2670 and U 3579 on the photos, against the wooden ruler and the backdrop in the same photo.
The three pieces were photographed separately. If the ruler and backdrop differ between photos as much as the papers do, the photos cannot say that the papers differ.
Run from paper/: ../.venv/bin/python tab_colour.py -> prints, writes tables/colour.json. Ruler and backdrop boxes were set by eye on each photo (fractions of width/height)."""
import sys,os,json; sys.path.insert(0,'../scripts'); os.chdir('../scripts')
import numpy as np,cv2,pieces
P=pieces.load({'u2670','u2478','u3579'}); out={}
# (x0,x1,y0,y1) as fractions: a clean stretch of ruler wood, and a clean stretch of backdrop inside the glass
BOX={'u2478seite1.jpg':dict(ruler=(.94,.99,.15,.85),back=(.30,.60,.03,.07)),'u2478seite2.jpg':dict(ruler=(.94,.99,.15,.85),back=(.45,.80,.03,.07)),
     'u2670seite1.jpg':dict(ruler=(.15,.95,.94,.99),back=(.75,.92,.20,.40)),'u2670seite2.jpg':dict(ruler=(.15,.95,.94,.99),back=(.06,.20,.10,.30)),
     'u3579seite1.jpg':dict(ruler=(.10,.95,.955,.995),back=(.08,.40,.03,.08)),'u3579seite2.jpg':dict(ruler=(.10,.95,.955,.995),back=(.30,.90,.03,.08))}
lab=lambda bgr:cv2.cvtColor(np.uint8([[bgr]]),cv2.COLOR_BGR2LAB)[0,0].astype(float)*[100/255,1,1]-[0,128,128]
for n,p in sorted(P.items(),key=lambda kv:(kv[1]['sig'],kv[1]['side'])):
    f=p['file'].split('/')[-1]; im=cv2.imread('../data/img/'+f); H,W=im.shape[:2]; x,y,w,h=[int(v) for v in p['box']]; m=cv2.resize(p['mask'].astype(np.uint8),(w,h))>0; crop=im[y:y+h,x:x+w]; g=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); paper=m&(g>.8*np.median(g[m]))
    r={'paper':lab(np.median(crop[paper],0))}
    for k,(a,b,c,d) in BOX[f].items(): r[k]=lab(np.median(im[int(c*H):int(d*H),int(a*W):int(b*W)].reshape(-1,3),0))
    out[f]={k:[round(float(v),1) for v in vv] for k,vv in r.items()}
    print(f'{f:18s} paper L*a*b* {out[f]["paper"]} | ruler {out[f]["ruler"]} | backdrop {out[f]["back"]} | paper minus ruler {[round(a-b,1) for a,b in zip(out[f]["paper"],out[f]["ruler"])]}')
os.chdir('../paper'); json.dump(out,open('tables/colour.json','w'),indent=1)
