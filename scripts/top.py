import pickle,sys
from show import cut
from view import sheet
F=pickle.load(open(f'../data/ranked{sys.argv[1]}.pkl','rb')); a,b=int(sys.argv[2]),int(sys.argv[3]); L=F['out'][a:b]
for n,o in enumerate(L): o['n']=a+n; o['p']=o['s']
sheet(F['P'],L,sys.argv[4],cols=4)
