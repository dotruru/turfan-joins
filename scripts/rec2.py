"""compact catalogue record for shelf numbers: python rec2.py 'U 1035' 'U 1032' ..."""
import re,sys
from kread import C
KEYS=['Title','Beginning','End of the text','Content','Further copies','State of preservation','Number of folios','Dimensions','Text area','Number of lines','Remarks','Literature','Publication']
def show(sn,n=700):
    hit=0
    for k,(c,b) in C.items():
        if not c or not b: continue
        if re.search(r'(?<![\d])'+re.escape(sn)+r'(?![\d])',c):
            hit+=1
            print('#### record',k,'|',c)
            for key in ['Beginning','Content','Further copies','↳ State of preservation','Number of folios','Dimensions','Text area','Number of lines']:
                i=b.find(key+' ')
                if i<0: continue
                j=min([x for x in [b.find(' '+k2+' ',i+len(key)+1) for k2 in ['End of the text','Subject matter','Further copies','Physical description','Number of folios','Dimensions','Text area','Boxing','Number of lines','Script','History','Provenance','Content ','Writing material']] if x>0]+[i+n])
                print('  %-22s %s'%(key.replace('↳ ','')[:22],b[i+len(key)+1:j][:n]))
    if not hit: print('#### NO RECORD for',sn)
if __name__=='__main__':
    for s in sys.argv[1:]: show(s); print()
