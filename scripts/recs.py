"""print whole records by id"""
import sys
from kread import C
for k,(c,b) in C.items():
    if k[-12:-4] in sys.argv[1:]: print('=====',k[-12:-4],c,'\n',b[:2600],'\n')
