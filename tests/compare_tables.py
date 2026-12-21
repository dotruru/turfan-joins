"""T3, second half: compare the tables written by the copied paper scripts with the author's own.
json: same keys, same structure, numbers equal to 1e-6. csv: byte for byte.
compare_tables.py NEW_DIR ORIGINAL_DIR     e.g. compare_tables.py ../paper/tables ../../../paper/tables"""
import json,os,sys
new,old=sys.argv[1],sys.argv[2]; TOL=1e-6
def diff(a,b,path,out):
    if isinstance(a,bool) or isinstance(b,bool) or a is None or b is None or isinstance(a,str) or isinstance(b,str):
        if a!=b or type(a)!=type(b): out.append(f'{path}: {a!r} != {b!r}')
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        if abs(a-b)>TOL: out.append(f'{path}: {a!r} != {b!r} (difference {abs(a-b):.3g})')
    elif isinstance(a,dict) and isinstance(b,dict):
        for k in sorted(set(a)|set(b)):
            if k not in a: out.append(f'{path}/{k}: missing in new')
            elif k not in b: out.append(f'{path}/{k}: missing in original')
            else: diff(a[k],b[k],f'{path}/{k}',out)
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b): out.append(f'{path}: length {len(a)} != {len(b)}')
        for i,(x,y) in enumerate(zip(a,b)): diff(x,y,f'{path}[{i}]',out)
    else: out.append(f'{path}: type {type(a).__name__} != {type(b).__name__}')
def count(a): return sum(count(x) for x in (a.values() if isinstance(a,dict) else a)) if isinstance(a,(dict,list)) else 1
bad=0
for f in sorted(set(os.listdir(new))|set(os.listdir(old))):
    A,B=os.path.join(new,f),os.path.join(old,f)
    if not os.path.exists(A): print(f'{f}: ONLY IN ORIGINAL (no copied script writes it)'); continue
    if not os.path.exists(B): print(f'{f}: ONLY IN NEW'); bad+=1; continue
    if f.endswith('.json'):
        a,b=json.load(open(A)),json.load(open(B)); out=[]; diff(a,b,'',out); print(f'{f}: {count(a)} values compared, {len(out)} differ beyond {TOL}'); bad+=bool(out)
        for l in out[:40]: print('   ',l)
    else:
        same=open(A,'rb').read()==open(B,'rb').read(); print(f'{f}: {"identical" if same else "DIFFERENT"} ({os.path.getsize(A)} / {os.path.getsize(B)} bytes)'); bad+=not same
        if not same:
            la,lb=open(A).read().splitlines(),open(B).read().splitlines()
            for i in range(max(len(la),len(lb))):
                x=la[i] if i<len(la) else '<no line>'; y=lb[i] if i<len(lb) else '<no line>'
                if x!=y: print(f'    line {i+1}: new {x!r} | original {y!r}')
print('files that differ:',bad)
