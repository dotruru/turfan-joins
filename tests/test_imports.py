"""T2: import every module of ../scripts in its own process (120 s limit each, cwd = scripts) and say which ones do work at import.
Run from release/code/tests:  ../../../.venv/bin/python test_imports.py
Modules in SKIP are not imported: reading them showed that an import would download, write into data/, or load several GB. Nothing is fixed here; this only lists."""
import ast,glob,os,subprocess,sys,time,json
HERE=os.path.dirname(os.path.abspath(__file__)); S=os.path.join(HERE,'..','scripts'); PY=sys.executable
SKIP={
 'crawl':'downloads the archive at import (no __main__ guard)',
 'kohd':'downloads catalogue records from web.archive.org at import (no guard)',
 'control':'no guard: loads join_decoy1.pkl and ranked1.pkl (2.5 GB each) and writes data/ranked_decoy.pkl',
 'key':'no guard: reads data/bemerkungen.htm and writes data/key_remarks.json',
 'linecal':'no guard: loads ranked1.pkl and ranked_decoy.pkl (2.5 GB each) and writes data/linecal.pkl',
 'partners':'no guard: loads strong.pkl (4 GB) and ranked1.pkl (2.5 GB) and writes data/partners.pkl',
 'small':'no guard: loads strong.pkl (4 GB) and writes data/top.pkl',
 'strong':'no guard: loads checked.pkl (4 GB), writes data/strong.pkl and contact sheets',
 'slim':'no guard: loads pages.pkl (5.5 GB) and writes data/side1.pkl, data/side2.pkl',
 'leak':'no guard: loads pages.pkl (5.5 GB) at import (reads only, prints)',
 'two':'no guard: loads strong.pkl (4 GB) at import, then needs command-line arguments',
 'two2':'no guard: loads strong2.pkl (3.9 GB) at import, then needs command-line arguments',
}
def toplevel(path):
    """what the file does at import besides imports, defs and plain assignments (static look)"""
    src=open(path).read(); t=ast.parse(src); kinds=[]
    for n in t.body:
        if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef)): continue
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant): continue          # docstring
        if isinstance(n,ast.If) and '__main__' in ast.unparse(n.test): continue
        if isinstance(n,ast.Assign) and not any(isinstance(x,ast.Call) for x in ast.walk(n.value)): continue
        kinds.append((n.lineno,type(n).__name__))
    return '__main__' in src,kinds
rows=[]
for f in sorted(glob.glob(os.path.join(S,'*.py'))):
    m=os.path.basename(f)[:-3]; guard,kinds=toplevel(f); r=dict(module=m,guard=guard,toplevel=[f'{a}:{b}' for a,b in kinds])
    if m in SKIP: r.update(status='SKIPPED',why=SKIP[m])
    else:
        t=time.time()
        try:
            p=subprocess.run([PY,'-c',f'import {m}'],cwd=S,capture_output=True,text=True,timeout=120)
            r.update(status='ok' if p.returncode==0 else 'ERROR',seconds=round(time.time()-t,1),out=p.stdout.strip()[:300],err=(p.stderr.strip().splitlines() or [''])[-1][:300] if p.returncode else '')
        except subprocess.TimeoutExpired: r.update(status='TIMEOUT',seconds=120)
    rows.append(r); print(f"{m:11s} {r['status']:8s} {str(r.get('seconds','')):>6s} s | guard {'yes' if guard else 'NO '} | top-level statements {r['toplevel'] or '-'} | {r.get('why') or r.get('err') or r.get('out','')[:140]}",flush=True)
json.dump(rows,open(os.path.join(HERE,'imports_result.json'),'w'),indent=1)
print('\nimported ok:',sum(r['status']=='ok' for r in rows),'| error:',sum(r['status']=='ERROR' for r in rows),'| timeout:',sum(r['status']=='TIMEOUT' for r in rows),'| skipped:',sum(r['status']=='SKIPPED' for r in rows),'| of',len(rows))
print('no __main__ guard:',' '.join(r['module'] for r in rows if not r['guard']))
