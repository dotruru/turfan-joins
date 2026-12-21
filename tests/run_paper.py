"""T3: run the twelve paper scripts in order from ../paper, one at a time, 20 minutes limit each; keep what they print in tests/paper_run.log.
Then run compare_tables.py. Run from release/code/tests:  ../../../.venv/bin/python run_paper.py"""
import os,subprocess,sys,time
HERE=os.path.dirname(os.path.abspath(__file__)); P=os.path.join(HERE,'..','paper'); log=open(os.path.join(HERE,'paper_run.log'),'w')
for s in ('slim.py','tab_strict.py','tab_known.py','tab_circle.py','tab_stroke.py','tab_colour.py','tab_pose.py','tab_hand.py','tab_loo.py','tab_control.py','tab_extra.py','figs.py'):
    t=time.time()
    try: p=subprocess.run([sys.executable,s],cwd=P,capture_output=True,text=True,timeout=1200); st=f'exit {p.returncode}'; out=p.stdout+('\n--- stderr ---\n'+p.stderr if p.stderr.strip() else '')
    except subprocess.TimeoutExpired as e: st='TIMEOUT after 1200 s'; out=(e.stdout or b'').decode() if isinstance(e.stdout,bytes) else (e.stdout or '')
    line=f'===== {s}: {st}, {time.time()-t:.0f} s'; print(line,flush=True); log.write(line+'\n'+out+'\n'); log.flush()
