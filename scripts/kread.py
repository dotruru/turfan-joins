"""what the archived catalogue records say: classmark, partners, remarks on joining. then checks our strong pairs"""
import glob,re,html,pickle,collections
from truth import sigs
C={}
for f in sorted(glob.glob('../data/lit/kohd/*.htm')+glob.glob('../data/lit/kohd_retry/*.htm')):   # kohd_retry: 146 records fetched later; left out until 13 Dec night
    t=open(f,encoding='utf-8',errors='ignore').read(); t=re.sub(r'(?s)<script.*?</script>','',t); t=html.unescape(re.sub(r'<[^>]+>',' ',t)); t=re.sub(r'\s+',' ',t); m=re.search(r'(?:current|aktuell\w*)\s+((?:U|Mainz|Ch|MIK)[^↳]{1,60}?)\s+(?:↳|Record|Daten)',t); i=t.find('Classmark'); i=i if i>0 else t.find('Signatur'); body=t[i:t.find('Technical data')] if i>0 else t; C[f]=(m[1] if m else None,body)
if __name__=='__main__':
    F=pickle.load(open('../data/strong.pkl','rb')); W=collections.defaultdict(list)
    for k,(c,b) in C.items():
        for n in set(map(int,re.findall(r'\bU\s?0*(\d{1,4})\b',b))): W[n].append((k,c,b))
    cl=[int(x) for c,_ in C.values() if c for x in re.findall(r'U\s?0*(\d+)',c)]; print(len(C),'records; classmarks',len(cl),'from U',min(cl),'to U',max(cl))
    for n,o in enumerate(F['out'][:60]):
        a,b=sigs(F['P1'][o['i']]),sigs(F['P1'][o['j']])
        for x in a|b:
            for k,c,t in W.get(x,[]):
                both=any(re.search(rf'\bU\s?0*{y}\b',t) for y in ((b if x in a else a)))
                own=c and re.search(rf'\b0*{x}\b',c)
                if own or both: print(n,o['a'],o['b'],round(o['tot'],1),'| U',x,'in record of',c,'| NAMES BOTH' if both else '| partner not named',k[-12:-4])
