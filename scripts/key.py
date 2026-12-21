import re,html,json,pathlib
D=pathlib.Path(__file__).resolve().parent.parent/'data'; t=html.unescape(re.sub('<[^>]*>',' ',(D/'bemerkungen.htm').read_text('latin-1'))); t=re.sub(r'\s+',' ',t)
G={}
for m in re.finditer(r'((?:(?:Ch/)?(?:U|So|Mainz|MongHT|Ch) ?\d+[a-z–\-]*)(?: ?\+ ?(?:(?:Ch/)?(?:U|So|Mainz|MongHT|Ch) ?)?\d+[a-z–\-]*)+)',t): 
    s=tuple(sorted(re.sub(r'\s','',x) for x in m[1].split('+'))); G[s]=m[1]
print(len(G),'joined groups'); [print(' ',g) for g in G.values()]
json.dump([list(k) for k in G],open(D/'key_remarks.json','w'))
