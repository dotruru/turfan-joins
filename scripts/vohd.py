import re,json,pathlib,collections
D=pathlib.Path('data'); t=(D/'vohd_u.txt').read_text(); C=collections.defaultdict(set); last=None
for l in t[t.index('U 1a'):].splitlines():
    m=re.match(r'\s*U\s*(\d+)\s*([a-z])?\b',l)
    if m: last=(int(m[1]),m[2] or '')
    for v,n in re.findall(r'(1[23],\s?\d+)\s*#\s*(\d+)',l):
        if last: C[last].add((v.replace(' ',''),int(n)))
json.dump([[list(k),[list(x) for x in v]] for k,v in C.items()],open(D/'vohd.json','w'))
G=collections.defaultdict(list)
for k,v in C.items():
    for x in v: G[x].append(k)
multi={k:v for k,v in G.items() if len({a for a,_ in v})>1}
print(len(C),'pieces with a catalogue entry,',len({a for a,_ in C}),'signatures;',len(G),'entries;',len(multi),'entries hold more than one signature')
print('by volume',collections.Counter(k[0] for k in multi)); print(list(multi.items())[:12])
