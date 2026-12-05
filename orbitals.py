from pathlib import Path
from collections import Counter
import itertools,re
import numpy as np
from sympy.parsing.sympy_parser import parse_expr,standard_transformations,implicit_multiplication_application,convert_xor
import sympy as sp
import sys

source_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("charts.tex")
source = source_path.read_text(encoding="utf-8")
names='abcdew'
xs=sp.symbols(' '.join(names))
def matrix(name):
    match=re.search(re.escape(name)+r'=\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}',source,re.S)
    res=[]
    for row in match[1].strip().split(r'\\'):
        rr=[]
        for cell in row.strip().split('&'):
            c=cell.strip()
            while r'\frac' in c:
                c1=re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}',r'((\1)/(\2))',c.replace('^{2}','^2').replace('^{-1}','^(-1)'))
                assert c1!=c,c;c=c1
            c=c.replace('{','(').replace('}',')').replace('^','**')
            v=parse_expr(c,local_dict=dict(zip(names,xs)),transformations=standard_transformations+(implicit_multiplication_application,convert_xor))
            p=v.as_powers_dict()
            rr.append((int(v.subs(dict.fromkeys(xs,1))),tuple(int(p.get(x,0)) for x in xs)))
        res.append(rr)
    return res
def exact_orbits(A):
    V=list(itertools.product(range(8),repeat=2))
    nbr={v:set() for v in V}
    for i,(a,c) in enumerate(V):
        for b,d in V[:i]:
            counts=Counter()
            for j in range(8):
                sa,sc,sb,sd=[A[t][j][0] for t in (a,c,b,d)]
                ea,ec,eb,ed=[A[t][j][1] for t in (a,c,b,d)]
                counts[tuple(p-q-r+s for p,q,r,s in zip(ea,ec,eb,ed))]+=sa*sc*sb*sd
            if any(counts.values()):
                nbr[a,c].add((b,d));nbr[b,d].add((a,c))
    pending=set(V);out=[]
    while pending:
        stack=[pending.pop()];c=[]
        while stack:
            v=stack.pop();c.append(v);new=nbr[v]&pending;pending-=new;stack.extend(new)
        out.append((len(c),sum(len(nbr[v]) for v in c)//2))
    return sorted(out)
def modranks(A,powers):
    p=1201
    H=np.array([[sg*pow(11,sum(x*y for x,y in zip(ex,powers))%1200,p)%p for sg,ex in row] for row in A],dtype='int64')
    inv=np.array([[pow(int(a),-1,p) for a in row] for row in H])
    assert np.array_equal(H@inv.T%p,np.eye(8,dtype=int)*8)
    Q=(H[:,None,:]*inv[None,:,:])%p
    invQ=Q.swapaxes(0,1)
    D=(invQ.reshape(64,8)@Q.reshape(64,8).T).reshape(8,8,8,8)%p
    ranks=[]
    for k in (2,3):
        words=np.array(list(itertools.product(range(8),repeat=k)))
        B=np.ones((len(words),)*2,dtype='int64')
        for s in range(k):
            a,c=words[:,s],words[:,(s+1)%k]
            B=B*D[a[:,None],a[None,:],c[:,None],c[None,:]]%p
        B=(B-np.eye(len(words),dtype=int)*8**(k+1))%p
        rank=0
        for j in range(len(B)):
            rows=np.flatnonzero(B[rank:,j])
            if not len(rows):continue
            t=rank+int(rows[0]);B[[rank,t]]=B[[t,rank]]
            pivot=B[rank,j:]*pow(int(B[rank,j]),-1,p)%p
            B[rank+1:,j:]=(B[rank+1:,j:]-B[rank+1:,j,None]*pivot)%p
            rank+=1
        ranks.append(rank)
    return tuple(ranks)
expected_orbits = {
    "A": [(8, 28), (8, 28), (16, 104), (32, 336)],
    "B": [(8, 28), (24, 180), (32, 384)],
    "C": [(8, 28), (8, 28), (48, 568)],
}
for tag in 'ABC':
    A=matrix(r'F_8^{\mathrm '+tag+';u}')
    components = exact_orbits(A)
    assert components == expected_orbits[tag], (tag, components)
    print(tag, components, flush=True)
for nm in [r'F_8^{abcd}',r'F_8^{ab}',r'K_8^{ab}',r'M_8^a']:
    A=matrix(nm); powers=(1,2 if nm.startswith('K') else 1,1,1,1,400)
    assert modranks(A,powers)==(62,507),nm
    if nm.startswith('F'):assert modranks(list(zip(*A)),powers)==(62,507)
    print(nm,'degree 2 and 3 pivots verified',flush=True)
