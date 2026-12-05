from collections import Counter
from itertools import product
from math import exp,pi
import numpy as np
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form

def table(d,kind="cyclic"):
    return np.array([[(i-j)%d if kind=="cyclic" else i^j for j in range(d)] for i in range(d)])
def tests(a,A,B):
    m,n=a.shape
    cols=[]; grid=[]
    for i,j in product(range(1,m),range(1,n)):
        v=a[A[:,i],:][:,B[:,j]]-a[A[:,i],:]-a[:,B[:,j]]+a
        dif=v[0,:]-v
        cols.append((dif-dif[:,0,None])[1:,1:].ravel())
        grid.append(dif[1:,:].ravel())
    return np.array(cols).T,np.array(grid).T
def indices(x,h):
    sn=smith_normal_form(Matrix(x),domain=ZZ)
    from math import prod,gcd
    return prod(h//gcd(int(d),h) for d in sn.diagonal() if d)
def sample(m,n,h,kind):
    A=table(m);B=table(n,kind); counts=Counter()
    for vals in product(range(h),repeat=(m-1)*(n-1)):
        a=np.zeros((m,n),dtype=int)
        a[1:,1:]=np.array(vals).reshape(m-1,n-1)
        M,_=tests(a,A,B)
        counts[indices(M,h)]+=1
    return dict(sorted(counts.items()))
for m,n,h,kind,want in [(2,4,3,"cyclic",{1:1,3:2,9:8,27:16}),
                         (2,4,3,"walsh",{1:1,3:6,9:12,27:8}),
                         (3,3,3,"cyclic",{1:27,3:54}),
                         (2,3,4,"cyclic",{1:4,4:12}),
                         (2,3,5,"cyclic",{1:1,25:24}),
                         (2,2,9,"cyclic",{1:1,3:2,9:6})]:
    v=sample(m,n,h,kind)
    assert v==want,(v,want)
    print(m,n,h,kind,v)
for m,n in product(range(2,7),repeat=2):
    a=np.zeros((m,n),dtype=int);a[-1,-1]=1
    mat,grid=tests(a,table(m),table(n))
    from math import gcd
    for h in range(1,13):
        assert indices(grid,h)==h**((m-1)*(n-1))//gcd(h,m)**(n-1)
print("Single-coordinate finite grid indices checked for sizes 2..6, orders 1..12")
target=sum(exp(-pi*pi*j*j/4) for j in range(-10,11))
last=1.0
for h in (9,21,51):
    x=2*pi*np.arange(h)/h
    a=np.abs(1+np.exp(1j*x))
    c=(((2+a)/4)**(h*h)+((2-a)/4)**(h*h)).sum()
    print("order 4 relative theta error",h,c-target)
    assert abs(c-target)<last and abs(c-target)<0.19/(h*h)
    last=abs(c-target)
A=table(2);B=table(4);a=np.array([[0,0,0,0],[0,1,2,0]])
mat,_=tests(a,A,B)
assert indices(mat,5)==25
v1=np.array([0,1,0,0]);v2=np.array([0,1,2,3])
for v,energy in [(v1,768),(v2,5120)]:
    theta=np.stack((v*0,v));p=theta-theta.mean(axis=0)-theta.mean(axis=1)[:,None]+theta.mean()
    assert abs(4*8**3*(p*p).sum()-energy)<1e-10
print("Energy values checked")

