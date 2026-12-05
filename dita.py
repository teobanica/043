from collections import Counter
from itertools import product, permutations
from math import gcd, comb, factorial
import numpy as np
from sympy import Matrix, ZZ, eye, ones, kronecker_product
from sympy.matrices.normalforms import smith_normal_form

# Direct images of the anchored mixed-difference matrix, computed over Z.
for m,n in product(range(2,7),repeat=2):
 A=eye(m-1)+ones(m-1)
 B=eye(n-1)+ones(n-1)
 M=smith_normal_form(kronecker_product(A,B),domain=ZZ)
 for h in range(1,18):
  g=lambda k:h//gcd(h,k)
  d=1
  for x in M.diagonal():d*=g(int(x))
  assert d==h**((m-2)*(n-2))*g(m)**(n-2)*g(n)**(m-2)*g(m*n)
print('Smith indices verified for sizes 2...6, phase orders 1...17')

# Walk counts via an independent dynamic program: remember signed traversals on each
# non-anchored edge, storing them either exactly or mod h.
def moments(m,n,h,kmax):
 size=(m-1)*(n-1)
 def edge(v,i,b,step):
  if i and b:
   pos=(i-1)*(n-1)+b-1
   w=v[pos]+step
   return v[:pos]+((w%h if h else w),)+v[pos+1:]
  return v
 zero=(0,)*size
 state={(0,zero):1}
 out=[]
 for k in range(1,kmax+1):
  temp=Counter()
  for (i,v),count in state.items():
   for b in range(n): temp[b,edge(v,i,b,1)]+=count
  new=Counter()
  for (b,v),count in temp.items():
   for j in range(m): new[j,edge(v,j,b,-1)]+=count
  state=new
  out.append(state[0,zero]//n)
 return out
for m,n,h in [(2,2,3),(2,3,5),(3,3,2),(2,4,3)]:
 s=moments(m,n,h,2*h);g=moments(m,n,0,2*h)
 assert s[:-1]==g[:-1] and s[-1]-g[-1]==(m-1)*(n-1)
 print('first deviation',m,n,h,2*h,s[-1]-g[-1])

# Matrix level confirmation of orbital and third-space counts via a modular prime.
p=1201;g=11
def matrix(ex,z):
 w=pow(g,300,p)
 return np.array([[(-1)**(i*j)*pow(w,a*b,p)*pow(z,i*ex[b],p)%p for j,b in product(range(2),range(4))] for i,a in product(range(2),range(4))],dtype=np.int64)
def transfer(H,k):
 n=len(H); iv=np.vectorize(lambda a:pow(int(a),-1,p))(H)
 assert np.array_equal(H@iv.T%p,8*np.eye(8))
 Q=(H[:,None,:]*iv[None,:,:]%p).reshape(64,8)
 P=(((iv[:,None,:]*H[None,:,:]%p).reshape(64,8)@Q.T)%p).reshape((8,)*4)
 I=np.array(list(product(range(8),repeat=k))); Z=np.ones((len(I),len(I)),dtype=np.int64)
 for s in range(k):
  t=(s+1)%k
  Z=Z*P[I[:,s,None],I[None,:,s],I[:,t,None],I[None,:,t]]%p
 ids=np.arange(len(I));Z[ids,ids]=(Z[ids,ids]-pow(8,k+1,p))%p
 return Z
def nullity(Z):
 Z=Z.copy();r=0
 for j in range(Z.shape[1]):
  v=np.flatnonzero(Z[r:,j])
  if len(v)==0:continue
  t=r+v[0]; Z[[r,t]]=Z[[t,r]]; Z[r,j:]=Z[r,j:]*pow(int(Z[r,j]),-1,p)%p
  Z[r+1:,j:]=(Z[r+1:,j:]-Z[r+1:,j,None]*Z[r,j:])%p;r+=1
 return Z.shape[1]-r
for k in (2,3):
 a,b=[transfer(matrix(ex,g),k) for ex in [(0,1,0,1),(0,1,1,0)]]
 vals=[nullity(a),nullity(b),nullity(np.vstack((a,b)))]
 assert vals==([6,5,5] if k==2 else [40,28,28])
 print('modular dimensions on both loops and their union',k,vals)
for t in [.167, .618, 1.3]:
 for E,const,amp,fr in [([0,1,0,0],1792,256,2),([0,1,2,3],1536,512,4)]:
  F=np.array([[(-1)**(i*j)*(1j)**(a*b)*np.exp(1j*t*i*E[b]) for j,b in product(range(2),range(4))] for i,a in product(range(2),range(4))])
  S=F**2
  assert abs(np.linalg.norm(S@S.conj().T)**2-(const+amp*np.cos(fr*t)))<1e-8
print('flux formulas verified directly from 8 by 8 matrices')
