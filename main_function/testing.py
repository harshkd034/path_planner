import numpy as np
a=np.array([[1,2],
   [4,5],
   [7,8]],dtype=float)
print(np.roll(a,-1,axis=1))
b=np.roll(a,-1,axis=0)
m=np.hypot(*(b-a).T)
#print(m)

a=np.array([1,2,3,4,5])
print(np.pad(a,2,mode="constant"))
print(np.empty((0,2)))