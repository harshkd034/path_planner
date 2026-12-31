import os,sys,time,math
import numpy as np
import json
import matplotlib.pyplot as plt

lf = lr = 0.765
max_steer=math.radians(25)


with open("racing_line.json") as f:
    data=json.load(f)

line=data["line"]
speed=data["speed"]

P=np.array(line)
v=np.array(speed)

with open("trail.json") as f:
    trail=json.load(f)



def steps(state,steer,accel,dt=0.01):
    x,y,yaw,v=state
    steer=max(-max_steer,min(steer,max_steer))

    #finding slip angel
    beta=math.atan(lr/(lf+lr)*math.tan(steer))

    #findig the updateed values
    x+= v*math.cos(yaw+beta)*dt
    y+=v*math.sin(yaw+beta)*dt
    yaw+=(v/lr)*math.sin(beta)*dt
    v=max(0,v+accel*dt)

    return x,y,yaw,v

def simulate(state,accel,steer,duration=20.0,dt=0.01):
    #storing the values of states fro us to use it later
    history=[state]
    for _ in range(round(duration/dt)):
        state=steps(state,steer,accel,dt)
        history.append(state)
    return history


state=(0.0,0.0,0.0,5.0)
accel=0.7
path=np.array(simulate(state,accel,math.radians(5)))
xs,ys,yaw,v=path[:,0],path[:,1],path[:,2],path[:,3]

plt.plot(xs,ys,"--")
plt.show()

def dist(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])

def controller(xs,ys,yaw,v):
    nxt = np.roll(P, -1, axis=0)      
    d = nxt - P                       
    ds = np.hypot(d[:, 0], d[:, 1])   

    s = np.concatenate([[0.0], np.cumsum(ds[:-1])])   
    total = ds.sum()                  

    th = np.arctan2(d[:, 1], d[:, 0]) 

    
