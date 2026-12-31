import sys
import fsds
import os
import time

import matplotlib.pyplot as plt
import math

import numpy as np
from matplotlib.animation import FuncAnimation  

client=fsds.FSDSClient()
client.confirmConnection()
client.reset()
client.enableApiControl(True)
time.sleep(1)

controls=fsds.CarControls()


state=client.getCarState()
x0=state.kinematics_estimated.position.x_val
y0=state.kinematics_estimated.position.y_val

x_target=x0+20
y_target=y0+30

max_steer=math.radians(25)

throttle_ff=0.2  #current throttle
controls.throttle=throttle_ff
controls.steering=0
client.setCarControls(controls)
Kp,Ki,Kd=4.0,0.0,0.0
e=[]
t=[]
xv,yv=[],[]

#addign velocuty cinstraints
v_target=1.2
Kp_v,Ki_v=0.3,0.1
integral_v=0.0

integral=0.0   # NEW: running total of error*dt

t0=time.time()
#use try and finally - car alwasy brakes, may be interrupets or crash here
try:
    while True:
        
        state=client.getCarState()
        x,y=state.kinematics_estimated.position.x_val,state.kinematics_estimated.position.y_val
        xv.append(x)
        yv.append(y)

        t.append(time.time())   
        if math.hypot(x-x_target,y-y_target)<0.5:
            print("Target reached")
            break
    
        angle=math.atan2(y_target-y,x_target-x)

        #yaw- the direcction the cars nosein pointing
        yaw=fsds.utils.to_eularian_angles(state.kinematics_estimated.orientation)[2]

        #error- 
        error=angle-yaw

        #wraoppngi the angel to -180 to 180 degrees
        error=math.atan2(math.sin(error),math.cos(error))
        e.append(error)

        #finding D and I
        if len(e)<2:   
            delt=0.05
            D=0.0
        else:
            delt=t[-1]-t[-2]
            diff=e[-1]-e[-2]   
            diff=math.atan2(math.sin(diff),math.cos(diff))   # NEW: wrap the difference
            D=diff/delt   # CHANGED: parentheses fixed

        integral+=error*delt   # CHANGED: running total with dt
        integral=max(-1.0,min(integral,1.0))   # NEW: limit to stop windup

        s=Kp*error + Ki*integral + Kd*D   # CHANGED: Ki is no longer applied twice
        steer=max(-max_steer,min(s,max_steer))

        #setting controls
        controls.steering=-steer/max_steer
        #controls.throttle=0.2 if state.speed<2 else 0.0
        client.setCarControls(controls)

        #addign celocuty cnstaints
        v=state.speed
        v_error=v_target-v

        integral_v+=v_error*delt
        integral_v=max(-2.0,min(integral_v,2.0))  #anti-windup

        #fidning the value of throttle just like theway we found steering
        throttle=throttle_ff +Kp_v*v_error + Ki_v*integral_v
        controls.throttle=max(0.0,min(throttle,1.0))

        #print(f"current position x={x} and y ={y} with throttle ={throttle}")

        time.sleep(0.05)
        

finally:
    ts=time.time()
    print(f"\nTime taken to reach target {ts-t0}s.")
    controls.throttle=0
    controls.brake=1
    client.setCarControls(controls)
    """
    plt.plot(xv,yv)
    plt.xlabel("x (m)")
    plt.ylabel("y(m)")
    plt.axis("equal")
    plt.show()"""

    fig,ax=plt.subplots()
    ax.plot(xv,yv,"--",color="white")
    ax.axis("equal")
    ax.plot(xv[::50],yv[::50],"k.")
    #dot,=ax.plot([],[],"ro")
    trial,=ax.plot([],[],"b-")

    def update(i):
        #dot.set_data([xv[i]],[yv[i]])
        trial.set_data(xv[:i+1],yv[:i+1])

    ani=FuncAnimation(fig,update,frames=range(0,len(xv),5),interval=50)
    plt.show()

