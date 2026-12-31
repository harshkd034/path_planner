import sys
import fsds
import os
import time

import matplotlib.pyplot as plt
import math

import numpy as np

client=fsds.FSDSClient()
client.confirmConnection()

controls=fsds.CarControls()

max_steer=math.radians(25)

throttle_ff=0.2  #current throttle
Kp,Ki,Kd=1.0,0.0,0.0          # CHANGED: Kp 4 was too aggressive

#addign velocuty cinstraints
Kp_v,Ki_v=0.3,0.1

vs=np.linspace(4,10,10) #[0.5,1.0,1.5,2.0,2.5,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0]

time_taken={}

for i in vs:
    # fresh start for every speed
    client.reset()
    client.enableApiControl(True)
    controls.throttle=0
    controls.steering=0
    controls.brake=0
    client.setCarControls(controls)
    time.sleep(1)

    state=client.getCarState()
    x0=state.kinematics_estimated.position.x_val
    y0=state.kinematics_estimated.position.y_val
    x_target=x0+20
    y_target=y0+30

    e,t=[],[]
    xv,yv=[],[]                 # MOVED: outside the while loop
    integral=0.0
    integral_v=0.0
    reached=False
    t0=time.time()

    #use try and finally - car alwasy brakes, may be interrupets or crash here
    try:
        while True:

            state=client.getCarState()
            x,y=state.kinematics_estimated.position.x_val,state.kinematics_estimated.position.y_val
            xv.append(x)
            yv.append(y)

            t.append(time.time())
            if math.hypot(x-x_target,y-y_target)<1.5:
                print("Target reached")
                reached=True
                break
            if time.time()-t0>30:                       #timeout
                print("Timed out")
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
                diff=math.atan2(math.sin(diff),math.cos(diff))
                D=diff/delt

            integral+=error*delt
            integral=max(-1.0,min(integral,1.0))

            s=Kp*error + Ki*integral + Kd*D
            steer=max(-max_steer,min(s,max_steer))

            #setting controls
            controls.steering=-steer/max_steer

            #addign celocuty cnstaints
            v=state.speed
            v_error=i-v

            integral_v+=v_error*delt
            integral_v=max(-2.0,min(integral_v,2.0))  #anti-windup

            #fidning the value of throttle just like theway we found steering
            throttle=throttle_ff +Kp_v*v_error + Ki_v*integral_v
            controls.throttle=max(0.0,min(throttle,1.0))
            controls.brake=max(0.0,min(-throttle,1.0))

            client.setCarControls(controls)

            time.sleep(0.05)

        if reached:
            time_taken[i]=time.time()-t0
        plt.plot(xv,yv,label=f"{i} m/s")            # CHANGED: label

    finally:
        controls.throttle=0                          # CHANGED: no plt.show() here
        controls.brake=1
        client.setCarControls(controls)

# path graph, shown once after all runs
plt.plot(x_target,y_target,"rx",label="target")      # NEW
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.axis("equal")
plt.legend()

speeds=list(time_taken.keys())
times=list(time_taken.values())

plt.figure()                                         # NEW: second window
plt.plot(speeds,times,"o-")
plt.xlabel("v target (m/s)")
plt.ylabel("total time taken (s)")
plt.show()                                           # shows both windows

#time falls as v target increases, as long as the car can still make the turn