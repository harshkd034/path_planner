import sys
import fsds
import os
import time

import matplotlib.pyplot as plt
import math

import numpy as np

client=fsds.FSDSClient()
client.confirmConnection()

client.enableApiControl(True)
client.reset()

controls=fsds.CarControls()

#REACTIO OF THE CAR WRT TO KP

max_steer=math.radians(25)

throttle_ff=0.2  #current throttle
Ki,Kd=0.0,0.0
Kp=[0.5,1,2,4,8,16,32,64,128]

xv,yv=[],[]

#addign velocuty cinstraints
Kp_v,Ki_v=0.3,0.1


time_taken={}
err={}
for i in Kp:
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
    x_target=x0+10
    y_target=y0-5

    e,t=[],[]
    integral=0.0
    integral_v=0.0
    v_target=1.2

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
            if math.hypot(x-x_target,y-y_target)<1.5:   # CHANGED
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

            s=i*error + Ki*integral + Kd*D
            steer=max(-max_steer,min(s,max_steer))

            #setting controls
            controls.steering=-steer/max_steer

            #addign celocuty cnstaints
            v=state.speed
            v_error=v_target-v

            integral_v+=v_error*delt
            integral_v=max(-2.0,min(integral_v,2.0))  #anti-windup

            #fidning the value of throttle just like theway we found steering
            throttle=throttle_ff +Kp_v*v_error + Ki_v*integral_v
            controls.throttle=max(0.0,min(throttle,1.0))
            controls.brake=max(0.0,min(-throttle,1.0))   

            client.setCarControls(controls)              

            #print(f"current position x={x} and y ={y} with throttle ={throttle}")

            time.sleep(0.05)

        if reached:                                      
            time_taken[i]=time.time()-t0

        err[i]=([s - t0 for s in t[:len(e)]], e)    # (times, errors) for this Kp

    finally:
        controls.throttle=0
        controls.brake=1
        client.setCarControls(controls)

times=list(time_taken.values())  

fig,ax=plt.subplots(2,1,figsize=(12,8))         

ax[0].plot(list(time_taken.keys()),list(time_taken.values()),"o-")
ax[0].set_xlabel("Kp")
ax[0].set_ylabel("total time taken (s)")
ax[0].set_title("Variation of Kp with total time taken")

for k,(ts,errors) in err.items():                # one line per Kp
    ax[1].plot(ts,[math.degrees(a) for a in errors],label=f"Kp={k}")
ax[1].axhline(0,color="gray",linestyle="--")
ax[1].set_xlabel("time (s)")
ax[1].set_ylabel("error (deg)")
ax[1].legend()

plt.tight_layout()
plt.show()