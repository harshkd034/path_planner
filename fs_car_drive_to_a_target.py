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

"""
state=client.getCarState()
ts=state.timestamp/1e9
#task1: sent a small throttle for 2 secs and then stop
while True:
    controls.throttle=0.2
    client.setCarControls(controls)
    state=client.getCarState()
    if (state.timestamp)/1e9-ts>5:
        break
controls.throttle=0
controls.brake=1
client.setCarControls(controls)
client.enableApiControl(False)


def quat_to_yaw(w, x, y, z):return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
yaw,x,y=[],[],[]
controls.throttle=0.2
controls.steering=-1
for i in range(30):
    client.setCarControls(controls)
    state=client.getCarState()
    o=state.kinematics_estimated.orientation
    yaw.append(quat_to_yaw(o.w_val, o.x_val, o.y_val, o.z_val))
    x.append(o.x_val)
    y.append(o.y_val)
    time.sleep(0.1)
controls.throttle=0
controls.steering=0
controls.brake=1
client.setCarControls(controls)
plt.plot(x,y,label="path")
plt.axis("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Car path")
plt.show()
print(yaw)


#testing inbuilt dunction fsds.utisl.to_eularian_angles
controls.throttle=0.2
controls.steering=-1
yaw=[]
for i in range(20):
    client.setCarControls(controls)
    state=client.getCarState()
    o=state.kinematics_estimated.orientation
    yaw.append(fsds.utils.to_eularian_angles(o)[2])
    time.sleep(0.1)
print(yaw)
controls.throttle=0
controls.steering=0
controls.brake=1
client.setCarControls(controls)
client.enableApiControl(False)


state=client.getCarState()
x0=state.kinematics_estimated.position.x_val
y0=state.kinematics_estimated.position.y_val
target=5
controls.throttle=0.2
controls.steering=0
while True:
    client.setCarControls(controls)
    state=client.getCarState()
    x=state.kinematics_estimated.position.x_val
    y=state.kinematics_estimated.position.y_val
    if math.hypot(x-x0,y-y0)>target:
        print("Target reached")
        break
controls.throttle=0
controls.brake=1
client.setCarControls(controls)
client.enableApiControl(False)



state=client.getCarState()
x0=state.kinematics_estimated.position.x_val
y0=state.kinematics_estimated.position.y_val

x_target=10
y_target=1

max_steer=math.radians(25)

controls.throttle=0.2
controls.steering=0
client.setCarControls(controls)


#use try and finally - car alwasy brakes, may be interrupets or crash here
try:
    while True:
        state=client.getCarState()
        x,y=state.kinematics_estimated.position.x_val,state.kinematics_estimated.position.y_val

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

        steer=max(-max_steer,min(error,max_steer))

        #setting controls
        controls.steering=-steer/max_steer
        #controls.throttle=0.2 if state.speed<2 else 0.0
        client.setCarControls(controls)
    
        time.sleep(0.05)

finally:
    controls.throttle=0
    controls.brake=1
    client.setCarControls(controls)


#using PID controller

#proportional- assumiing the steering is directy proportinal to the error - output=Kp*error

#integral- reacts to error over time- output=Ki * integral
#fixes teh small constant leftovers P cant removve

#derivative- reacts to how fast teh car is chaniging- output= Kd*rate
#looks agt the trend, fixes overshoots and wobble

#putting it together
#steerigng= Kp*error + Ki*time + Kd*rate\
#add them app and clampit to the steeering limit
#remmenber the errors for the nexrt time

state=client.getCarState()
x0=state.kinematics_estimated.position.x_val
y0=state.kinematics_estimated.position.y_val

x_target=x0+10
y_target=y0+5

max_steer=math.radians(25)

controls.throttle=0.2
controls.steering=0
client.setCarControls(controls)
Kp,Ki,Kd=1.0,0.0,0.0
e=[]
t=[]
integral=0.0   # NEW: running total of error*dt
#use try and finally - car alwasy brakes, may be interrupets or crash here
try:
    while True:
        
        state=client.getCarState()
        x,y=state.kinematics_estimated.position.x_val,state.kinematics_estimated.position.y_val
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
        print(f"curretn position x={x} and y ={y}")
        time.sleep(0.05)
        

finally:
    controls.throttle=0
    controls.brake=1
    client.setCarControls(controls)



#changin htrottle ith tiem basd eonthe velocity

state=client.getCarState()
x0=state.kinematics_estimated.position.x_val
y0=state.kinematics_estimated.position.y_val

x_target=x0+10
y_target=y0-5

max_steer=math.radians(25)

throttle_ff=0.2  #current throttle
controls.throttle=throttle_ff
controls.steering=0
client.setCarControls(controls)
Kp,Ki,Kd=1.0,0.0,0.0
e=[]
t=[]
xv,yv=[],[]

#addign velocuty cinstraints
v_target=2.0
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

        print(f"current position x={x} and y ={y} with throttle ={throttle}")

        time.sleep(0.05)
        

finally:
    ts=time.time()
    print(f"\nTime taken to reach target {ts-t0}s.")
    controls.throttle=0
    controls.brake=1
    client.setCarControls(controls)

    plt.scatter(xv,yv)
    plt.xlabel("x (m)")
    plt.ylabel("y(m)")
    plt.axis("equal")
    plt.show()


        


state=client.getCarState()
x0=state.kinematics_estimated.position.x_val
y0=state.kinematics_estimated.position.y_val

x_target=x0+10
y_target=y0-5

max_steer=math.radians(25)

throttle_ff=0.2  #current throttle
controls.throttle=throttle_ff
controls.steering=0
client.setCarControls(controls)
Kp,Ki,Kd=1.0,0.0,0.0
e=[]
t=[]
xv,yv=[],[]

#addign velocuty cinstraints
v_target=2.0  #like max_steer
Kp_v,Ki_v=0.3,0.1
integral_v=0.0

integral=0.0   # NEW: running total of error*dt


vs=np.linspace(0.5,v_target,6)

#use try and finally - car alwasy brakes, may be interrupets or crash here

time_taken={}

for i in vs:
    try:
        while True:
            t0=time.time()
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
            v_error=i-v

            integral_v+=v_error*delt
            integral_v=max(-2.0,min(integral_v,2.0))  #anti-windup

            #fidning the value of throttle just like theway we found steering
            throttle=throttle_ff +Kp_v*v_error + Ki_v*integral_v
            controls.throttle=max(0.0,min(throttle,1.0))
                    
    

            print(f"current position x={x} and y ={y} with throttle ={throttle}")

            time.sleep(0.05)
        ts=time.time()
        time_taken[i]=ts-t0
        

    finally:
        client.reset()
        controls.throttle=0
        client.setCarControls(controls)
        
        plt.scatter(xv,yv)
        plt.xlabel("x (m)")
        plt.ylabel("y(m)")
        plt.axis("equal")
        plt.show()

v_target=time_taken.keys()
t=time_taken.values()

plt.scatter(t,v_target)
plt.xlabel("totak ttime taken(s)")
plt.ylabel("v target (m/s)")
plt.show()


#change in time wrt ti the v_target mark_2
state=client.getCarState()

x0=state.kinematics_estimated.position.x_val    
y0=state.kinematics_estimated.position.y_val

x_target=x0+10                                  
y_target=y0-5

max_steer=math.radians(25)

throttle_ff=0.2  #current throttle
Kp,Ki,Kd=1.0,0.0,0.0
xv,yv=[],[]

#addign velocuty cinstraints
Kp_v,Ki_v=0.3,0.1

vs=np.linspace(0.5,5,10)  #[0.5,1.0,1.5,2.0,2.5,3.0]   # CHANGED

time_taken={}

for i in vs:
    # NEW: fresh start for every speed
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

            #print(f"current position x={x} and y ={y} with throttle ={throttle}")

            time.sleep(0.05)

        if reached:                                      
            time_taken[i]=time.time()-t0

    finally:
        controls.throttle=0
        controls.brake=1
        client.setCarControls(controls)

speeds=list(time_taken.keys())     
times=list(time_taken.values())    

plt.scatter(speeds,times)
plt.xlabel("v target (m/s)")
plt.ylabel("total time taken (s)")
plt.show()


#as v target increases the tiem taken decreases

"""