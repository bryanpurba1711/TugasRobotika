"""Causal, one sample at a time observer and MLP with persistent states."""
import math
import numpy as np
from dynamics import DT, NOMINAL

class Stream:
    def __init__(self, gain, model=None):
        self.gain = gain
        self.model = model
        self.a,self.b,self.d = NOMINAL.inertia_terms
        self.p_prev = self.beta_prev = self.motor_prev = None
        self.r = np.zeros(2)
        self.rs = np.zeros((4,2))
        self.ms = None
        self.rp = np.exp(-DT/np.array([.003,.015,.08,.45]))[:,None]
        self.mp = np.exp(-DT/np.array([.08,.45]))[:,None]

    def step(self, measurements):
        q1,q2,v1,v2,u1,u2 = measurements
        a,b,d = self.a,self.b,self.d
        c = b*math.cos(q2)
        h = b*math.sin(q2)
        p = np.array([(a+2*c)*v1+(d+c)*v2,(d+c)*v1+d*v2])
        g1,g2 = NOMINAL.gravity_torque(q1,q2)
        motor = np.array([u1-NOMINAL.damping*v1,u2-NOMINAL.damping*v2])
        beta = motor - [g1,g2+h*(v1+v2)*v1]
        if self.p_prev is not None:
            self.r = (1-DT*self.gain)*self.r + self.gain*(p-self.p_prev-DT*self.beta_prev)
        self.p_prev,self.beta_prev = p,beta
        if self.model is None:
            return self.r.copy()
        if self.ms is None:
            self.ms = np.tile(motor,(2,1))
            self.motor_prev = motor
        self.rs = self.rp*self.rs+(1-self.rp)*self.r
        self.ms = self.mp*self.ms+(1-self.mp)*self.motor_prev
        self.motor_prev = motor
        x = np.concatenate(([math.sin(q1),math.sin(q2),math.cos(q1),math.cos(q2),v1,v2,u1,u2],self.r,self.rs.ravel(),self.ms.ravel()))
        members=self.model if isinstance(self.model,list) else [self.model]
        correction=np.zeros(2)
        for scaler,network in members:
            z=(x-scaler.mean_)/scaler.scale_
            for i,(w,bias) in enumerate(zip(network.coefs_,network.intercepts_)):
                z=z @ w + bias
                if i < len(network.coefs_)-1:
                    z=np.maximum(z,0.)
            correction+=z
        return self.r-correction/len(members)
