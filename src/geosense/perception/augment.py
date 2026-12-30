from __future__ import annotations
import numpy as np

def weather_augment(image, *, fog=0.0, rain=0.0, brightness=1.0, noise_sigma=0.0, seed=None):
    """Deterministic-capable image weather augmentation; inputs/outputs are uint8 BGR/RGB arrays."""
    import cv2
    x=np.asarray(image).copy()
    if x.ndim!=3 or x.shape[2]!=3: raise ValueError('image must be HxWx3')
    rng=np.random.default_rng(seed); x=np.clip(x.astype(np.float32)*brightness,0,255)
    fog=float(np.clip(fog,0,1)); rain=float(np.clip(rain,0,1))
    if fog:
        haze=np.full_like(x, np.mean(x,axis=(0,1),keepdims=True)+35)
        x=(1-fog)*x+fog*haze
    if rain:
        layer=np.zeros(x.shape[:2],np.uint8); n=max(1,int(x.shape[0]*x.shape[1]*rain*.015))
        ys=rng.integers(0,x.shape[0],n); xs=rng.integers(0,x.shape[1],n)
        layer[ys,xs]=rng.integers(120,256,n,dtype=np.uint8)
        layer=cv2.GaussianBlur(layer,(3,3),0)
        streak=cv2.warpAffine(layer,np.float32([[1,0,2],[0,1,7]]),(x.shape[1],x.shape[0]))
        x=np.clip(x+streak[...,None]*rain*.65,0,255)
    if noise_sigma:
        x=np.clip(x+rng.normal(0,noise_sigma,x.shape),0,255)
    return x.astype(np.uint8)
