"""Rank sustained narrow-band energy for listening; scores are not pass/fail."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.signal import stft
from scipy.io import wavfile
def scan(path):
 sr,x=wavfile.read(path)
 if x.dtype.kind=='i':x=x.astype(float)/(2**(8*x.dtype.itemsize-1))
 elif x.dtype==np.uint8:x=(x.astype(float)-128)/128
 if x.ndim==2:x=x.mean(axis=1)
 n=min(1024,len(x));f,t,z=stft(x,sr,nperseg=n,noverlap=n//2)
 v=abs(z)**2;hi=(f>=3500)&(f<12000)
 if not hi.any():raise ValueError(f'Insufficient bandwidth: {path}')
 u=v[hi].max(0)/(v.sum(0)+1e-15);u[v.sum(0)<1e-5]=0
 k=max(1,min(len(u),round(.1*sr/(n-n//2))));s=np.convolve(u,np.ones(k)/k,'valid');i=s.argmax()
 return round(float(s[i]),4),round(float(t[i]),2)
