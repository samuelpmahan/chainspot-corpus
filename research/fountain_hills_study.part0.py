#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from skimage.graph import route_through_array

EXPECTED='20a60a7c92cadf43cccffbb2d6b3710a2bc16090ddfb79d10a1b85350debb503'
CONTROLS={'DashsTrack':0,'Heritage':426,'Lenard':426,'TowneLake':528}
FOUNTAIN=['FountainHills-full','FountainHills-1','FountainHills-2','Fountain Hills-lazy']

def rgb(p):
 b=p.read_bytes()
 if b.startswith(b'version https://git-lfs.github.com/spec/v1'): raise RuntimeError(f'LFS pointer: {p}')
 return np.asarray(Image.open(p).convert('RGB'))
def gray(a): return np.floor(a[...,0]*.299+a[...,1]*.587+a[...,2]*.114+.5).astype(np.uint8)
def luma(a): a=np.asarray(a,float); return .2126*a[...,0]+.7152*a[...,1]+.0722*a[...,2]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mkdir(p): p.mkdir(parents=True,exist_ok=True); return p

def badges(im,cap=32):
 m=(gray(im)<=50).astype(np.uint8); n,_,st,ce=cv2.connectedComponentsWithStats(m,8); q=[]
 for i in range(1,n):
  x,y,w,h,A=map(int,st[i]); f=A/(w*h) if w*h else 0; ar=w/h if h else 0
  if 12<=w<=120 and 9<=h<=90 and 1.12<=ar<=1.75 and f>=.55:q.append(dict(x=x,y=y,w=w,h=h,fill=f,cx=float(ce[i,0]),cy=float(ce[i,1])))
 if not q:return []
 tol=math.log(1.2); best=[]; bf=-1
 for s in q:
  c=[p for p in q if max(abs(math.log(s['w']/p['w'])),abs(math.log(s['h']/p['h'])))<=tol]; fs=sum(p['fill'] for p in c)
  if len(c)>len(best) or (len(c)==len(best) and fs>bf):best,bf=c,fs
 mw=np.median([p['w'] for p in best]); mh=np.median([p['h'] for p in best])
 return sorted(best,key=lambda p:(abs(math.log(p['w']/mw))+abs(math.log(p['h']/mh)),-p['fill'],p['y']))[:cap]
def bsum(bs):
 if not bs:return {'count':0}
 w=np.array([b['w'] for b in bs]);h=np.array([b['h'] for b in bs]);mw=float(np.median(w));mh=float(np.median(h))
 return {'count':len(bs),'medianWidthPx':mw,'medianHeightPx':mh,'uiScalePx':(mw/30+mh/23)/2,'medianFill':float(np.median([b['fill'] for b in bs]))}

def darkbody(im):
 m=(gray(im)<=60).astype(np.uint8);n,_,st,_=cv2.connectedComponentsWithStats(m,8);best=None;score=-1
 for i in range(1,n):
  x,y,w,h,A=map(int,st[i]); ar=w/h if h else 0; f=A/(w*h) if w*h else 0
  if 1.05<=ar<=1.9 and f>=.45 and A*f>score:best=(x,y,w,h);score=A*f
 return best
def glyphs(body):
 m=(gray(body)>=145).astype(np.uint8);m[:1]=0;m[-1:]=0;m[:,:1]=0;m[:,-1:]=0;n,L,st,_=cv2.connectedComponentsWithStats(m,8);cs=[];mina=max(3,int(.006*m.size))
 for i in range(1,n):
  x,y,w,h,A=map(int,st[i]);
  if A>=mina and h>=max(4,int(.18*m.shape[0])):cs.append((x,A,(L[y:y+h,x:x+w]==i).astype(np.uint8)))
 if len(cs)>2:cs=sorted(sorted(cs,key=lambda z:z[1],reverse=True)[:2],key=lambda z:z[0])
 else:cs.sort(key=lambda z:z[0])
 return [z[2] for z in cs]
def norm(m,H=32,W=24):
 yy,xx=np.nonzero(m)
 if not len(xx):return np.zeros((H,W),np.float32)
 c=m[yy.min():yy.max()+1,xx.min():xx.max()+1].astype(np.uint8)*255;s=min((W-4)/c.shape[1],(H-4)/c.shape[0]);nw=max(1,round(c.shape[1]*s));nh=max(1,round(c.shape[0]*s));r=cv2.resize(c,(nw,nh),interpolation=cv2.INTER_AREA)/255.;o=np.zeros((H,W),np.float32);x=(W-nw)//2;y=(H-nh)//2;o[y:y+nh,x:x+nw]=r;return o
def sim(a,b):
 a=a.ravel().astype(float);b=b.ravel().astype(float);a-=a.mean();b-=b.mean();d=np.linalg.norm(a)*np.linalg.norm(b);return float(a@b/d) if d>1e-9 else -1
def prototypes(td):
 S={str(i):[] for i in range(10)}; margins=[]
 for n in range(1,19):
  im=rgb(td/f'hole-{n:02d}.png');bb=darkbody(im)
  if not bb:continue
  x,y,w,h=bb;margins.append((x/w,y/h,(im.shape[1]-x-w)/w,(im.shape[0]-y-h)/h));gs=glyphs(im[y:y+h,x:x+w]);s=str(n)
  if len(gs)==len(s):
   for d,g in zip(s,gs):S[d].append(norm(g))
 P={d:np.mean(v,axis=0) for d,v in S.items() if v};M=np.median(np.array(margins),axis=0);return P,dict(zip(['left','top','right','bottom'],map(float,M)))
def nscore(body,n,P):
 gs=glyphs(body);s=str(n)
 if len(gs)!=len(s):return -1e6
 return float(np.mean([sim(norm(g),P[d]) for g,d in zip(gs,s)]))
def labels20(im,bs,P,N=20):
 S=np.array([[nscore(im[b['y']:b['y']+b['h'],b['x']:b['x']+b['w']],n,P) for n in range(1,N+1)] for b in bs]);k=max(S.shape);Q=np.full((k,k),-1e6);Q[:S.shape[0],:S.shape[1]]=S;r,c=linear_sum_assignment(-Q);out=[]
