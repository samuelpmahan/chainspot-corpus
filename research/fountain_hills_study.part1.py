 for i,j in zip(r,c):
  if i>=len(bs) or j>=N:continue
  vals=sorted([(S[i,x],x+1) for x in range(N)],reverse=True);z=dict(bs[i]);z.update(label=int(j+1),glyphScore=float(S[i,j]),bestIndependentLabel=int(vals[0][1]),margin=float(vals[0][0]-vals[1][0]));out.append(z)
 return sorted(out,key=lambda z:z['label'])
def extract(im,b,M):
 x,y,w,h=b['x'],b['y'],b['w'],b['h'];x0=max(0,round(x-M['left']*w));y0=max(0,round(y-M['top']*h));x1=min(im.shape[1],round(x+w+M['right']*w));y1=min(im.shape[0],round(y+h+M['bottom']*h));return im[y0:y1,x0:x1]

def bilinear(im,x,y):
 H,W=im.shape[:2];x=np.clip(x,0,W-1.001);y=np.clip(y,0,H-1.001);x0=int(x);y0=int(y);x1=min(W-1,x0+1);y1=min(H-1,y0+1);tx=x-x0;ty=y-y0;return ((1-ty)*((1-tx)*im[y0,x0]+tx*im[y0,x1])+ty*((1-tx)*im[y1,x0]+tx*im[y1,x1])).astype(float)
def field(im,bh,scale=3):
 H,W=im.shape[:2];w=W//scale;h=H//scale;sm=gaussian_filter(cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32),(.8,.8,0));xs,ys=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));widths=np.linspace(max(8,.22*bh),max(16,2.05*bh),12);best=np.zeros((h,w),np.float32);BW=np.zeros_like(best);BO=np.zeros_like(best);delta=max(1,4/scale)
 def sh(dx,dy):return cv2.remap(sm,(xs+dx).astype(np.float32),(ys+dy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
 for oi,t in enumerate(np.linspace(0,np.pi,12,endpoint=False)):
  nx,ny=-math.sin(t),math.cos(t)
  for ww in widths:
   r=ww/(2*scale);li=sh(-nx*(r-delta),-ny*(r-delta));lo=sh(-nx*(r+delta),-ny*(r+delta));ri=sh(nx*(r-delta),ny*(r-delta));ro=sh(nx*(r+delta),ny*(r+delta));d1=li-lo;d2=ri-ro;n1=np.linalg.norm(d1,axis=2);n2=np.linalg.norm(d2,axis=2);co=(d1*d2).sum(2)/(n1*n2+1e-6);sc=np.minimum(n1,n2)*np.clip(co,0,1);m=sc>best;best[m]=sc[m];BW[m]=ww;BO[m]=oi*15
 nz=best[best>0];p=float(np.percentile(nz,99.5)) if len(nz) else 1;return (np.clip(best/max(p,1e-6),0,1)**.7).astype(np.float32),BW,BO,scale
def samplepoly(P,step=12):
 o=[]
 for a,b in zip(P,P[1:]):
  L=math.hypot(b[0]-a[0],b[1]-a[1]);n=max(2,math.ceil(L/step))
  for i in range(n):t=i/n;o.append((a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t))
 o.append(P[-1]);return np.array(o,float)
def fsamp(F,P,s):
 x=np.clip(np.round(P[:,0]/s).astype(int),0,F.shape[1]-1);y=np.clip(np.round(P[:,1]/s).astype(int),0,F.shape[0]-1);return F[y,x]
def edges(im,P,S,BW,BO,sc,course,hole):
 sv=fsamp(S,P,sc);ww=fsamp(BW,P,sc);oo=fsamp(BO,P,sc);cut=max(.4,float(np.quantile(sv,.45)));out=[]
 for (x,y),u,w,o in zip(P,sv,ww,oo):
  if u<cut or w<=0:continue
  t=math.radians(o);nx,ny=-math.sin(t),math.cos(t);r=w/2;d=max(3,min(7,.12*w));deep=max(d,.2*w)
  for q in (-1,1):
   Oe=bilinear(im,x+q*nx*(r-d),y+q*ny*(r-d));Be=bilinear(im,x+q*nx*(r+d),y+q*ny*(r+d));O=bilinear(im,x+q*nx*max(0,r-deep),y+q*ny*max(0,r-deep));B=bilinear(im,x+q*nx*(r+.65*deep),y+q*ny*(r+.65*deep));out.append(dict(course=course,hole=hole,x=float(x),y=float(y),support=float(u),widthPx=float(w),orientationDeg=float(o),B=B.tolist(),O=O.tolist(),backgroundLuma=float(luma(B)),edgeTransitionMag=float(np.linalg.norm(Oe-Be))))
 return out
def cost(S):return 1+4*(1-S)**2
def leg(C,a,b,s):
 sx,sy=a[0]/s,a[1]/s;gx,gy=b[0]/s,b[1]/s;m=max(30,int(math.hypot(gx-sx,gy-sy)*.6));x0=max(0,int(min(sx,gx)-m));x1=min(C.shape[1]-1,int(max(sx,gx)+m));y0=max(0,int(min(sy,gy)-m));y1=min(C.shape[0]-1,int(max(sy,gy)+m));L=C[y0:y1+1,x0:x1+1].copy();A=(round(sy)-y0,round(sx)-x0);B=(round(gy)-y0,round(gx)-x0);yy,xx=np.ogrid[:L.shape[0],:L.shape[1]]
 for py,px in (A,B):L[(xx-px)**2+(yy-py)**2<=36]=np.minimum(L[(xx-px)**2+(yy-py)**2<=36],1.4)
 p,_=route_through_array(L,A,B,fully_connected=True,geometric=True);p=np.array(p,float);return np.c_[(p[:,1]+x0)*s,(p[:,0]+y0)*s]
def route(C,t,b,g,s):a=leg(C,b,t,s);z=leg(C,b,g,s);return np.vstack([a[::-1],z[1:]])

def s2l(x):x=np.asarray(x,float)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def l2s(x):x=np.clip(x,0,1);return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)*255
def fit(rows,linear=False):
 if len(rows)<10:return {'n':len(rows),'valid':False}
 B=np.array([r['B'] for r in rows]);O=np.array([r['O'] for r in rows]);X=s2l(B) if linear else B/255;Y=s2l(O) if linear else O/255;keep=np.ones(len(rows),bool)
 for _ in range(4):
  A=[];v=[]
  for i in np.where(keep)[0]:
   for c in range(3):q=[X[i,c],0,0,0];q[c+1]=1;A.append(q);v.append(Y[i,c])
  coef=np.linalg.lstsq(A,v,rcond=None)[0];beta=coef[0];I=coef[1:];pred=beta*X+I;e=np.sqrt(((pred-Y)**2).mean(1));keep=e<=np.quantile(e[keep],.85)
 alpha=1-beta;F=I/alpha if abs(alpha)>1e-6 else np.ones(3)*np.nan;pred=beta*X+I;Ps=l2s(pred) if linear else np.clip(pred*255,0,255);Fs=l2s(F) if linear else np.clip(F*255,0,255);R=np.sqrt(((Ps-O)**2).mean(1));return {'n':len(rows),'nRobust':int(keep.sum()),'alpha':float(alpha),'overlayRgb':Fs.tolist(),'rmseSrgb':float(np.sqrt(((Ps-O)**2).mean())),'residualLumaSlope':float(np.polyfit([r['backgroundLuma'] for r in rows],R,1)[0])}
def bins(rows,n=4):
 if len(rows)<20:return []
 L=np.array([r['backgroundLuma'] for r in rows]);q=np.quantile(L,np.linspace(0,1,n+1));o=[]
 for i in range(n):
  x=[r for r,l in zip(rows,L) if l>=q[i] and (l<=q[i+1] if i==n-1 else l<q[i+1])]
  if len(x)>=8:o.append({'lo':float(q[i]),'hi':float(q[i+1]),'n':len(x),'transitionMedian':float(np.median([r['edgeTransitionMag'] for r in x])),'srgb':fit(x),'linear':fit(x,True)})
 return o

def teemetric(im,c,bh):
 C=c.get('center',{});x=float(C.get('xPx',c.get('xPx',0)));y=float(C.get('yPx',c.get('yPx',0)));A=max(float(c.get('widthPx',c.get('majorPx',0))),float(c.get('heightPx',c.get('minorPx',0))));B=min(float(c.get('widthPx',c.get('majorPx',0))),float(c.get('heightPx',c.get('minorPx',0))));t=math.radians(float(c.get('orientationDeg',0)));u=np.array([math.cos(t),math.sin(t)]);n=np.array([-u[1],u[0]])
 bg=[];br=[];th=[]
 for outward,tan,half,L in [(n,u,B/2,A),(-n,u,B/2,A),(u,n,A/2,B),(-u,n,A/2,B)]:
  ss=np.linspace(-.12*B,.38*B,max(12,int(B)));prof=[]
  for s in ss:
   p=np.array([x,y])+outward*(half-s);prof.append(np.mean([bilinear(im,*(p+tan*z)) for z in np.linspace(-.25*L,.25*L,7)],0))
  prof=np.array(prof);g=np.abs(np.gradient(luma(prof),ss));ix=np.where((ss>=1)&(ss<=.35*B))[0];tt=float(ss[ix[np.argmax(g[ix])]]) if len(ix) else .1*B;th.append(max(.5,tt));bg.append(prof[np.argmin(abs(ss+.06*B))]);br.append(prof[np.argmin(abs(ss-.5*max(.5,tt)))])
 imaj=max(1,A-th[2]-th[3]);imin=max(1,B-th[0]-th[1]);bg=np.mean(bg,0);br=np.mean(br,0);inn=bilinear(im,x,y);return {'outerMajorPx':A,'outerMinorPx':B,'innerMajorPx':imaj,'innerMinorPx':imin,'borderThicknessPx':float(np.median(th)),'borderInnerAreaRatio':float((A*B-imaj*imin)/(imaj*imin)),'backgroundLuma':float(luma(bg)),'borderDeltaLuma':float(luma(br)-luma(bg)),'innerDeltaLuma':float(luma(inn)-luma(bg)),'outerMajorOverBadgeH':A/bh,'outerMinorOverBadgeH':B/bh}
def agg(R):
 if not R:return {'n':0}
 keys=[k for k in R[0] if isinstance(R[0][k],(int,float))];return {'n':len(R),**{k:{'median':float(np.median([r[k] for r in R])),'p25':float(np.quantile([r[k] for r in R],.25)),'p75':float(np.quantile([r[k] for r in R],.75))} for k in keys}}

def findfiles(d):
 I=[p for p in d.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'} and not p.name.startswith('.')];A=[p for p in d.iterdir() if p.name.endswith('.annotation.json')];return I[0],A[0]
