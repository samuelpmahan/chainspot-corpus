def prepare(a):
 out=mkdir(Path(a.out));C=Path(a.crops);T=Path(a.templates);D=Path(a.dev);raw=Path(a.fountain_raw)/'FountainHills-full.PNG'
 if sha(raw)!=EXPECTED:raise RuntimeError('Fountain full LFS sha mismatch')
 P,M=prototypes(T);F={};assign={}
 for s in FOUNTAIN:
  p=C/f'{s}.crop.png'
  if not p.exists():continue
  im=rgb(p);bs=badges(im);L=labels20(im,bs,P);F[s]={**bsum(bs),'widthPx':im.shape[1],'heightPx':im.shape[0],'labels':[{'label':r['label'],'score':r['glyphScore'],'margin':r['margin'],'independent':r['bestIndependentLabel'],'xPx':r['cx'],'yPx':r['cy']} for r in L]};assign[s]=(im,L)
 E=mkdir(out/'experimental-number-templates');proof={}
 im,L=assign['FountainHills-full']
 for n in (19,20):
  r=[z for z in L if z['label']==n][0];Image.fromarray(extract(im,r,M)).save(E/f'hole-{n:02d}.png');seen=[]
  for s,(ii,ll) in assign.items():
   z=[x for x in ll if x['label']==n]
   if z:seen.append({'capture':s,'score':z[0]['glyphScore'],'margin':z[0]['margin'],'independent':z[0]['bestIndependentLabel'],'highConfidence':bool(z[0]['bestIndependentLabel']==n and z[0]['glyphScore']>=.35 and z[0]['margin']>=.04)})
  proof[str(n)]={'fullScore':r['glyphScore'],'fullMargin':r['margin'],'digitCompositionFromExistingTemplates':str(n),'sightings':seen}
 manifest={'schemaVersion':'fountain-20-experimental-v1','production':False,'canonicalBadge':{'widthPx':30,'heightPx':23},'sourceSha256':sha(raw),'assets':['hole-19.png','hole-20.png'],'proof':proof};(E/'manifest.experimental.json').write_text(json.dumps(manifest,indent=2)+'\n')
 ctr={};tmp=mkdir(out/'control-crops')
 for name,top in CONTROLS.items():
  ip,ap=findfiles(D/name);full=rgb(ip);an=json.loads(ap.read_text());w=an['sourceImage']['widthPx'];h=an['sourceImage']['heightPx'];ii=full[top:top+h,:w];p=tmp/f'{name}.png';Image.fromarray(ii).save(p);z=bsum(badges(ii));z.update(crop=str(p),annotation=str(ap),meanLuma=float(luma(ii).mean()),corridorWidthPx=float(np.median([x['corridorWidthPx'] for x in an['holes']])));ctr[name]=z
 R={'sourceSha256':sha(raw),'fountain':F,'controls':ctr,'proof19_20':proof};(out/'prepare.json').write_text(json.dumps(R,indent=2)+'\n');print(json.dumps(R))

def analyze(a):
 out=Path(a.out);C=Path(a.crops);D=Path(a.dev);prep=json.loads((out/'prepare.json').read_text());im=rgb(C/'FountainHills-full.crop.png');bh=prep['fountain']['FountainHills-full']['medianHeightPx'];P,_=prototypes(Path(a.templates));L=labels20(im,badges(im),P);BL={x['label']:x for x in L};BJ=json.loads(Path(a.baskets_json).read_text());TJ=json.loads(Path(a.tees_json).read_text());CJ=json.loads(Path(a.course_json).read_text());DR=Path(a.detector_root)
 scale=[];photo=[];widths=[];teerows={}
 for name,z in prep['controls'].items():
  b=json.loads((DR/name/'baskets.json').read_text());t=json.loads((DR/name/'fused.json').read_text());bc=b['candidates'];tc=t['candidates'];scale.append({'course':name,'badgeW':z['medianWidthPx'],'badgeH':z['medianHeightPx'],'basketW':float(np.median([x['widthPx'] for x in bc])),'basketH':float(np.median([x['heightPx'] for x in bc])),'teeMajor':float(np.median([max(x['widthPx'],x['heightPx']) for x in tc])) if tc else None,'teeMinor':float(np.median([min(x['widthPx'],x['heightPx']) for x in tc])) if tc else None,'corridorW':z['corridorWidthPx']});ii=rgb(Path(z['crop']));S,BW,BO,sc=field(ii,z['medianHeightPx']);an=json.loads(Path(z['annotation']).read_text());w=[]
  for h in an['holes']:
   q=[(h['tee']['xPx'],h['tee']['yPx'])]+[(x['xPx'],x['yPx']) for x in h.get('corridorBends',[])]+[(h['basket']['xPx'],h['basket']['yPx'])];pp=samplepoly(q);pp=pp[3:-3] if len(pp)>8 else pp;photo+=edges(ii,pp,S,BW,BO,sc,name,h['number']);w+=list(fsamp(BW,pp,sc))
  widths.append({'course':name,'bestWidthPx':float(np.median([x for x in w if x>0])),'bestWidthOverBadgeH':float(np.median([x for x in w if x>0])/z['medianHeightPx']),'truthCorridorOverBadgeH':z['corridorWidthPx']/z['medianHeightPx']});teerows[name]=[teemetric(ii,x,z['medianHeightPx']) for x in tc]
 bc=BJ['candidates'];tc=TJ['candidates'];scale.append({'course':'FountainHills','badgeW':prep['fountain']['FountainHills-full']['medianWidthPx'],'badgeH':bh,'basketW':float(np.median([x['widthPx'] for x in bc])) if bc else None,'basketH':float(np.median([x['heightPx'] for x in bc])) if bc else None,'teeMajor':float(np.median([max(x['widthPx'],x['heightPx']) for x in tc])) if tc else None,'teeMinor':float(np.median([min(x['widthPx'],x['heightPx']) for x in tc])) if tc else None,'corridorW':None})
 S,BW,BO,sc=field(im,bh);Cp=S.copy();rad=.65*float(np.median([max(x['widthPx'],x['heightPx']) for x in bc])) if bc else 32;yy,xx=np.ogrid[:S.shape[0],:S.shape[1]]
 for b in bc:
  c=b['center'];m=(xx-c['xPx']/sc)**2+(yy-c['yPx']/sc)**2<=(rad/sc)**2;Cp[m]=np.minimum(Cp[m],.55)
 routes=[]
 for h in CJ.get('grammar',{}).get('holes',[]):
  n=h.get('holeNumber');t=h.get('tee');g=h.get('basket')
  if not isinstance(n,int) or n not in BL or not t or not g:continue
  def xy(x):return (float(x.get('xPx',x.get('center',{}).get('xPx'))),float(x.get('yPx',x.get('center',{}).get('yPx'))))
  try:T=xy(t);G=xy(g)
  except:continue
  B=(BL[n]['cx'],BL[n]['cy']);p=route(cost(Cp),T,B,G,sc);sv=fsamp(Cp,p,sc);wv=fsamp(BW,p,sc);sl=edges(im,p[::max(1,len(p)//100)],Cp,BW,BO,sc,'FountainHills',n);photo+=sl;dev=[];v=p[-1]-p[0];vv=v@v
  if vv:tt=np.clip(((p-p[0])@v)/vv,0,1);q=p[0]+tt[:,None]*v;dev=np.linalg.norm(p-q,axis=1)
  routes.append({'hole':n,'status':h.get('status'),'medianSupport':float(np.median(sv)),'p10Support':float(np.quantile(sv,.1)),'bestWidthPx':float(np.median(wv[wv>0])) if np.any(wv>0) else None,'bestWidthOverBadgeH':float(np.median(wv[wv>0])/bh) if np.any(wv>0) else None,'backgroundLuma':float(np.median([x['backgroundLuma'] for x in sl])) if sl else None,'maxChordDeviationPx':float(max(dev)) if len(dev) else 0,'path':p.tolist()})
 if routes:widths.append({'course':'FountainHills','bestWidthPx':float(np.median([r['bestWidthPx'] for r in routes if r['bestWidthPx']])),'bestWidthOverBadgeH':float(np.median([r['bestWidthOverBadgeH'] for r in routes if r['bestWidthOverBadgeH']])),'truthCorridorOverBadgeH':None})
 teerows['FountainHills']=[teemetric(im,{'xPx':x['native']['xPx'],'yPx':x['native']['yPx'],'widthPx':x['majorPx'],'heightPx':x['minorPx'],'orientationDeg':x['orientationDeg']},bh) for x in CJ.get('teeStages',{}).get('assigned',[])];BY={}
 for r in photo:BY.setdefault(r['course'],[]).append(r)
 fits={k:{'srgb':fit(v),'linear':fit(v,True),'brightnessBins':bins(v)} for k,v in BY.items()};ctrl=[x for x in photo if x['course']!='FountainHills'];fits['CONTROL_COMBINED']={'srgb':fit(ctrl),'linear':fit(ctrl,True),'brightnessBins':bins(ctrl,5)}
 Fm=fits.get('FountainHills',{});cm=fits['CONTROL_COMBINED']['srgb'];A=cm.get('alpha',.5);F=np.array(cm.get('overlayRgb',[255]*3));road=[]
 for r in BY.get('FountainHills',[]):
  res=float(np.linalg.norm(A*F+(1-A)*np.array(r['B'])-np.array(r['O']))/math.sqrt(3));r['controlRendererResidual']=res
  if r['support']>=.7 and res>=35:road.append(r)
 road=sorted(road,key=lambda x:(-x['support'],-x['controlRendererResidual']))[:24];tee={k:agg(v) for k,v in teerows.items()};reps=[]
 for key,rev in [('backgroundLuma',True),('maxChordDeviationPx',False),('maxChordDeviationPx',True)]:
  q=[r for r in routes if r.get(key) is not None]
  if q:
   n=sorted(q,key=lambda x:x[key],reverse=rev)[0]['hole'];reps+=[] if n in reps else [n]
 if road:
  n=max({h:sum(1 for x in road if x['hole']==h) for h in set(x['hole'] for x in road)},key=lambda h:sum(1 for x in road if x['hole']==h));reps+=[] if n in reps else [n]
 art=mkdir(out/'artifacts');ov=Image.fromarray(im);d=ImageDraw.Draw(ov)
 for r in routes:
  if r['hole'] in reps:d.line([tuple(x) for x in r['path']],fill=(255,70,30),width=4)
 ov.save(art/'fountain-middleout-representative.png')
 R={'provenance':{'corpus':'7a1fdac7348f1d6f4339c1101ccb36231c3431da','current':'fd3ed4897ab4f5e6e6ba837b11a78f4c8ee20a34','middleout':'34538e623c3f477ad3fcd6ac3d01642a0695bca0','sourceSha':prep['sourceSha256']},'cropManifest':json.loads((C/'crop-manifest.json').read_text()),'experimental19_20':json.loads((out/'experimental-number-templates/manifest.experimental.json').read_text()),'scale':scale,'ribbonWidths':widths,'fits':fits,'tee':tee,'teeStageCounts':TJ.get('stageCounts'),'routes':[{k:v for k,v in r.items() if k!='path'} for r in routes],'representativeHoles':reps,'roadCases':road,'meanLuma':{'FountainHills':float(luma(im).mean()),**{k:v['meanLuma'] for k,v in prep['controls'].items()}}};(out/'results.json').write_text(json.dumps(R,indent=2)+'\n')
 with (out/'scale-table.tsv').open('w') as f:w=csv.DictWriter(f,fieldnames=scale[0].keys(),delimiter='\t');w.writeheader();w.writerows(scale)
 with (out/'ribbon-widths.tsv').open('w') as f:w=csv.DictWriter(f,fieldnames=widths[0].keys(),delimiter='\t');w.writeheader();w.writerows(widths)
 fr=next(x for x in scale if x['course']=='FountainHills');fw=next((x for x in widths if x['course']=='FountainHills'),{});cf=fits['CONTROL_COMBINED'];ff=fits.get('FountainHills',{});best='sRGB' if ff.get('srgb',{}).get('rmseSrgb',1e9)<=ff.get('linear',{}).get('rmseSrgb',1e9) else 'linear-light';report=f'''# Fountain Hills renderer / geometry study\n\n## Provenance\n- Corpus base `7a1fdac7348f1d6f4339c1101ccb36231c3431da`; current detector `prestaging/demo` @ `fd3ed4897ab4f5e6e6ba837b11a78f4c8ee20a34`; MiddleOut `34538e623c3f477ad3fcd6ac3d01642a0695bca0`.\n- Full Fountain source SHA-256 `{prep['sourceSha256']}` verified after LFS materialization. Exact crop is in `cropManifest` in `results.json`. No production ChainSpot CV source changed.\n\n## 20-hole labeling\n- Full physical badges: {prep['fountain']['FountainHills-full']['count']} with cap 32. Experimental 19/20 proof: `{json.dumps(R['experimental19_20']['proof'])}`. Assets are research-only; production remains 1..18.\n\n## Scale\n- Fountain badge {fr['badgeW']}×{fr['badgeH']} px. Controls: {', '.join(f"{x['course']} {x['badgeW']}×{x['badgeH']}" for x in scale if x['course']!='FountainHills')}.\n- Fountain inferred ribbon best-width/badge-height: {fw.get('bestWidthOverBadgeH')}; see `ribbon-widths.tsv` for controls and annotated width ratios.\n- Basket and tee candidate dimensions are in `scale-table.tsv`; this separates screen-fixed icon families from map-zoom-dependent geometry.\n\n## Compositing / brightness\n- Control sRGB fit: `{json.dumps(cf['srgb'])}`. Fountain sRGB: `{json.dumps(ff.get('srgb'))}`. Fountain linear-light: `{json.dumps(ff.get('linear'))}`. Lower sRGB reconstruction RMSE on selected slices: **{best}**.\n- `brightnessBins` in `results.json` separately reports paired-edge transition magnitude vs background luminance, so the brightness hypothesis does not depend on believing the alpha fit.\n\n## Tee border → inner\n- Current Fountain fused stage counts: `{json.dumps(TJ.get('stageCounts'))}`.\n- Tee outer/inner, inferred border thickness, border/inner area ratio, and border/inner response relative to local background are under `tee` in `results.json`. This is the measurement to prefer over absolute-white assumptions.\n\n## MiddleOut / roads\n- Routed {len(routes)} holes using current tee/basket hypotheses plus experimental badge identity; MiddleOut did **not** assign endpoints. Representative holes: {reps}.\n- {len(road)} high-support samples also have >=35 code-value RMSE against the control renderer transition model. These are the strongest parallel-edge impostor/road-risk cases: paired-edge geometry survives brightness, but does not know why the edges exist.\n- Representative route overlay: `artifacts/fountain-middleout-representative.png`.\n\n## Promotion\nEvidence is staged on this research branch first. The original `validation/FountainHills/clean` remains untouched; promotion to `dev` should be a separate provenance-preserving commit after these measurements are reviewed.\n''';(out/'REPORT.md').write_text(report);print(json.dumps({'routes':len(routes),'roadCases':len(road),'representative':reps,'report':str(out/'REPORT.md')}))

def main():
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);x=s.add_parser('prepare');x.add_argument('--fountain-raw',required=True);x.add_argument('--crops',required=True);x.add_argument('--templates',required=True);x.add_argument('--dev',required=True);x.add_argument('--out',required=True);x=s.add_parser('analyze');x.add_argument('--crops',required=True);x.add_argument('--templates',required=True);x.add_argument('--dev',required=True);x.add_argument('--out',required=True);x.add_argument('--baskets-json',required=True);x.add_argument('--tees-json',required=True);x.add_argument('--course-json',required=True);x.add_argument('--detector-root',required=True);a=p.parse_args();prepare(a) if a.cmd=='prepare' else analyze(a)
if __name__=='__main__':main()
