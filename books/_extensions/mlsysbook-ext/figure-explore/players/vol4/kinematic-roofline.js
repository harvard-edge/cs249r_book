/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-01-kinematic-roofline"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v4-01-kinematic-roofline");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"Why does braking overtake delay travel above the 0.53 m/s crossover speed?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 add('path',{d:`M${(vb.x+W*.08).toFixed(1)},${(vb.y+H*.08).toFixed(1)}h${(W*.84).toFixed(1)}v${(H*.84).toFixed(1)}h-${(W*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''});
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const phoneReadout=document.createElement('p');phoneReadout.className='mlsys-exp-readout roofline-phone';
 phoneReadout.setAttribute('data-mlsys-keep','');
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const tau=0.1336, a=2.0, clearMm=1100;
 const crossover=2*a*tau;
 const ceiling=Math.sqrt((a*tau)**2+2*a*clearMm/1000)-a*tau;
 const speeds=[0.30,crossover,0.75,1.50,ceiling];
 const delayMm=v=>v*tau*1000;
 const brakingMm=v=>v*v/(2*a)*1000;
 const steps=[{"label": "Delay travel dominates at 0.30 m/s", "description": "At low speed v = 0.30 m/s, linear travel during the 133.6 ms pre-brake subtotal is 40.1 mm while quadratic braking at 2.0 m/s² is only 22.5 mm (62.6 mm elementary stop)."}, {"label": "Cross equal terms at v* = 0.53 m/s", "description": "At the crossover speed v* = 2 a brake τ delay ≈ 0.53 m/s, delay travel (71.4 mm) and braking travel (71.4 mm) contribute equally for a 142.8 mm elementary stop."}, {"label": "Inspect half-speed scaling at 0.75 m/s", "description": "At half the drive limit (v = 0.75 m/s), delay travel reaches 100.2 mm while braking grows quadratically to 140.6 mm, yielding a 240.8 mm elementary stop."}, {"label": "Evaluate the 1.5 m/s drive limit", "description": "Doubling speed from 0.75 to the 1.5 m/s drive limit doubles delay travel to 200.4 mm (including 33.0 mm for the 22.0 ms backbone) but quadruples braking to 562.5 mm. The elementary stop totals 762.9 mm, leaving 337.1 mm of the 1.10 m clear distance unallocated."}, {"label": "Reach the 1.10 m elementary ceiling", "description": `At v = ${ceiling.toFixed(3)} m/s, above the 1.5 m/s drive limit, delay travel (${delayMm(ceiling).toFixed(1)} mm) plus braking travel (${brakingMm(ceiling).toFixed(1)} mm) equals the ${clearMm.toLocaleString("en-US")} mm clear distance. Nothing remains for dispatch-to-admission travel, localization uncertainty, the protective margin, tracking error, or the longer stop of jerk-limited braking.`}];

 // Verified PNG axes (3659 x 2460): x in [0, 2.0] -> [427, 3519], y in [0, 1600] -> [2133, 93]
 const X=v=>427+(3519-427)*(v/2.0),Y=mm=>2133-(2133-93)*(mm/1600.0);
 // The reviewed PNG includes its lettering. Mask only the affected areas on the Explore copy.
 const layer=cls=>add('g',{class:cls,'font-family':'Arial, sans-serif'});
 const label=(g,x,y,size,text,attrs={})=>{
  const t=mk('text',{x,y,'font-size':size,fill:'#333','text-anchor':'middle',...attrs},text);
  g.append(t);
  return t;
 };
 const cover=(g,x,y,width,height)=>g.append(mk('rect',{x,y,width,height,fill:'#fff'}));
 const wide=layer('roofline-wide');
 cover(wide,476,621,742,66);
 const clearance='clear distance '+(clearMm/1000).toFixed(2)+' m';
 label(wide,X(1.25),Y(clearMm+30)-14,76,clearance,{fill:'#cb202d',stroke:'#fff','stroke-width':16,'paint-order':'stroke'});

 // The old leader grazes the delay curve. Restore its short covered section.
 const crossing=layer('roofline-crossing');
 const cx=X(crossover),cy=Y(delayMm(crossover));
 crossing.append(mk('path',{d:'M1285 2032 L1540 2005 L1540 2024 H1920 V2112 H1285 Z',fill:'#fff'}));
 crossing.append(mk('line',{x1:cx,y1:cy,x2:X(.75),y2:Y(delayMm(.75)),stroke:'#78492a','stroke-width':15}));
 crossing.append(mk('circle',{cx,cy,r:25,fill:'#fff',stroke:'#333','stroke-width':11}));
 // Leave a gap where the diagonal leader passes the total curve.
 crossing.append(mk('path',{d:`M${cx-390} ${cy-390} l305 305 m32 32 l26 26`,stroke:'#333','stroke-width':7}));
 label(crossing,1010,1610,76,`v* = ${crossover.toFixed(2)} m/s`);

 // Give the enlarged phone ticks and axis titles room outside the same plot.
 const scene=mk('g',{class:'roofline-scene'});
 scene.append(svg.querySelector('image'),overlay);
 svg.append(scene);
 const phone=layer('roofline-phone');
 cover(phone,0,0,393,H);
 cover(phone,0,2168,W,H-2168);
 for(let i=0;i<=4;i++){
  label(phone,X(i/2),2310,148,(i/2).toFixed(1));
  label(phone,368,Y(i*400)+49,140,String(i*400),{'text-anchor':'end'});
 }
 label(phone,X(1),2510,158,'Initial speed, v (m/s)');
 label(phone,0,0,158,'Distance (mm)',{transform:'translate(-78 1113) rotate(-90)'});
 cover(phone,460,270,1300,420);
 const legend=[
  ['#78492a','travel during the delay, v τ','delay',''],
  ['#006395','braking travel, v²/(2a','brake',')'],
  ['#333','elementary stop, d','stop','']
 ];
 legend.forEach(([stroke,name,sub,end],i)=>{
  const y=218+i*140;
  phone.append(mk('line',{x1:490,x2:660,y1:y-43,y2:y-43,stroke,'stroke-width':20}));
  const t=label(phone,710,y,134,name,{'text-anchor':'start'});
  t.append(mk('tspan',{dy:23,'font-size':104},sub),mk('tspan',{dy:-23},end));
 });
 label(phone,X(1.25),Y(clearMm)-42,144,clearance,{fill:'#cb202d'});
 cover(phone,1750,863,1020,101);
 label(phone,1680,926,142,`drive limit ${speeds[3]} m/s: ${(delayMm(speeds[3])+brakingMm(speeds[3])).toFixed(1)} mm`);
 const vLine=add('line',{y2:2133,stroke:'#007A87','stroke-width':10,'stroke-dasharray':'24 16','data-motion-object':'true'});
 const delayBar=add('line',{stroke:'#B87333','stroke-width':24,'stroke-linecap':'butt'});
 const brakeBar=add('line',{stroke:'#007A87','stroke-width':24,'stroke-linecap':'butt'});
 const dotDelay=add('circle',{r:26,fill:'#B87333',stroke:'#fff','stroke-width':7,'data-motion-object':'true'});
 const dotBrake=add('circle',{r:26,fill:'#007A87',stroke:'#fff','stroke-width':7,'data-motion-object':'true'});
 const dotTotal=add('circle',{r:32,fill:'#1A4D3E',stroke:'#fff','stroke-width':8,'data-motion-object':'true'});
 const callout=add('text',{class:'roofline-wide',y:220,'text-anchor':'middle','font-size':68,'font-weight':'700',fill:'#1A4D3E',stroke:'#fff','stroke-width':18,'paint-order':'stroke'},'');
 function paint(from,to,p){
  const v=lerp(speeds[from],speeds[to],p),idx=p<1?from:to;
  const dDelay=delayMm(v),dBrake=brakingMm(v),dTot=dDelay+dBrake,spare=clearMm-dTot;
  const x=X(v);
  crossing.classList.toggle('roofline-shift',v>crossover && x<1920+32);
  vLine.setAttribute('x1',x);vLine.setAttribute('x2',x);vLine.setAttribute('y1',Y(dTot));
  delayBar.setAttribute('x1',x+26);delayBar.setAttribute('x2',x+26);delayBar.setAttribute('y1',Y(0));delayBar.setAttribute('y2',Y(dDelay));
  brakeBar.setAttribute('x1',x+26);brakeBar.setAttribute('x2',x+26);brakeBar.setAttribute('y1',Y(dDelay));brakeBar.setAttribute('y2',Y(dTot));
  dotDelay.setAttribute('cx',x);dotDelay.setAttribute('cy',Y(dDelay));
  dotBrake.setAttribute('cx',x);dotBrake.setAttribute('cy',Y(dBrake));
  dotTotal.setAttribute('cx',x);dotTotal.setAttribute('cy',Y(dTot));
  dotTotal.setAttribute('fill',spare<=0.05?'#A51C30':'#1A4D3E');
  callout.style.setProperty('fill',spare<=0.05?'#A51C30':'#1A4D3E','important');
  const speed=v.toFixed(spare<=0.05?3:2);
  callout.textContent=`v = ${speed} m/s · elementary stop ${dTot.toFixed(1)} mm (${spare>0.05?spare.toFixed(1)+' mm unallocated':'at elementary limit'})`;
  phoneReadout.textContent=callout.textContent.replace(/ (m\/s|mm)\b/g,'\u00a0$1');
  phoneReadout.style.borderLeftColor=spare<=0.05?'#A51C30':'#1A4D3E';
  // The text length reads as zero while the panel is hidden, so estimate it from the character count.
  const half = (callout.getComputedTextLength() || 35 * callout.textContent.length) / 2 + 30;
  callout.setAttribute('x', Math.min(X(2) - half, Math.max(X(0) + half, x)));
  readout.textContent=`Speed v = ${speed} m/s · delay travel v·τ = ${dDelay.toFixed(1)} mm + braking v²/(2a) = ${dBrake.toFixed(1)} mm = ${dTot.toFixed(1)} mm vs. 1,100.0 mm (1.10 m) clear distance`;
  root.dataset.values=JSON.stringify({step:idx,speed_mps:+v.toFixed(4),delay_mm:+dDelay.toFixed(1),brake_mm:+dBrake.toFixed(1),total_mm:+dTot.toFixed(1)});
 }

 // The shared player writes plain text for both narration and speech. Typeset
 // the visible copy after it commits the step, leaving the spoken words intact.
 function typeset(node){
  if(!node || node.querySelector('sub'))return;
  const parts=node.textContent.replace('2 a brake','2a brake').split(/ (brake|delay|clear|stop)\b(?= [≈=τ]|\()/);
  if(parts.length===1)return;
  node.replaceChildren(...parts.map((part,i)=>{
   if(i%2===0)return part;
   const sub=document.createElement('sub');
   sub.textContent=part;
   return sub;
  }));
 }
 invariant.textContent='Elementary roofline: d stop(v) = v·(0.1336 s) + v²/(4.0 m/s²) · crossover v* ≈ 0.53 m/s · 1 ms extra delay at 1.5 m/s costs 1.5 mm.';
 typeset(invariant);
 return window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"Why does braking overtake delay travel above the 0.53 m/s crossover speed?",
  intro:"Sweep speed past the 0.53 m/s crossover and the 1.5 m/s drive limit to see when the elementary stopping distance reaches the 1.10 m clearance.",
  scope:`mlsysim Scenarios.WarehouseAisleStopAtDriveLimit (new-explore-batch.calc.py): pre-brake subtotal τ delay = 133.6 ms, with dispatch-to-admission charged separately, deceleration a brake = 2.0 m/s\u00b2, clear distance D clear = 1.10 m (1,100 mm), crossover v* ≈ 0.53 m/s, drive limit 1.5 m/s (762.9 mm), and elementary ceiling ${ceiling.toFixed(3)} m/s.`,
  steps,
  render(i,{stage,details,assumptions}){
   if(!canvas.isConnected)stage.append(phoneReadout,canvas);
   if(details&&!readout.isConnected)details.append(readout,invariant);
   typeset(assumptions?.querySelector('.mlsys-original-scope'));
   if(i===1)queueMicrotask(()=>typeset(root.querySelector('.mlsys-original-narration p')));
   root.dataset.sceneStep=String(i);paint(i,i,1);
  },
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
};})();
