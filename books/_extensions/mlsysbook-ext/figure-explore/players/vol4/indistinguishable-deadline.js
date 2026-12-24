/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-18-indistinguishable-deadline"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v4-18-indistinguishable-deadline");
 const question="Why does a late difference between the sensor histories fail to save a high-speed approach on hidden film?";
 svg.setAttribute('role','img');svg.setAttribute('aria-label',question);
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 const focus=add('path',{fill:'none',stroke:'none','data-mlsys-focus':''});
 const whole=[vb.x,vb.y,W,H],phone=window.matchMedia('(max-width: 540px)');
 function frame(){
  // The two braking panels end just above the divider at y=255.
  const [x,y,w,h]=phone.matches&&root.dataset.sceneStep==='4'?[18,6,650,248]:whole;
  svg.setAttribute('viewBox',[x,y,w,h].join(' '));
  focus.setAttribute('d',`M${(x+w*.08).toFixed(1)},${(y+h*.08).toFixed(1)}h${(w*.84).toFixed(1)}v${(h*.84).toFixed(1)}h-${(w*.84).toFixed(1)}z`);
 }
 const lerp=(a,b,t)=>a+(b-a)*t;
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 // SI inputs from the WarehouseFinishedStopAtAisleSpeed, OilFilm and Restricted scenarios.
 const model={
  "clearance": 1.1,
  "delay": 0.1336,
  "allowance": 0.19,
  "jerk": 7.111111111111111,
  "aisleSpeed": 1.3,
  "restrictedSpeed": 1.0,
  "dryDecel": 2.0,
  "filmDecel": 0.4903325,
  "controlledDecel": 1.1767979999999998
};
 // All four comparisons have an acceleration plateau in the chapter's jerk-limited stop.
 function requiredClearance(speed,deceleration){
  const brake=speed*speed/(2*deceleration)+speed*deceleration/(2*model.jerk);
  return speed*model.delay+brake+model.allowance;
 }
 const dry=requiredClearance(model.aisleSpeed,model.dryDecel);
 const film=requiredClearance(model.aisleSpeed,model.filmDecel);
 const slowerFilm=requiredClearance(model.restrictedSpeed,model.filmDecel);
 const controlled=requiredClearance(model.restrictedSpeed,model.controlledDecel);
 const metres=value=>`${value.toFixed(3)} m`;
 const available=`${model.clearance.toFixed(2)} m`;
 const steps=[
  {label:'Approach with matching observations',description:'The two machines approach at the same speed. The dashed patch in panel b marks the film. In this example, the cameras and lidar report identical observations on both floors through the action deadline.'},
  {label:'Reach the action deadline',description:'A floor-specific response would have to begin now. The sensor histories still coincide.'},
  {label:'Brake with the same command',description:'Both machines are now braking under the same command, issued by the action deadline. The floor determines how much deceleration that command can produce.'},
  {label:'Observe the late separation',description:`The film trace diverges after the action deadline. At ${model.aisleSpeed.toFixed(2)} m/s the known components require ${metres(dry)} of clearance on dry concrete and ${metres(film)} on film, against ${available} available.`},
  {label:'Distinguish the controlled-floor case',description:`The paths show braking from ${model.aisleSpeed.toFixed(2)} m/s. At ${model.restrictedSpeed.toFixed(2)} m/s, hidden film still requires ${metres(slowerFilm)} of clearance, more than the ${available} available. Withhold this mode on the unresolved route. At ${model.restrictedSpeed.toFixed(2)} m/s, a separate inspected route with a maintained friction floor requires ${metres(controlled)} under the same partial timing model. Operation still needs qualified dispatch-to-admission timing and stopping reserve.`}
 ];

 const scanLine=add('line',{x1:140,x2:140,y1:296,y2:430,stroke:'#007A87','stroke-width':2.5,'stroke-dasharray':'5 3','data-motion-object':'true'});
 // Each machine body immediately precedes its wheels in the artwork.
 const [dryY,oilY]=Array.from(svg.querySelectorAll('rect:has(+ circle)'),body=>body.y.baseVal.value+body.height.baseVal.value/2);
 const dryCar=add('circle',{cx:95,cy:dryY,r:8,fill:'#1A4D3E',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const oilCar=add('circle',{cx:435,cy:oilY,r:8,fill:'#A51C30',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const badgeDry=add('text',{x:175,y:44,'text-anchor':'middle','font-size':10.5,'font-weight':'700',fill:'#1A4D3E',stroke:'#fff','stroke-width':3.2,'paint-order':'stroke'},'');
 const badgeOil=add('text',{x:515,y:44,'text-anchor':'middle','font-size':10.5,'font-weight':'700',fill:'#A51C30',stroke:'#fff','stroke-width':3.2,'paint-order':'stroke'},'');
 const comparison=add('text',{x:340,y:247,'text-anchor':'middle','font-size':14,'font-weight':'700',fill:'#1A202C','data-mlsys-keep':''},'');
 const scanXs=[220,435,485,575,575];
 const dryXs=[115,175,210,250,250];
 // The two panels share an approach through the instant of the brake command.
 const panelOffset=340;
 const oilXs=[...dryXs.slice(0,3).map(x=>x+panelOffset),635,635];
 const readouts=[
  `Approach at ${model.aisleSpeed.toFixed(2)} m/s · dry and film observations match.`,
  'Action deadline reached · the available histories still support both floors.',
  'Common brake command · traction remains unknown at the decision.',
  `Known-component clearance: dry ${metres(dry)} · film ${metres(film)} · available ${available}.`,
  `At ${model.restrictedSpeed.toFixed(2)} m/s: unresolved film ${metres(slowerFilm)} · separately controlled floor ${metres(controlled)} before dispatch-to-admission and reserve.`
 ];
 function paint(from,to,p){
  const idx=p<1?from:to;
  const sx=lerp(scanXs[from],scanXs[to],p),dx=lerp(dryXs[from],dryXs[to],p),ox=lerp(oilXs[from],oilXs[to],p);
  scanLine.setAttribute('x1',sx);scanLine.setAttribute('x2',sx);
  // Clear the label at y=412 while still crossing the later film trace at y=400.
  scanLine.setAttribute('y2',sx<360?397:430);
  scanLine.setAttribute('stroke',idx>=3?'#A51C30':'#007A87');
  dryCar.setAttribute('cx',dx);oilCar.setAttribute('cx',ox);
  // The outcome labels end at y=232. Reserve the row below for one comparison.
  for(const badge of [badgeDry,badgeOil]){
   badge.setAttribute('y',idx===3?247:idx===4?68:44);
   badge.setAttribute('font-size',idx===4?14:10.5);
   badge.setAttribute('x',(badge===badgeDry?175:515)-(idx===4?30:0));
  }
  badgeDry.textContent=idx===3?`dry at ${model.aisleSpeed.toFixed(2)} m/s: ${metres(dry)} required`:`${model.aisleSpeed.toFixed(2)} m/s`;
  badgeOil.textContent=idx===3?`film at ${model.aisleSpeed.toFixed(2)} m/s: exceeds clearance`:`${model.aisleSpeed.toFixed(2)} m/s · hidden film`;
  comparison.textContent=idx===4?`At ${model.restrictedSpeed.toFixed(2)} m/s: hidden film ${metres(slowerFilm)}, inspected floor ${metres(controlled)}, available ${available}`:'';
  readout.textContent=readouts[idx];
  invariant.textContent='Permission requires an action qualified for every floor consistent with the observations at the deadline. The two illustrated histories belong to this observation policy.';
  root.dataset.values=JSON.stringify({step:idx,d_dry_m:dry,d_oil_m:film,d_restricted_m:controlled,d_slower_film_m:slowerFilm,d_clear_m:model.clearance});
 }

 const controller=window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:question,
  intro:'Advance two matching observation histories through the action deadline, then check whether a slower approach can qualify the route.',
  scope:`The chapter’s jerk-limited stop adds delay travel and fixed positional allowances. These are known-component clearance requirements; dispatch-to-admission timing and operating reserve still need qualification. The drawing shows the ${model.aisleSpeed.toFixed(2)} m/s pair throughout. The ${model.restrictedSpeed.toFixed(2)} m/s inspected-floor example assumes an independently maintained friction floor.`,
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);frame();paint(i,i,1);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
 phone.addEventListener('change',frame);
 const destroy=controller.destroy;
 controller.destroy=()=>{phone.removeEventListener('change',frame);destroy();};
 return controller;
};})();
