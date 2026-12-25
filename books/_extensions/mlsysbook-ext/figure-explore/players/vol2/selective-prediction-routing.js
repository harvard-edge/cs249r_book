/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v2-selective-prediction-routing"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v2-selective-prediction-routing");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"How does raising threshold \u03c4 trade accepted risk against fallback load?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 // Both phone frames look into the same drawing, including its live overlays.
 const whole=svg.getAttribute('viewBox'),narrow=window.matchMedia('(max-width: 540px)');
 const drawing=mk('g',{id:context.outer.id+'-routing-drawing'});
 drawing.append(...svg.children);
 const inset=mk('svg',{x:302,y:330,width:398,height:170,viewBox:'4 192 328 140',overflow:'hidden','aria-hidden':'true'});
 inset.append(mk('use',{href:'#'+drawing.id}));
 const focus=mk('path',{fill:'none',stroke:'none','data-mlsys-focus':''});
 svg.append(drawing,inset,focus);
 let frameIndex;
 function frame(){
  const i=frameIndex,phone=narrow.matches;
  // Request through check, then check through Answer or the two fallback paths.
  const view=!phone?whole:i===0?'2 56 440 156':i===1?'302 12 398 488':'302 84 398 416';
  svg.setAttribute('viewBox',view);
  inset.style.display=phone&&i>0?'inline':'none';
  const [x,y,w,h]=view.split(/\s+/).map(Number);
  const mx=Math.max(w*.08,20),my=Math.max(h*.12,18);
  focus.setAttribute('d',`M${x+mx},${y+my}h${w-2*mx}v${h-2*my}h-${w-2*mx}z`);
 }
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const steps=[
  {label:'Score an incoming request',description:'At an arrival rate of 1,000 requests/s, the model produces prediction f(x) and a competence score κ(x) = 0.66 for this request. Predict what changes if the service raises its acceptance threshold above that score.'},
  {label:'Answer at τ = 0.55',description:'The request scores 0.66, above 0.55, so the service answers from its primary model. The example assumes 90% coverage and selective risk 0.082. The remaining 10% of 1,000 requests/s gives a fallback load of 100 requests/s.'},
  {label:'Reassess the same request at τ = 0.72',description:'The same score of 0.66 now falls below the threshold. A stronger model can handle this case within the latency and risk budgets, so the service routes it there. At the assumed 78% coverage and risk of 0.041, fallback receives 220 requests/s.'},
  {label:'Abstain when escalation cannot meet the budget',description:'A different, out-of-distribution request scores 0.18. It also falls below 0.72, but no escalation path can satisfy the risk and latency budgets for this case. The policy returns its validated default.'},
  {label:'Budget fallback at τ = 0.85',description:'Assume 62% coverage and selective risk 0.019 at this operating point. The remaining 38% of 1,000 requests/s gives a fallback load of 380 requests/s. Whether higher thresholds reduce selective risk on the deployment population depends on how well the score ranks errors and must be checked against observed outcomes.'}
 ];

 const boxDefs=[[20,105,96,56,'#64748b'],[146,88,138,90,'#1F407A'],[314,93,112,80,'#7C3AED'],[472,30,200,52,'#16A34A'],[472,107,200,52,'#7C3AED'],[472,184,200,52,'#DC2626']];
 const hi=boxDefs.map(([x,y,w,h,c])=>add('rect',{x:x-2,y:y-2,width:w+4,height:h+4,rx:4,fill:c,'fill-opacity':'.10',stroke:c,'stroke-width':2,visibility:'hidden'}));
 const pkt=add('circle',{r:6,fill:'#1F407A',stroke:'#fff','stroke-width':1.8,'data-motion-object':'true'});
 const tauDot=add('circle',{cx:245,cy:267,r:6,fill:'#7C3AED',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const tauLabel=add('text',{'text-anchor':'middle','font-size':12,'font-weight':'700',fill:'#6d28d9'});
 const thresholds=[0.55,0.55,0.72,0.72,0.85];
 const labelPts=[null,[231,249],[204,265],[204,265],[94,269]];
 const tauLeader=add('line',{x1:103,y1:273,x2:124,y2:289,stroke:'#6d28d9','stroke-width':1});
 const badge=add('text',{x:572,y:314,'text-anchor':'middle','font-size':10.5,'font-weight':'700',fill:'#7C3AED',stroke:'#fff','stroke-width':3.2,'paint-order':'stroke'},'');
 const curvePts=[[245,267],[245,267],[190,286],[190,286],[130,292.5]];
 const flowRoutes=[
  [[68,133],[215,133]],
  [[215,133],[370,133],[446,120],[446,56],[572,56]],
  [[215,133],[370,133],[572,133]],
  [[215,133],[370,133],[446,146],[446,210],[572,210]],
  [[370,133],[572,133]]
 ];
 const activeBoxes=[[0,1],[2,3],[2,4],[2,5],[2,4,5]];
 const colors=['#1F407A','#16A34A','#7C3AED','#DC2626','#7C3AED'];
 const readouts=[
  'Arrival rate 1,000 requests/s · request score 0.66',
  '0.66 ≥ 0.55 → Answer · assumed coverage 90%, risk 0.082 · fallback 100 requests/s',
  '0.66 < 0.72 → Route · assumed coverage 78%, risk 0.041 · fallback 220 requests/s',
  '0.18 < 0.72 · escalation unavailable within budget → validated default returned',
  'Assumed coverage 62%, risk 0.019 · fallback (1 − 0.62) × 1,000 = 380 requests/s'
 ];
 const printedPoint=svg.querySelector('circle[cx="190"][cy="286"]');
 const printedThreshold=svg.querySelector('text[x="202"][y="272"]');
 if(printedPoint)printedPoint.setAttribute('visibility','hidden');
 if(printedThreshold)printedThreshold.setAttribute('visibility','hidden');
 function paint(from,to,p){
  const idx=p<1?from:to,moving=from!==to&&p<1;
  hi.forEach((el,k)=>el.setAttribute('visibility',activeBoxes[idx].includes(k)?'visible':'hidden'));
  const r=from!==to?flowRoutes[to]:flowRoutes[idx],q=from!==to?p:1,[x,y]=routePt(r,q);
  // Switch phone frames at the acceptance check, before the packet leaves the first crop.
  const nextFrame=moving&&from===0&&x>=370?to:idx;
  if(frameIndex!==nextFrame){frameIndex=nextFrame;frame();}
  pkt.setAttribute('visibility',moving&&to<4?'visible':'hidden');
  pkt.setAttribute('cx',x);pkt.setAttribute('cy',y);pkt.setAttribute('fill',colors[idx]);
  tauDot.setAttribute('cx',lerp(curvePts[from][0],curvePts[to][0],p));
  tauDot.setAttribute('cy',lerp(curvePts[from][1],curvePts[to][1],p));
  tauDot.setAttribute('visibility',idx===0?'hidden':'visible');
  tauLeader.setAttribute('visibility',idx===4?'visible':'hidden');
  // Do not assign an endpoint threshold to an intermediate point on the curve.
  tauLabel.textContent='';
  if(idx>0&&(!moving||thresholds[from]===thresholds[to])){
   tauLabel.setAttribute('x',labelPts[idx][0]);
   tauLabel.setAttribute('y',labelPts[idx][1]);
   tauLabel.textContent=`τ = ${thresholds[idx]}`;
  }
  badge.setAttribute('fill',colors[idx]);
  badge.textContent=['κ(x) computed','Fallback: 100 req/s (10%)','Fallback: 220 req/s (22%)','Safe default emitted','Fallback: 380 req/s (38%)'][idx];
  readout.textContent=readouts[idx];
  invariant.textContent='Combined fallback traffic equals (1 − coverage) × arrival rate. The service must budget both escalation and default responses.';
  root.dataset.values=JSON.stringify({step:idx,tau:thresholds[idx],fallback_rps:[100,100,220,220,380][idx]});
 }

 const player=window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"How does raising threshold \u03c4 trade accepted risk against fallback load?",
  intro:"Predict how the same request is handled at two thresholds and use the assumed coverage to calculate the traffic fallback must serve.",
  scope:"The trace assumes an arrival rate of 1,000 requests/s and three illustrative coverage and risk pairs. Fallback load follows from coverage. Each rejected request uses a stronger model or reviewer if that path can meet the budget, and otherwise receives the application’s validated default.",
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
 narrow.addEventListener('change',frame);
 const destroy=player.destroy;
 player.destroy=()=>{narrow.removeEventListener('change',frame);destroy();};
 return player;
};})();
