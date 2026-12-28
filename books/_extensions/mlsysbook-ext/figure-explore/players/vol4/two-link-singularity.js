/* Canonical two-link geometry with a posture-dependent velocity demand. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons['original-v4-two-link-singularity']=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer||!window.MLSysTwoLinkSingularityData)throw Error('Verified artwork, data, and shared player required');
 root.classList.add('original-v4-two-link-singularity');
 const D=window.MLSysTwoLinkSingularityData,NS='http://www.w3.org/2000/svg';
 const make=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};
 // Keep plain text for the shared player's announcements and typeset its visible copies.
 const math=(tag,...children)=>{
  const node=document.createElementNS('http://www.w3.org/1998/Math/MathML',tag);
  node.append(...children);
  return node;
 };
 function typeset(node,text=node.textContent){
  const parts=text.split(/(σmin|σmax|‖q̇‖|q̇₁|q̇₂)/u);
  node.replaceChildren(...parts.map((token,i)=>{
   if(i%2===0)return token;
   if(token.startsWith('σ'))return math('math',math('msub',math('mi','σ'),math('mtext',token.slice(1))));
   const rate=math('mover',math('mi','q'),math('mo','˙'));
   rate.setAttribute('accent','true');
   return token==='‖q̇‖'?math('math',math('mo','‖'),rate,math('mo','‖')):
    math('math',math('msub',rate,math('mn',token.endsWith('₁')?'1':'2')));
  }));
 }
 const wrap=document.createElement('div');wrap.className='two-link-layout';
 const svg=make('svg',{viewBox:'0 0 600 550',role:'img'});
 const px=p=>[70+p[0]*560,430-p[1]*560],path=points=>points.map((p,i)=>(i?'L':'M')+p.join(',')).join(' ');
 const arc=[];for(let a=-14;a<=80;a+=1){const t=a*Math.PI/180;arc.push(px([D.reach*Math.cos(t),D.reach*Math.sin(t)]));}
 svg.append(make('path',{d:'M50,50h500v450h-500z',fill:'none',stroke:'none','data-mlsys-focus':''}),make('path',{d:path(arc),class:'two-link-reach'}));
 const ghost=make('path',{class:'two-link-ghost'}),ellipse=make('path',{class:'two-link-ellipse'}),arm=make('path',{class:'two-link-arm'}),arrow=make('path',{class:'two-link-arrow'});
 const halos=[0,1].map(()=>make('circle',{r:14,fill:'#A51C30','fill-opacity':.18,stroke:'#A51C30','stroke-width':2.5,'stroke-dasharray':'4 3',visibility:'hidden'}));
 const joints=[0,1,2].map(()=>make('circle',{r:6,class:'two-link-joint'}));
 svg.append(ghost,ellipse,arm,...halos,...joints,arrow);
 const title=make('text',{x:20,y:30,class:'two-link-plot-title'}),shoulder=make('text',{x:75,y:462},'shoulder'),reach=make('text',{x:478,y:355,class:'two-link-reach-label'},`reach ${D.reach.toFixed(2)} m`),angle=make('text',{x:20,y:525});
 const toolLabel=make('text',{class:'two-link-object-label'},'tool'),elbowLabel=make('text',{class:'two-link-object-label'},'elbow');svg.append(title,shoulder,reach,angle,toolLabel,elbowLabel);
 const aside=document.createElement('div');aside.className='two-link-metrics';aside.setAttribute('data-mlsys-keep','');
 const heading=document.createElement('p');heading.className='two-link-demand';heading.textContent=`Requested tool speed: ${D.speed.toFixed(1)} m/s`;
 const direction=document.createElement('p');direction.textContent='Pose comparison, not an executed trajectory.';
 const orange=document.createElement('span');orange.textContent=' Orange: the local weakest direction; it changes with posture.';direction.append(orange);
 const metric=document.createElement('div');metric.className='two-link-metric';
 const jointsText=document.createElement('p'),cost=document.createElement('p'),legend=document.createElement('p');
 const formula=document.createElement('p'),sigmaText=document.createElement('p'),jointDetail=document.createElement('p');legend.className='two-link-legend';legend.textContent='Teal ellipse: tool velocities from joint-rate vectors of norm 1 rad/s. Ellipse drawing scale stays fixed; the orange arrow marks direction, not speed.';
 aside.append(heading,direction,metric,jointsText,cost);wrap.append(svg,aside);
 const compact=document.createElement('p');compact.className='two-link-compact';
 const summary=document.createElement('p');summary.className='two-link-summary';
 const definitions=document.createElement('p');definitions.className='two-link-definitions';definitions.textContent='σmin has units m/rad. ‖q̇‖ is the two-joint vector norm, not a per-joint rate. Kinematic snapshots, not a timed trajectory or a safety certificate.';
 const angles=[90,90,60,30,10,10],labels=['Establish the bent arm','Map joint rates to tool velocity','Open the elbow to 60°','Open the elbow to 30°','Approach the straight arm at 10°','Check the individual drives'];
 const descriptions=[
  'At the bent 90° elbow posture (links l₁ = 0.316 m and l₂ = 0.384 m, maximum reach 0.70 m), the arm sits well inside the dashed 0.70 m workspace reach boundary.',
  'At the 90° elbow posture, mapping a unit joint-rate circle (‖q̇‖ = 1 rad/s) through the Jacobian J(q) forms the teal manipulability ellipse of tool velocities with smallest singular value σmin = 0.2042 m/rad, so a 1.0 m/s tool command along the orange weakest direction requires ‖q̇‖ = 1.0 / 0.2042 ≈ 4.9 rad/s. Even at this angle, the drives cannot meet the request.',
  'Opening the elbow to 60° stretches the arm toward the 0.70 m reach boundary and narrows the teal ellipse as σmin falls to 0.1496 m/rad, raising the joint-rate norm required for a 1.0 m/s tool speed from 4.9 to 6.7 rad/s.',
  'Opening the elbow further to 30° narrows σmin to 0.0784 m/rad, driving the required joint-rate norm for the same 1.0 m/s tool speed up to 12.8 rad/s.',
  'Near full extension at the 10° elbow posture, the teal manipulability ellipse collapses toward a line segment with σmin = 0.0265 m/rad, so maintaining a 1.0 m/s tool speed along the orange short-axis arrow demands a 37.8 rad/s joint-rate norm.',
  'At the 10° posture, the 37.8 rad/s demand separates into joint rates q̇₁ = 18.19 rad/s and q̇₂ = −33.09 rad/s. The Joint 2 rate is over 15× its ±2.175 rad/s drive limit, which limits the feasible tool speed along the weakest direction to 0.066 m/s.'
 ];
 const steps=labels.map((label,i)=>({label,description:descriptions[i]}));
 const sourceFig=document.createElement('div');sourceFig.className='two-link-source-ref';const sourceCap=document.createElement('p');sourceCap.className='two-link-source-caption';sourceCap.textContent='Chapter figure comparing the bent and nearly straight elbow, with both velocity ellipses drawn to the same scale.';const sourceArt=context.verifiedArtwork.cloneNode(true);sourceArt.setAttribute('data-verified-source','');sourceFig.append(sourceCap,sourceArt);
 function draw(deg,phase){const k=Math.max(0,Math.min(D.samples.length-1,Math.round((90-deg)*10))),s=D.samples[k],p0=px([0,0]),p1=px(s.elbow),p2=px(s.tool);
  arm.setAttribute('d',path([p0,p1,p2]));[p0,p1,p2].forEach((p,i)=>{joints[i].setAttribute('cx',p[0]);joints[i].setAttribute('cy',p[1]);});
  [p0,p1].forEach((p,i)=>{halos[i].setAttribute('cx',p[0]);halos[i].setAttribute('cy',p[1]);halos[i].setAttribute('visibility',phase===5?'visible':'hidden');});
  // At 10° the label starts beyond the arrowhead and the ellipse at the label baseline.
  toolLabel.setAttribute('x',p2[0]+(s.angle===10?65:12));toolLabel.setAttribute('y',p2[1]+24);elbowLabel.setAttribute('x',p1[0]+12);elbowLabel.setAttribute('y',p1[1]+24);
  const reference=D.samples[0];ghost.setAttribute('d',path([p0,px(reference.elbow),px(reference.tool)]));ghost.style.opacity=deg<89?'0.25':'0';
  const points=[];for(let j=0;j<=80;j++){const t=j*2*Math.PI/80,c=Math.cos(t),v=Math.sin(t);points.push(px([s.tool[0]+D.ellipse_drawing_scale*(s.jac[0][0]*c+s.jac[0][1]*v),s.tool[1]+D.ellipse_drawing_scale*(s.jac[1][0]*c+s.jac[1][1]*v)]));}
  ellipse.setAttribute('d',path(points)+'Z');ellipse.style.opacity=phase===0?'0':'1';
  const a=px([s.tool[0]-s.weak[0]*.13,s.tool[1]-s.weak[1]*.13]),b=px([s.tool[0]+s.weak[0]*.13,s.tool[1]+s.weak[1]*.13]);
  const head=(tip,other)=>{const dx=tip[0]-other[0],dy=tip[1]-other[1],len=Math.hypot(dx,dy),ux=dx/len,uy=dy/len;return `M${tip[0]-ux*11-uy*5},${tip[1]-uy*11+ux*5}L${tip}L${tip[0]-ux*11+uy*5},${tip[1]-uy*11-ux*5}`;};
  arrow.setAttribute('d',path([a,b])+head(a,b)+head(b,a));arrow.style.opacity=phase===0?'0':'1';
  orange.hidden=phase===0;
  svg.setAttribute('aria-label',phase===0?'Two-link arm with green links, shoulder, elbow, and tool.':'Two-link arm and current tool-velocity ellipse. Green links, teal velocity ellipse, orange weakest-direction arrow.');
  title.textContent=`Current elbow ${s.angle.toFixed(1)}°`;angle.textContent=`Links ${D.l1.toFixed(3)} m + ${D.l2.toFixed(3)} m`;
  compact.textContent=`Requested tool speed ${D.speed.toFixed(1)} m/s → joint-rate norm ${s.norm.toFixed(1)} rad/s`;
  metric.replaceChildren();const label=document.createElement('span');label.textContent='Joint-rate norm required';const value=document.createElement('strong');value.textContent=`${s.norm.toFixed(1)} rad/s`;metric.append(label,value);
  typeset(formula,`Elbow θ₂ = ${s.angle.toFixed(1)}° · ‖q̇‖ = v / σmin = ${D.speed.toFixed(1)} / ${s.sigma[1].toFixed(4)} ≈ ${s.norm.toFixed(1)} rad/s`);
  typeset(sigmaText,`Jacobian singular values: σmax = ${s.sigma[0].toFixed(4)} m/rad, σmin = ${s.sigma[1].toFixed(4)} m/rad · feasible speed at ±${D.joint_limit.toFixed(3)} rad/s per-joint limit ≈ ${s.feasible.toFixed(3)} m/s.`);
  const rates=s.qdot.map(rate=>rate.toFixed(2).replace('-','−'));
  jointsText.textContent=`Joint 1: ${rates[0]} rad/s · Joint 2: ${rates[1]} rad/s`;
  typeset(jointDetail,`Component joint rates along weakest direction: q̇₁ = ${rates[0]} rad/s, q̇₂ = ${rates[1]} rad/s (drive limit ±${D.joint_limit.toFixed(3)} rad/s).`);jointsText.hidden=phase!==5;cost.hidden=phase===0;
  aside.style.borderColor=phase===5?'#A51C30':'';jointsText.style.cssText=phase===5?'border:1.5px solid #A51C30;background:#FFF5F5;color:#A51C30;font-weight:700;padding:6px 8px;border-radius:4px;':'';
  cost.textContent=phase===5?`Each drive limit: ±${D.joint_limit.toFixed(3)} rad/s. Maximum tool speed along this direction ≈ ${s.feasible.toFixed(3)} m/s (instantaneous velocity bounds only).`:`Smallest singular value: ${s.sigma[1].toFixed(4)} m/rad. Same tool-speed magnitude; changing direction and rate demand.`;
  summary.textContent=phase===0?'First identify shoulder, elbow, and tool. Next adds the velocity ellipse.':phase===5?'A tool-speed limit alone cannot enforce individual joint-speed limits.':`As the elbow opens, the ellipse narrows and joint-rate demand grows. Grey links retain the initial pose for comparison.`;
  root.dataset.values=JSON.stringify({...s,joint_limit:D.joint_limit,requested_speed:D.speed,phase});root.dataset.sceneStep=String(phase);
 }
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);if(!wrap.isConnected)stage.append(wrap);if(details&&!formula.isConnected)details.append(compact,formula,sigmaText,jointDetail,summary,legend,definitions,sourceFig);draw(angles[i],i);
  // The shared player inserts the narration immediately after render returns.
  queueMicrotask(()=>{
   const paragraph=root.querySelector('.mlsys-original-narration p');
   if(paragraph&&!paragraph.querySelector('math'))typeset(paragraph);
  });
 }
 function transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>draw(angles[from]+(angles[to]-angles[from])*p,p===0?from:to));}
 const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:'Why does the same tool speed demand faster joints?',intro:'Sweep the elbow from 90° to 10° to see why holding a 1.0 m/s tool speed along the weakest direction raises required joint rate from 4.9 to 37.8 rad/s.',scope:'Planar two-link kinematics with link lengths l₁ = 0.316 m and l₂ = 0.384 m (maximum reach 0.70 m), requested tool speed v = 1.0 m/s along each posture’s local weakest Jacobian direction (orange arrow), and individual joint-drive speed limits ±2.175 rad/s. Singular values σmin have units m/rad and ‖q̇‖ = v / σmin is the two-joint vector norm (kinematic snapshots, not a timed trajectory or torque/collision certificate).',steps,render,transition});
 typeset(definitions);
 typeset(root.querySelector('.mlsys-original-scope'));
 // The shared dock counts only fully visible controls. On phones even one row is enough.
 if(typeof IntersectionObserver==='function'){
  const anchor=root.querySelector('.mlsys-original-jump-anchor');
  const observer=new IntersectionObserver(entries=>{
   anchor.classList.toggle('two-link-controls-visible',entries.at(-1).isIntersecting);
  });
  observer.observe(root.querySelector('.mlsys-original-controls'));
  const destroy=player.destroy;
  player.destroy=()=>{observer.disconnect();destroy();};
 }
 return player;
};})();
