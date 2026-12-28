/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-16-release-record"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v4-16-release-record");
 svg.setAttribute('role','img');
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 const focus=add('path',{d:`M${(vb.x+W*.08).toFixed(1)},${(vb.y+H*.08).toFixed(1)}h${(W*.84).toFixed(1)}v${(H*.84).toFixed(1)}h-${(W*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''});
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const cases=[
  {label:'Admit a full-envelope case',description:'The signed UNCOND case authenticates, the signed approval record matches this release and is current, and all physical premises hold.',result:'UNCOND',nodes:[0,1,2,5],route:[[115,49],[340,49],[565,49],[565,207]],color:'#1A4D3E'},
  {label:'Admit a signed restricted case',description:'The signed approval record matches this release and is current. The evidence and conditions satisfy the signed restricted envelope.',result:'COND',nodes:[0,1,2,4],route:[[115,49],[340,49],[565,49],[565,185],[400,185],[400,207]],color:'#007A87'},
  {label:'Refuse an authentication failure',description:'An expired case, modified image, or incomplete fault record prevents authentication.',result:'REFUSE',nodes:[0,1,6],route:[[115,49],[265,49],[265,291]],color:'#A51C30'},
  {label:'Refuse uncovered stale calibration',description:'Authentication and approval checks pass. No separately signed restricted case covers the sensor’s stale calibration.',result:'REFUSE',nodes:[0,1,2,3,6],route:[[115,49],[340,49],[502,49],[502,145],[300,145],[300,291]],color:'#A51C30'},
  {label:'Admit stale calibration under a covering case',description:'The signed approval record matches the restricted case and is current. The separately signed COND case covers this stale calibration by locking out dependent motion, or by widening the uncertainty allowance and reducing speed to cover worst-case drift.',result:'COND',nodes:[0,1,2,3,4],route:[[115,49],[340,49],[502,49],[502,145],[370,145],[370,207]],color:'#B87333'},
  {label:'Honor a signed refusal',description:'The signed verdict is REFUSE. The gate keeps the permit off and selects the assessed stop or hold.',result:'REFUSE',nodes:[0,6],route:[[65,78],[65,291]],color:'#A51C30'},
  {label:'Refuse a failed approval check',description:'The case authenticates and the physical checks pass. The gate refuses motion if the signed approval record is missing, expired, or for a different release.',result:'REFUSE',nodes:[0,1,2,6],route:[[115,49],[340,49],[565,49],[565,74],[640,74],[640,291]],color:'#A51C30'},
  {label:'Refuse an unsupported premise',description:'The signed approval record matches and is current. A required physical premise is false or unknown, so the gate keeps the permit off.',result:'REFUSE',nodes:[0,1,2,6],route:[[115,49],[340,49],[565,49],[565,74],[640,74],[640,291]],color:'#A51C30'}
 ];

 const rects=[[20,20,190,58,'#5B4B8A'],[245,20,190,58,'#1A4D3E'],[470,20,190,58,'#007A87'],[290,120,145,50,'#B87333'],[330,205,130,54,'#1A4D3E'],[490,205,130,54,'#1A4D3E'],[20,290,640,46,'#A51C30']];
 const hi=rects.map(([x,y,w,h,c])=>add('rect',{x:x-2.5,y:y-2.5,width:w+5,height:h+5,rx:4,fill:c,'fill-opacity':'.12',stroke:c,'stroke-width':2.2,visibility:'hidden'}));
 const tok=add('circle',{r:6.5,fill:'#1A4D3E',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const verdict=add('text',{x:145,y:242,'text-anchor':'middle','font-size':11,'font-weight':'700',fill:'#1A4D3E',stroke:'#fff','stroke-width':3.5,'paint-order':'stroke'},'');
 const reference=document.createElement('a');
 reference.href='#tbl-16-release-authorization';reference.textContent='Release authorization truth table';
 invariant.append('A signed REFUSE or a false or unknown physical premise keeps the permit off. Both operating verdicts require a current signed approval record for this release. The permission path still checks each proposal. ',reference);
 // Fold the entry row above the physical check on phones. Authentication
 // failure uses the left-hand column directly, without the fold.
 const phone=matchMedia('(max-width: 540px)');
 const dx=rects[2][0]-rects[1][0],dy=rects[0][3]+dx-rects[0][2];
 const frameWidth=W-dx,whole=svg.getAttribute('viewBox'),wholeFocus=focus.getAttribute('d');
 const entry=[...svg.querySelectorAll('rect[y="20"]:not([x="470"]),text[x="115"],text[x="340"],line[x1="210"]'),hi[0],hi[1]];
 const turn=svg.querySelector('line[x1="435"]');
 const refusal=svg.querySelector('rect[y="290"]');
 const refusalLabel=svg.querySelectorAll('text[x="130"]');
 // Select the original connectors and their labels by artwork coordinates.
 const branches=[
  [0,1,'line[x1="565"],text[x="558"]'],
  [0,'text[x="572"],rect[x="490"],text[x="555"]'],
  [1,'path[d^="M565"],text[x="482"]'],
  [2,'line[x1="265"],text[x="257"]'],
  [3,4,'path[d^="M502"],text[x="468"],rect[x="290"],text[x="362"]'],
  [3,'line[x1="300"],text[x="305"]'],
  [4,'line[x1="370"],text[x="364"]'],
  [1,4,'rect[x="330"],text[x="395"]'],
  [0,1,4,'text[x="475"]'],
  [2,3,5,6,7,'rect[y="290"],text[x="130"]'],
  [5,'line[x1="65"],text[x="72"]'],
  [6,7,'line[x1="640"],text[x="634"]']
 ].map(parts=>({elements:svg.querySelectorAll(parts.pop()),steps:parts}));
 const valid=svg.querySelector('line[x1="565"]'),arrow=valid.getAttribute('marker-end');
 const permission=svg.querySelector('text[x="475"]');
 // Run the phone token through the margins of the folded boxes, clear of text.
 const inlet=rects[2][0]+10;
 const foldedEntry=[[210+dx,49-dy],[inlet,49-dy],[inlet,70]];
 const phoneRoutes=cases.map(({route},i)=>{
  if(i===5)return route;
  if(i===2)return [[210,49],...route.slice(1)];
  if(i===6||i===7)return [...foldedEntry,[inlet,74],[640,74],[640,291]];
  if(i<2)return [...foldedEntry,[565,70],...route.slice(3)];
  const exit=route[4][0];
  return [...foldedEntry,[502,70],[502,145],[425,145],[425,162],[exit,162],route[5]];
 });
 let active,phase,framed;
 function frame(index){
  const narrow=phone.matches,fold=narrow&&index!==2&&index!==5;
  const left=fold?dx:0,top=fold?-dy:0;
  const bottom=cases[index].result==='REFUSE'?H:rects[6][1];
  svg.setAttribute('viewBox',narrow?`${left} ${top} ${frameWidth} ${bottom-top}`:whole);
  focus.setAttribute('d',narrow?`M${left+16} ${top+16}H${left+frameWidth-16}V${bottom-16}H${left+16}Z`:wholeFocus);
  for(const {elements,steps} of branches)for(const el of elements)el.style.display=narrow&&!steps.includes(index)?'none':'';
  for(const el of entry)el.setAttribute('transform',`translate(${left} ${top})`);
  turn.style.display=narrow&&!fold?'none':'';
  for(const el of svg.querySelectorAll('rect[x="245"],text[x="340"],line[x1="210"]'))el.style.display=narrow&&index===5?'none':'';
  for(const el of svg.querySelectorAll('rect[x="470"],text[x="565"]'))el.style.display=narrow&&!fold?'none':'';
  turn.setAttribute('transform',fold?`translate(${inlet} ${78-dy}) rotate(90) translate(-435 -49)`:'');
  valid.setAttribute('y2',narrow&&index===1?185:203);
  valid.setAttribute('marker-end',narrow&&index===1?'none':arrow);
  verdict.setAttribute('x',fold?340:145);
  verdict.setAttribute('y',fold?49:242);
  tok.setAttribute('r',narrow?4:6.5);
  permission.setAttribute('x',narrow?left+frameWidth/2:475);
  for(const el of [refusal,hi[6]]){
   el.setAttribute('width',(narrow?rects[6][2]-dx:rects[6][2])+(el===refusal?0:5));
   el.setAttribute('transform',`translate(${left} 0)`);
  }
  for(const el of refusalLabel)el.setAttribute('x',narrow?left+frameWidth/2:130);
  framed=index;
 }
 function paint(index,progress=1){
  active=index;phase=progress;
  if(framed!==index)frame(index);
  const current=cases[index],moving=progress<1;
  hi.forEach((el,k)=>el.setAttribute('visibility',current.nodes.includes(k)?'visible':'hidden'));
  const route=phone.matches?phoneRoutes[index]:current.route;
  const [x,y]=routePt(route,progress);
  tok.setAttribute('visibility',moving?'visible':'hidden');
  tok.setAttribute('cx',x);tok.setAttribute('cy',y);tok.setAttribute('fill',current.color);
  verdict.style.setProperty('fill',current.color,'important');
  verdict.textContent=moving?'Checking case…':`Result: ${current.result}`;
  const predicates=[
   'Case: UNCOND · Auth: PASS · Premises: PASS · Approval: current and matching',
   'Case: COND · Auth: PASS · Premises: PASS · Approval: current and matching',
   'Case: UNCOND/COND · Auth: FAIL · Premises: UNTESTED · COND cover: N/A',
   'Case: UNCOND · Auth: PASS · Calibration: STALE · COND cover: NONE · Approval: current and matching',
   'Case: COND · Auth: PASS · Calibration: STALE · COND cover: valid · Approval: current and matching',
   'Case: signed REFUSE',
   'Case: UNCOND · Auth: PASS · Premises: PASS · Approval: FAIL',
   'Case: COND · Auth: PASS · Premise: false or unknown · Approval: current and matching'
  ];
  readout.textContent=moving?`${predicates[index]} · Checking gate…`:`${predicates[index]} → Gate result: ${current.result} · Permit: ${current.result==='REFUSE'?'OFF':'ON'}.`;
  root.dataset.values=JSON.stringify({step:index,gate_result:moving?'pending':current.result});
 }

 const controller=window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"When can stale calibration still reach COND instead of REFUSE?",
  intro:"Follow signed decisions through the gate. A signed REFUSE goes directly to permit off. Operating cases need authentication, a current matching approval record, and supported physical premises.",
  scope:"Examples from the fail-closed release gate: Signed release case, key/image/fault-record authentication, standing checks (current matching signed approval record, calibration, brakes, envelope, age), and separate restricted COND coverage.",
  steps:cases,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(to,p);});}
 });
 const reframe=()=>{framed=null;paint(active,phase);};
 phone.addEventListener('change',reframe);
 const destroy=controller.destroy;
 controller.destroy=()=>{phone.removeEventListener('change',reframe);destroy();};
 return controller;
};})();
