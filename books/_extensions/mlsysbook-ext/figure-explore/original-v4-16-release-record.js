/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-16-release-record"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v4-16-release-record");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"When can stale calibration still reach COND instead of REFUSE?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 add('path',{d:`M${(vb.x+W*.08).toFixed(1)},${(vb.y+H*.08).toFixed(1)}h${(W*.84).toFixed(1)}v${(H*.84).toFixed(1)}h-${(W*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''});
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const cases=[
  {label:'Admit a full-envelope case',description:'The signed UNCOND case authenticates and all physical premises hold.',result:'UNCOND',nodes:[0,1,2,5],route:[[115,49],[340,49],[565,49],[565,207]],color:'#1A4D3E'},
  {label:'Admit a signed restricted case',description:'The evidence and current conditions satisfy the signed restricted envelope.',result:'COND',nodes:[0,1,2,4],route:[[115,49],[340,49],[565,49],[565,185],[400,185],[400,207]],color:'#007A87'},
  {label:'Refuse an authentication failure',description:'An expired case, modified image, or incomplete fault record prevents authentication.',result:'REFUSE',nodes:[0,1,6],route:[[115,49],[265,49],[265,291]],color:'#A51C30'},
  {label:'Refuse uncovered stale calibration',description:'Authentication succeeds, but the stale sensor has no separately signed restricted case.',result:'REFUSE',nodes:[0,1,2,3,6],route:[[115,49],[340,49],[490,49],[490,145],[300,145],[300,291]],color:'#A51C30'},
  {label:'Admit stale calibration under a covering case',description:'The separately signed COND case covers this sensor, with dependent motion locked out or a qualified limit for its drift.',result:'COND',nodes:[0,1,2,3,4],route:[[115,49],[340,49],[490,49],[490,145],[370,145],[370,207]],color:'#B87333'}
 ];

 const rects=[[20,20,190,58,'#5B4B8A'],[245,20,190,58,'#1A4D3E'],[470,20,190,58,'#007A87'],[290,120,145,50,'#B87333'],[330,205,130,54,'#1A4D3E'],[490,205,130,54,'#1A4D3E'],[20,290,640,46,'#A51C30']];
 const hi=rects.map(([x,y,w,h,c])=>add('rect',{x:x-2.5,y:y-2.5,width:w+5,height:h+5,rx:4,fill:c,'fill-opacity':'.12',stroke:c,'stroke-width':2.2,visibility:'hidden'}));
 const tok=add('circle',{r:6.5,fill:'#1A4D3E',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const verdict=add('text',{x:145,y:242,'text-anchor':'middle','font-size':11,'font-weight':'700',fill:'#1A4D3E',stroke:'#fff','stroke-width':3.5,'paint-order':'stroke'},'');
 const reference=document.createElement('a');
 reference.href='#tbl-16-release-authorization';reference.textContent='Release authorization truth table';
 invariant.append('A signed REFUSE or a false or unknown physical premise keeps the permit off. Every permitted action still passes runtime checks. ',reference);
 function paint(index,progress=1){
  const current=cases[index],moving=progress<1;
  hi.forEach((el,k)=>el.setAttribute('visibility',current.nodes.includes(k)?'visible':'hidden'));
  const [x,y]=routePt(current.route,progress);
  tok.setAttribute('visibility',moving?'visible':'hidden');
  tok.setAttribute('cx',x);tok.setAttribute('cy',y);tok.setAttribute('fill',current.color);
  verdict.style.setProperty('fill',current.color,'important');
  verdict.textContent=moving?'Checking case…':`Result: ${current.result}`;
  readout.textContent=moving?current.description:`${current.description} Gate result: ${current.result}.`;
  root.dataset.values=JSON.stringify({step:index,gate_result:moving?'pending':current.result});
 }

 return window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"When can stale calibration still reach COND instead of REFUSE?",
  intro:"The diagram shows how the gate checks cases signed UNCOND or COND. It omits the path for a case signed REFUSE, which always keeps the permit off.",
  scope:"Examples from the fail-closed release gate: Signed release case, key/image/fault-record authentication, physical standing check (calibration, brakes, envelope, age), and separate restricted COND coverage.",
  steps:cases,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(to,p);});}
 });
};})();
