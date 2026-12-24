(()=>{'use strict';const NAME="original-v3-radix-tree-cache",NS='http://www.w3.org/2000/svg';const el=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n};window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons[NAME]=async(root,context)=>{if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified artwork and original player required');const art=context.verifiedArtwork.cloneNode(true);art.classList.add(NAME+'-art');const all=[...art.querySelectorAll('*')],rects=[...art.querySelectorAll('rect')],texts=[...art.querySelectorAll('text')];const layer=el('g');art.append(layer);let attached=false;const proof=document.createElement('p');proof.className=NAME+'-proof';function attach(stage,details){if(!attached){stage.classList.add(NAME+'-stage');stage.tabIndex=0;stage.append(art);details.append(proof);attached=true}layer.replaceChildren();root.dataset.animationProgress='0'}function state(value){root.dataset.originalState=JSON.stringify(value)}function marker(x,y,label){const g=el('g',{'data-motion-object':'true'});g.append(el('rect',{x:-25,y:-10,width:50,height:20,rx:3,fill:'#fff7ed',stroke:'#c2410c'}),el('text',{'text-anchor':'middle',y:4,'font-size':11,fill:'#7c2d12'},label));g.setAttribute('transform',`translate(${x},${y})`);layer.append(g);return g}const TITLE="Why must eviction proceed from dormant leaves?",INTRO="Trace leaf-first eviction across 4 steps. Evicting Final turn frees 4 KV blocks and makes its dormant parent, Other task, eligible. If memory pressure continues, evicting Other task frees 4 more, for 8 in total.",SCOPE="Radix prefix tree with 1 active request path (Shared prefix -> Repair history -> Test-log turn) and 3 dormant nodes (Rejected branch, Other task, and Final turn), each holding 4 illustrative KV block symbols.",steps=[{"label": "Inspect eligible leaves", "description": "Across these 4 steps, the green request path (Shared prefix \u2192 Repair history \u2192 Test-log turn) is pinned by an active consumer. Final turn and Rejected branch are dormant leaves (0 children) eligible for eviction, whereas Other task still owns 1 retained child (Final turn) and is ineligible."}, {"label": "Evict Final turn", "description": "In this example the cache chooses Final turn from the eligible leaves and returns its 4 KV blocks to the reclaimed block pool. Other task stays resident. Its outline now matches Rejected branch because either leaf can be evicted next."}, {"label": "Why Other task waited", "description": "Other task now has no retained children and no active consumers, so it is an eligible dormant leaf. Evicting it before Final turn would have left Final turn unusable, because the KV state of Final turn depends on the full prefix above it."}, {"label": "Pressure reclaims Other task", "description": "Continued memory pressure detaches the newly eligible Other-task leaf and returns its 4 KV blocks, bringing the reclaimed pool to 8 blocks while the active Shared-prefix \u2192 Repair-history \u2192 Test-log path stays intact. A later request for the evicted branch must reload its KV state or recompute it from tokens."}];

// The top source tree is the live tree; the lower repeated snapshot is outside this viewBox.
all.forEach(n=>{if(n.tagName==='text'&&+n.getAttribute('y')>=296&&+n.getAttribute('x')<490)n.style.display='none';if(n.tagName==='rect'&&+n.getAttribute('y')>=316&&+n.getAttribute('x')<490)n.style.display='none';if(n.tagName==='path'&&n.getAttribute('d')?.includes('362'))n.style.display='none';if(n.tagName==='path'&&n.getAttribute('d')?.includes('442'))n.style.display='none'});
const final=rects.filter(n=>+n.getAttribute('x')>=312&&+n.getAttribute('x')<=400&&+n.getAttribute('y')>=208&&+n.getAttribute('y')<=244),parent=rects.filter(n=>+n.getAttribute('x')>=312&&+n.getAttribute('x')<=400&&+n.getAttribute('y')>=128&&+n.getAttribute('y')<=164),ftext=texts.find(n=>+n.getAttribute('x')===376&&+n.getAttribute('y')===227),ptext=texts.find(n=>+n.getAttribute('x')===376&&+n.getAttribute('y')===147);
// Keep panel (a) styles for replay and use panel (b) as the eviction template.
const evictedLabel=texts.find(n=>n!==ftext&&n.textContent===ftext.textContent);
const [finalEdge,evictedEdge]=all.filter(n=>n.tagName==='path'&&n.getAttribute('d').startsWith('M376,'));
const parentEdge=all.find(n=>n.tagName==='path'&&n.getAttribute('d')==='M266.5,94 V111 H376 V128');
const residentEdge=finalEdge.cloneNode();
const eligible=final.map(n=>n.cloneNode()),dormant=parent.map(n=>n.cloneNode());
const evicted=final.map(n=>n===final[0]?evictedLabel.previousElementSibling:evictedLabel.nextElementSibling);
const residentLabel=ftext.cloneNode();
function paint(node,sample){
  node.style.removeProperty('opacity');
  for(const attr of ['fill','stroke','stroke-width','stroke-dasharray']){
    const value=sample.getAttribute(attr);
    if(value===null)node.removeAttribute(attr);
    else node.setAttribute(attr,value);
  }
}
function drawNode(nodes,label,edge,style){
  nodes.forEach((n,j)=>paint(n,style[j]));
  paint(label,style===evicted?evictedLabel:residentLabel);
  paint(edge,style===evicted?evictedEdge:residentEdge);
}
const headline=texts.find(n=>n.textContent.startsWith('(a)'));
const phone=window.matchMedia('(max-width:560px)');
const legend=el('g',{'data-mlsys-keep':''});
legend.append(...all.filter(n=>+n.getAttribute('x')>=490));
const pool=el('g',{'data-mlsys-keep':''});
const poolLabel=el('text',{fill:'#475569'},'Reclaimed block pool');
const focus=el('path',{fill:'none',stroke:'none','data-mlsys-focus':''});
art.insertBefore(legend,layer);
art.insertBefore(pool,layer);
art.insertBefore(focus,layer);
let positionPackets=null;
function poolSlot(j){
  return phone.matches ? {x:250+j*24,y:288,width:16,height:13} : {x:500+j*15,y:70,width:10,height:8};
}
function layout(){
  const narrow=phone.matches;
  // The tree spans x=20..440 and ends at the divider at y=266.
  // On phones the pool occupies one row, then the key starts at y=328.
  const w=narrow?460:798,h=narrow?468:350;
  art.setAttribute('viewBox','0 0 '+w+' '+h);
  const bg=rects[0];
  bg.setAttribute('width',w);
  bg.setAttribute('height',h);
  focus.setAttribute('d','M'+w*.08+','+h*.08+'h'+w*.84+'v'+h*.84+'h'+(-w*.84)+'z');
  legend.setAttribute('transform',narrow?'translate(-470 116)':'translate(0 0)');
  texts.forEach(t=>{
    if(t===headline)t.setAttribute('font-size',narrow?19:14);
    else if(legend.contains(t))t.setAttribute('font-size',narrow?20:12.5);
    else if(+t.getAttribute('y')<266)t.setAttribute('font-size',narrow?15:12.5);
  });
  poolLabel.setAttribute('x',narrow?20:500);
  poolLabel.setAttribute('y',narrow?302:58);
  poolLabel.setAttribute('font-size',narrow?20:12);
  pool.querySelectorAll('rect').forEach((b,j)=>{
    for(const [key,value] of Object.entries(poolSlot(j)))b.setAttribute(key,value);
  });
  if(positionPackets)positionPackets();
}
function render(i,{stage,details}){
  attach(stage,details);
  positionPackets=null;
  headline.textContent=['Live tree: eligible dormant leaves','Final turn reclaimed; parent now eligible',steps[2].label,'Other task reclaimed after its child'][i];
drawNode(final,ftext,finalEdge,i>=1?evicted:eligible);
drawNode(parent,ptext,parentEdge,i>=3?evicted:i>=1?eligible:dormant);
pool.replaceChildren(poolLabel);
const count=i>=3?8:i>=1?4:0;
for(let j=0;j<count;j++)pool.append(el('rect',{fill:'#f3e8ff',stroke:'#7c3aed'}));
layout();
proof.textContent=['Step 1 readout | Active path: Shared prefix \u2192 Repair history \u2192 Test-log turn | Eligible leaves: Final turn, Rejected branch | Ineligible parent: Other task (1 child) | Reclaimed pool: 0 blocks.','Step 2 readout | The cache evicts Final turn and returns its 4 KV blocks to the reclaimed block pool | Newly childless parent: Other task | Reclaimed pool: 4 blocks.','Step 3 readout | Eligible dormant leaves: Other task (0 children), Rejected branch | Active path pinned | Reclaimed pool: 4 blocks.','Step 4 readout | Evicted leaf: Other task (4 more blocks returned after child) | Resident dormant leaf: Rejected branch | Reclaimed pool: 8 blocks total.'][i];state({active:['Shared prefix','Repair history','Test-log turn'],residentFinal:i===0,residentOther:i<3,eligibleOther:i>=1&&i<3,reclaimedSymbols:count});
}
function transition({to,onFrame}){if(to===2){parent[0].dataset.motionObject='true';onFrame(p=>{root.dataset.animationProgress=String(p);parent[0].setAttribute('stroke-width',String(1.2+p))});return}const source=to===1?final:parent;const returnedCount=to===3?final.filter(n=>+n.getAttribute('width')===10).length:0;const y=to===1?236:156;const packets=source.filter(n=>+n.getAttribute('width')===10).map(n=>{const b=n.cloneNode(true);b.dataset.motionObject='true';layer.append(b);return{b,x:+n.getAttribute('x')}});proof.textContent='Detach only a dormant leaf, then return its blocks. Active request paths remain unchanged.';let progress=0;
positionPackets=()=>packets.forEach(({b,x},j)=>{
  const p=progress;
  const aroundLeaf=phone.matches&&to===3;
  const slot=poolSlot(returnedCount+(aroundLeaf?packets.length-1-j:j));
  let left=x+(slot.x-x)*p,top=y+(slot.y-y)*p,grow=p;
  if(aroundLeaf){
    // Use the margin beyond x=440 to pass the evicted Final turn.
    // The rightmost block leads down the gap and reaches the farthest slot.
    const lane=445,down=slot.y-y;
    // Stagger the turns so neighboring blocks clear each corner.
    const stagger=(j-(packets.length-1)/2)*0.1*p*(1-p);
    const distance=(lane-x+down+lane-slot.x)*(p+stagger);
    const vertical=distance-(lane-x);
    left=lane-Math.max(-vertical,0,vertical-down);
    top=y+Math.min(down,Math.max(0,vertical));
    grow=Math.max(0,vertical-down)/(lane-slot.x);
  }
  b.setAttribute('x',left);
  b.setAttribute('y',top);
  b.setAttribute('width',10+(slot.width-10)*grow);
  b.setAttribute('height',8+(slot.height-8)*grow);
});
onFrame(p=>{
  root.dataset.animationProgress=String(p);
  progress=p;
  positionPackets();
  source.forEach(n=>n.style.opacity=String(1-.85*p));
})}

phone.addEventListener('change',layout);
const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:TITLE,intro:INTRO,scope:SCOPE,steps,render,transition});return{pause:()=>player.pause(),destroy:()=>{phone.removeEventListener('change',layout);player.destroy()}};};})();