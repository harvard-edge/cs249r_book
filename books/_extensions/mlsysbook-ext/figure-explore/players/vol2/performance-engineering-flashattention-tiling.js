/* Scoped stateful extension of the inspected original artwork. */
(()=>{'use strict';const L={"title": "Why must online softmax rescale earlier tiles?", "intro": "Follow online softmax state across two K/V tiles to see how a higher maximum score rescales the running sum and accumulator on chip.", "scope": "Scalar worked example for one query tile across 2 K/V blocks: score blocks [1], [3] and value blocks [2], [6]. Preserves the HBM ↔ Registers / SRAM boundary; tracks running maximum m, denominator l = Σexp(s−m), and unnormalized accumulator a = Σexp(s−m)v.", "lanes": ["HBM · backing operands", "Registers / SRAM · working tile", "Retained online state", "HBM · final output"], "steps": [{"label": "Load query tile", "description": "Read the Q tile from HBM into Registers / SRAM along the top amber arrow and keep it resident on chip. Online state initializes the running maximum m to −∞, the normalization sum l to 0, and the output accumulator a to 0. No score matrix is allocated in HBM.", "cards": [[0, "Q · K/V block 1 · K/V block 2", "available"], [1, "Q resident", "compute"], [2, "m=−∞ · l=0 · a=0", "queue"]]}, {"label": "Consume first K/V block", "description": "Read the first key and its value (2) into the K/V tile. Block attention computes a score of 1 from the query and key. This first score sets m = 1, so its weight is exp(1−1) = 1. Online state now holds l = 1 and a = 2.", "cards": [[0, "Q · K/V blocks retained", "available"], [1, "Q + score [1], V [2] · temporary", "compute"], [2, "m=1 · l=1 · a=2", "queue"]]}, {"label": "Rescale and consume block 2", "description": "Read the second key and its value (6). Its score of 3 becomes the new maximum. The first score now has weight exp(1−3) instead of 1. Follow the feedback arrow: multiply the previous sum l and numerator a by exp(−2), then add the new weight (1) to l and the weighted value (6) to a.", "cards": [[0, "Q · K/V blocks retained", "available"], [1, "Q + score [3], V [6] · temporary", "compute"], [2, "α=0.135335 · m=3 · l≈1.135335 · a≈6.270671", "queue"]]}, {"label": "Normalize after the last block", "description": "After both blocks, divide the numerator by the sum of weights in the output tile. The result, (2 exp(−2) + 6) / (exp(−2) + 1) ≈ 5.523188, matches full softmax. The green arrow writes this output to HBM. No score matrix was written to HBM. Another query tile can require reading the same K/V tiles again.", "cards": [[0, "Backing operands retained", "available"], [1, "Temporary score tile released", "compute"], [1, "Output a/l = 5.523188", "compute"], [2, "m=3 · l≈1.14 · a≈6.27", "queue"], [3, "Output = 5.523188", "available"]]}], "guard": "Invariant: l = Σexp(s−m), a = Σexp(s−m)v over consumed blocks; final output a/l = 5.523188 matches exact full softmax without an HBM score matrix.", "calculation": {"scores": [1.0, 3.0], "values": [2.0, 6.0], "states": [{"m": 1.0, "l": 1.0, "a": 2.0, "alpha": 0.0, "out": 2.0}, {"m": 3.0, "l": 1.1353352832366128, "a": 6.270670566473226, "alpha": 0.1353352832366127, "out": 5.52318831191153}], "direct": 5.523188311911531}};window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v2-performance-engineering-flashattention-tiling"]=async(root,context)=>{
if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified artwork/shared player required');
root.classList.add("original-v2-performance-engineering-flashattention-tiling");const make=(tag,cls,text)=>{const n=document.createElement(tag);n.className=cls;if(text!=null)n.textContent=text;return n;};
const transfers=[[0, 1, "Read K/V block 1"], [1, 2, "Rescale l AND a \u00b7 add score 3 / value 6"], [2, 3, "Normalize a/l \u2192 final output write"]];const board=make('div','v2b-board'),lanes=L.lanes.map((label,i)=>{const lane=make('section','v2b-lane');lane.dataset.lane=i;lane.append(make('h5','',label));const content=make('div','v2b-content');lane.append(content);board.append(lane);return content;});
const invariant=make('p','v2b-invariant',L.guard);const reference=make('details','v2b-reference');reference.append(make('summary','','Inspect original complete diagram'));const art=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';const source=make('div','v2b-source');source.setAttribute('aria-label','Original diagram with changing values');source.append(art);const overlay=document.createElementNS(NS,'g');art.append(overlay);reference.append(board);let mounted=false;
const positions=[[[120, 190], [400, 190]], [[400, 190], [400, 355]], [[560, 355], [120, 415]]];
const stateText=art.querySelector('text[x="400.0"][y="360.0"]');
const outputTile=art.querySelector('text[x="560.0"][y="360.0"]');
const feedback=art.querySelector('path[d="M350,355 H330 V260 H350"]');
const readArrow=art.querySelector('path[d="M190,185 H350"]');
const writeLabel=art.querySelector('text[x="340"][y="484"]');
const writeArrow=art.querySelector('path[stroke="#16a34a"]');
for(const node of [stateText,writeLabel,writeArrow,art.querySelector('text[x="485"][y="65"]')]){
  node.setAttribute('data-mlsys-keep','');
}
stateText.setAttribute('y','366');
stateText.setAttribute('font-size','10.5');
function liveArt(index){
  overlay.replaceChildren();
  art.dataset.liveState=String(index);
  const final=index===3;
  const state=index===0 ? {m:-Infinity,l:0,a:0} : L.calculation.states[index===1?0:1];
  stateText.textContent=index<2 ? ['m=−∞ l=0 a=0','m=1 l=1 a=2'][index]
    : 'm=3 l≈'+state.l.toFixed(2)+' a≈'+state.a.toFixed(2);
  stateText.dataset.maximum=String(state.m);
  stateText.dataset.normalization=String(state.l);
  stateText.dataset.accumulator=String(state.a);
  const stHead=document.createElementNS(NS,'text');
  Object.entries({x:400,y:344,'text-anchor':'middle','font-size':11,'font-weight':700,fill:'#007A87'}).forEach(([k,v])=>stHead.setAttribute(k,v));
  stHead.textContent='Online state';
  overlay.append(stHead);
  outputTile.setAttribute('y',final?'344':'360.0');
  if(final){
    const quotient=outputTile.cloneNode(false);
    quotient.setAttribute('y',stateText.getAttribute('y'));
    quotient.setAttribute('font-size',stateText.getAttribute('font-size'));
    quotient.textContent='a/l='+state.out.toFixed(6);
    overlay.append(quotient);
  }
  const out=art.querySelector('text[x="120.0"][y="415.0"]');
  out.textContent=final?state.out.toFixed(6):'Output not written';
  out.setAttribute('font-size','11');
  const tile=art.querySelector('text[x="400.0"][y="190.0"]');
  tile.textContent=['K/V not loaded','K₁, V₁=2','K₂, V₂=6','K/V released'][index];
  tile.setAttribute('font-size','11');
  const block=art.querySelector('text[x="485.0"][y="265.0"]');
  block.textContent=['Block attention','Block attention · score = 1','Block attention · score = 3','Block attention'][index];
  for(const node of [writeArrow,writeLabel]) node.style.opacity=final?'1':'.22';
  // Reuse the verified SVG's namespaced arrowhead along with its stroke.
  for(const attr of ['stroke','marker-end']){
    if(index===2) feedback.style.setProperty(attr,readArrow.getAttribute(attr));
    else feedback.style.removeProperty(attr);
  }
  feedback.toggleAttribute('data-mlsys-focus',index===2);
  const frame=(x,y,w,h,stroke='#d97706')=>{
    const r=document.createElementNS(NS,'rect');
    Object.entries({x,y,width:w,height:h,rx:4,fill:'none',stroke,'stroke-width':2.5,'data-mlsys-focus':''}).forEach(([k,v])=>r.setAttribute(k,v));
    overlay.append(r);
  };
  if(index===0){
    frame(498,98,124,54);frame(340,328,120,54);
  }else if(index===1||index===2){
    frame(348,158,104,54);frame(348,238,274,44);frame(340,328,120,54);
  }else if(final){
    frame(498,328,124,54,'#16a34a');frame(48,388,144,44,'#16a34a');
  }
}

function endpoint(index){board.querySelectorAll('.v2b-packet').forEach(n=>n.remove());liveArt(index);root.dataset.state=String(index);lanes.forEach(l=>l.replaceChildren());for(const [lane,text,kind]of L.steps[index].cards){const card=make('div','v2b-card v2b-'+kind,text);card.dataset.motionObject='true';card.dataset.identity=text;lanes[lane].append(card);}board.style.opacity='1';board.style.transform='none';root.dataset.animationProgress='1';}
const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:L.title,intro:L.intro,scope:L.scope,steps:L.steps,render(index,{stage,details}){if(!mounted){stage.append(source);details.append(board,invariant);mounted=true;}endpoint(index);},transition({from,to,onFrame}){if(to!==from+1)return;root.dataset.pending=String(to);if(to===2){overlay.replaceChildren();const packet=document.createElementNS(NS,'g');packet.dataset.motionObject='true';packet.setAttribute('data-mlsys-keep','');const r=document.createElementNS(NS,'rect');Object.entries({x:-57,y:-15,width:114,height:30,fill:'#fff7ed',stroke:'#d97706'}).forEach(([k,v])=>r.setAttribute(k,v));const t=document.createElementNS(NS,'text');Object.entries({x:0,y:4,'text-anchor':'middle','font-size':10,fill:'#7c2d12'}).forEach(([k,v])=>t.setAttribute(k,v));packet.append(r,t);overlay.append(packet);onFrame(p=>{root.dataset.animationProgress=String(p);const reading=p<.5,q=reading?p*2:(p-.5)*2;packet.setAttribute('transform',reading?`translate(${120+280*q},190)`:`translate(400,${190+165*q})`);t.textContent=reading?'Read K/V block 2':'Rescale l AND a · consume';packet.dataset.operation=reading?'block2-read':'rescale-consume';});return;}const transfer=transfers[Math.max(0,to-1)],pos=positions[Math.max(0,to-1)];overlay.replaceChildren();const packet=document.createElementNS(NS,'g');packet.dataset.motionObject='true';packet.setAttribute('data-mlsys-keep','');const rect=document.createElementNS(NS,'rect');Object.entries({x:-77,y:-20,width:154,height:40,rx:3,fill:'#fff7ed',stroke:'#d97706','stroke-width':2}).forEach(([k,v])=>rect.setAttribute(k,v));const label=document.createElementNS(NS,'text');Object.entries({x:0,y:-3,'text-anchor':'middle','font-size':10,fill:'#7c2d12'}).forEach(([k,v])=>label.setAttribute(k,v));label.textContent=transfer[2].slice(0,27);const pending=document.createElementNS(NS,'text');Object.entries({x:0,y:12,'text-anchor':'middle','font-size':10,fill:'#7c2d12'}).forEach(([k,v])=>pending.setAttribute(k,v));pending.textContent='in flight · not committed';packet.append(rect,label,pending);overlay.append(packet);onFrame(p=>{root.dataset.animationProgress=String(p);packet.setAttribute('transform',`translate(${pos[0][0]+(pos[1][0]-pos[0][0])*p},${pos[0][1]+(pos[1][1]-pos[0][1])*p})`);});}});
return{pause:()=>player.pause(),destroy:()=>player.destroy()};};})();
