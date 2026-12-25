(() => {
'use strict';const NAME='original-v2-pipeline-parallelism',NS='http://www.w3.org/2000/svg';
const el=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons[NAME]=async(root,context)=>{let visualCameraIndex=0;
if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified pipeline artwork/player required');const art=context.verifiedArtwork.cloneNode(true);if(art.getAttribute('viewBox')!=='0 -8 790 350')throw Error('Pipeline geometry changed');art.classList.add(NAME+'-art');art.setAttribute('role','img');art.setAttribute('aria-label','Original four-stage GPipe schedule and live saved activations');
const rs=[...art.querySelectorAll('rect')],ts=[...art.querySelectorAll('text')],cells=[];
for(let s=0;s<4;s++)for(let t=0;t<14;t++){const x=100+41*t,y=44+50*s,r=rs.find(n=>+n.getAttribute('x')===x&&+n.getAttribute('y')===y&&+n.getAttribute('width')===37);if(!r)throw Error('GPipe cell missing');const g=el('g',{'data-stage':s,'data-time':t});g.append(r);ts.filter(n=>+n.getAttribute('x')===x+18.5&&[y+18,y+34].includes(+n.getAttribute('y'))).forEach(n=>g.append(n));const retained=el('rect',{x:x+1.5,y:y+1.5,width:34,height:39,rx:1,fill:'none',stroke:'#1F407A','stroke-width':2.2,'stroke-dasharray':'3 2',visibility:'hidden'});g.append(retained);art.append(g);const f=t-s,b=13-s-t;cells.push({g,s,t,retained,kind:f>=0&&f<4?'F':b>=0&&b<4?'B':'idle',micro:f>=0&&f<4?f:b>=0&&b<4?b:null});}
const currentSlot = el('rect', {y: 40, width: 41, height: 201, rx: 2, fill: 'none', stroke: '#b45309', 'stroke-width': 2, 'aria-hidden': 'true'});
art.append(currentSlot);
function markSlot(completed) {
  currentSlot.setAttribute('visibility', completed ? 'visible' : 'hidden');
  if (completed) currentSlot.setAttribute('x', 98 + 41 * (completed - 1));
}
const sticky=el('g',{'aria-hidden':'true'});
const labelBackground = el('rect', {fill:'#fff'});
sticky.append(labelBackground);
ts.filter(t=>+t.getAttribute('x')===84).forEach(t=>{sticky.append(t.cloneNode(true));t.style.visibility='hidden';});art.append(sticky);
function pin() {
  if (!stageNode) return;
  // The Explore tab has no width while the reader views the static diagram.
  const scale = art.getBoundingClientRect().width / art.viewBox.baseVal.width;
  // Cover the stage padding and time headers while scrolling. Stop above the fill and drain brackets.
  const scrolled = scale > 0 && stageNode.scrollLeft > 0;
  const inset = scrolled ? Math.ceil(parseFloat(getComputedStyle(stageNode).paddingLeft) / scale) : 0;
  const top = scrolled ? art.viewBox.baseVal.y : 42;
  labelBackground.setAttribute('x', -inset);
  labelBackground.setAttribute('width', 99 + inset);
  labelBackground.setAttribute('y', top);
  labelBackground.setAttribute('height', scrolled ? 242 - top : 204);
  sticky.setAttribute('transform', `translate(${scale > 0 ? stageNode.scrollLeft / scale : 0},0)`);
}
const board=document.createElement('div');board.className=NAME+'-board';const live=[];for(let s=0;s<4;s++){const row=document.createElement('div'),label=document.createElement('strong');label.textContent=`GPU ${s} · saved activations`;row.append(label);const tiles=[];for(let m=0;m<4;m++){const tile=document.createElement('span');tile.textContent=`m${m+1}`;tile.dataset.activationStage=s;tile.dataset.micro=m;row.append(tile);tiles.push(tile);}board.append(row);live.push(tiles);}const proof=document.createElement('p');proof.className=NAME+'-proof';let stageNode=null,now=0,observer;
function camera(i){visualCameraIndex=i;root.dataset.visualCameraIndex=String(i);if(stageNode)stageNode.scrollLeft=Math.max(0,(118.5+41*Math.max(0,i-1))*art.getBoundingClientRect().width/790-stageNode.clientWidth/2);pin();}
const alive=(s,m,i)=>i>s+m&&i<=13-s-m;
const slotSummary=t=>cells.filter(c=>c.t===t).map(c=>`GPU ${c.s}: ${c.kind==='idle'?'idle':c.kind+' m'+(c.micro+1)}`).join('; ');
const retainedAt=i=>Array.from({length:4},(_,s)=>Array.from({length:4},(_,m)=>alive(s,m,i)?`m${m+1}`:null).filter(Boolean));
const idleCountAt=i=>Array.from({length:4},(_,s)=>cells.filter(c=>c.s===s&&c.t<i&&c.kind==='idle').length);
const slotDescriptions = [
  'GPU 0 finishes the forward pass for m1 and saves its activation. The dashed outline around that F cell stays until GPU 0 runs the matching backward pass.',
  'GPU 1 receives m1 while GPU 0 runs m2. Each stage keeps the activation from its own forward computation.',
  'The forward pass for m1 reaches GPU 2. GPU 3 still has no input, which accounts for the hatched cell in its row.',
  'GPU 3 receives m1 as GPU 0 finishes m4. All stages are busy in this column, and GPU 0 now holds an activation for every microbatch.',
  'GPU 0 has finished its forward work. It keeps all four outlined cells while m4 moves to GPU 1.',
  'GPU 2 runs m4. GPU 0 and GPU 1 are idle, but each still holds all four of its forward activations in memory.',
  'GPU 3 finishes the last forward pass, F m4. Every stage now holds all four activations. The first backward pass can start on GPU 3 in the next slot.',
  'GPU 3 runs B m4 and releases its matching activation. The m4 outline disappears on GPU 3. It stays on GPU 2 until GPU 2 runs B m4.',
  'GPU 2 receives the gradient for m4 and releases its activation after B m4. GPU 3 has already moved on to B m3.',
  'The m4 gradient reaches GPU 1. GPU 0 keeps its activation for m4 until it runs B m4 in the next slot.',
  'GPU 0 finally runs B m4 and releases its own activation for m4. In the same slot, GPU 3 finishes its backward work for m1 and has no activations left.',
  'GPU 3 idles after finishing its backward work. The remaining three stages each consume an activation as the backward wave moves upstream.',
  'Only GPUs 0 and 1 are still running backward. GPU 1 finishes m1, making its gradient available to GPU 0 for the final slot.',
  'GPU 0 finishes B m1 and the last dashed outline disappears. Each stage held all four activations at its peak and idled for six of the fourteen slots.'
];
const steps = [{label: 'Begin the pipeline', description: 'Each row is one stage and each column is one time slot. The orange frame will follow the active slot. GPipe runs all forward passes before any backward pass.'},
  ...slotDescriptions.map((description, index) => ({label: `Time slot ${index + 1}`, description}))];
let narrationIndex=0;const narratedSteps=steps;
(function(){const vb=art.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');art.append(fg);})();const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:'What stays in memory while the pipeline fills and drains?',intro:'Step through 14 time slots across 4 GPipe stages and 4 microbatches to see why each stage idles for 6 slots and retains all 4 activations.',scope:'The 4-stage (N_PP = 4), 4-microbatch (m = 4) GPipe schedule across 14 equal schematic time slots (t1–t14). Running all forward passes (slots 1–7) before any backward pass (slots 8–14) forces every stage to retain all 4 microbatch activations (m1–m4) until backward drains them, and leaves every stage idle for 2(N_PP − 1) = 6 of 14 slots (bubble fraction 3/7 ≈ 43%).',steps:narratedSteps,
render(i,{stage,details}){narrationIndex=i;now=i;markSlot(i);if(!stageNode){stageNode=stage;stage.classList.add(NAME+'-stage');stage.tabIndex=0;stage.append(art);stage.addEventListener('scroll',pin,{passive:true});details.append(board,proof);observer=new ResizeObserver(()=>camera(visualCameraIndex));observer.observe(stage);}root.dataset.animationProgress='0';for(const c of cells){c.g.style.opacity=c.t<i?'1':'.1';c.g.dataset.executed=String(c.t<i);c.retained.setAttribute('visibility',c.kind==='F'&&c.t<i&&alive(c.s,c.micro,i)?'visible':'hidden');}const active=[];for(let s=0;s<4;s++)for(let m=0;m<4;m++){const a=alive(s,m,i);live[s][m].textContent=`m${m+1}`;live[s][m].style.opacity='';live[s][m].dataset.live=String(a);live[s][m].setAttribute('aria-label',`GPU ${s}, microbatch ${m+1}: ${a?'activation retained':'no retained activation'}`);if(a)active.push([s,m]);}const tasks=i?slotSummary(i-1):'No completed slot';const ret=retainedAt(i),idl=idleCountAt(i);proof.textContent=`Last completed slot (${i} / 14): ${tasks}. Live activation counts [GPU 0..3]: [${ret.map(a=>a.length).join(', ')}] (${ret.map((a,s)=>`GPU ${s}: ${a.join(',')||'none'}`).join(' · ')}). Cumulative idle slots: [${idl.join(', ')}] of 6.`;root.dataset.originalState=JSON.stringify({activations:active,completedSlots:i});camera(i);},
transition({from,to,onFrame}){if(to!==from+1)return;camera(to);markSlot(to);const work=cells.filter(c=>c.t===to-1);for(const c of work){c.g.dataset.motionObject='true';if(c.kind!=='idle'){const tile=live[c.s][c.micro];tile.dataset.motionObject='true';tile.textContent=`m${c.micro+1} · ${c.kind==='F'?'saving':'consuming'}`;}}onFrame(p=>{root.dataset.animationProgress=String(p);work.forEach(c=>{c.g.style.opacity=String(.1+.9*p);if(c.kind!=='idle'){const tile=live[c.s][c.micro];tile.style.opacity=String(c.kind==='F'?.2+.8*p:1-.8*p);}});});}
});
return{pause:()=>player.pause(),destroy:()=>{observer?.disconnect();player.destroy();}};
};})();
