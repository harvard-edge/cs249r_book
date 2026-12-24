/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v2-node-pcie-numa"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v2-node-pcie-numa");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"Which transfers bypass PCIe roots and which cross the inter-socket NUMA link?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 add('path',{d:`M${(vb.x+W*.08).toFixed(1)},${(vb.y+H*.08).toFixed(1)}h${(W*.84).toFixed(1)}v${(H*.84).toFixed(1)}h-${(W*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''});
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const panHint=document.createElement('p');panHint.className='numa-pan-hint';panHint.textContent='Scroll across the diagram to inspect both sockets.';
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const steps=[{"label": "Inspect the 2 NUMA domains", "description": "The 8-GPU server splits host I/O across 2 NUMA domains: CPU 0 roots GPUs G0–G3 and HCAs N0–N3, while CPU 1 roots GPUs G4–G7 and HCAs N4–N7."}, {"label": "Route GPU collectives over NVSwitch", "description": "Follow the bottom NVSwitch path from G0 to G6. The GPUs belong to different NUMA domains, but their NVLink traffic bypasses both PCIe roots and the inter-socket link."}, {"label": "Load from pinned DRAM inside NUMA 0", "description": "A dataloader worker bound to CPU 0 streams batches from a pinned buffer in Host DRAM 0 through CPU 0's root complex and local PCIe switch into G0, staying inside NUMA domain 0."}, {"label": "Stream GPUDirect RDMA under one switch", "description": "Inter-node AllReduce traffic entering HCA N0 routes peer-to-peer through the shared PCIe switch directly into G0, avoiding host DRAM copies and CPU root traversal."}, {"label": "Trace the remote DRAM read", "description": "When a worker stages G0's batch in Host DRAM 1, the payload crosses the dashed socket link on its way to CPU 0 and G0. It can contend with other traffic on that link."}, {"label": "Align placement to NUMA affinity", "description": "Binding workers, pinned DRAM buffers, HCAs (N0–N3 / N4–N7), and GPUs (G0–G3 / G4–G7) inside each NUMA domain keeps ingestion local while NVSwitch carries GPU-to-GPU collectives. Local PCIe paths are still shared with gradient and checkpoint traffic, so the gain in sustained ingestion should be measured."}];

 const dom0=add('rect',{x:20,y:44,width:352,height:192,rx:5,fill:'#1F407A','fill-opacity':'.06',stroke:'#1F407A','stroke-width':2,visibility:'hidden'});
 const dom1=add('rect',{x:388,y:44,width:352,height:192,rx:5,fill:'#7C3AED','fill-opacity':'.06',stroke:'#7C3AED','stroke-width':2,visibility:'hidden'});
 const nvswHi=add('rect',{x:34,y:244,width:692,height:28,rx:4,fill:'#16A34A','fill-opacity':'.08',stroke:'#16A34A','stroke-width':2,visibility:'hidden'});
 const pathLine=add('path',{fill:'none',stroke:'#16A34A','stroke-width':3.5,'stroke-linecap':'round','stroke-linejoin':'round','stroke-dasharray':'7 4',visibility:'hidden'});
 const pkt=add('circle',{r:6.5,fill:'#16A34A',stroke:'#fff','stroke-width':2,'data-motion-object':'true',visibility:'hidden'});
 // The translated legend has a baseline at 334 and uses 13-unit type.
 const callout=add('text',{x:385,y:356,'text-anchor':'middle','font-size':13,'font-weight':'700',fill:'#1F407A',stroke:'#fff','stroke-width':3.5,'paint-order':'stroke','data-mlsys-keep':''},'');
 let lastNote;
 function showNote(note){
  if(note===lastNote)return;
  lastNote=note;
  callout.textContent=note;
  const limit=W-40;
  let height=374;
  if(callout.getComputedTextLength()>limit){
   callout.textContent='';
   let line=mk('tspan',{x:385});
   callout.append(line);
   for(const word of note.split(' ')){
    const prev=line.textContent;
    line.textContent=prev?prev+' '+word:word;
    if(prev && line.getComputedTextLength()>limit){
     line.textContent=prev;
     line=mk('tspan',{x:385,dy:18},word);
     callout.append(line);
     height+=18;
    }
   }
  }
  vb.height=height;
 }
 // Follow the same link segments as the chapter art, leaving equipment labels clear.
 const topology=svg.querySelector('g[transform]');
 for(const shape of [dom0,dom1,nvswHi,pathLine,pkt]) shape.setAttribute('transform',topology.getAttribute('transform'));
 const socketLink=topology.querySelector('line[x1="356"][x2="404"]');
 const equipment=[...topology.querySelectorAll('rect')]
  .filter(rect=>[60,64,140,196].includes(rect.y.baseVal.value))
  .map(rect=>({x:rect.x.baseVal.value,y:rect.y.baseVal.value,width:rect.width.baseVal.value,height:rect.height.baseVal.value}));
 function insideEquipment(x,y){
  return equipment.some(b=>x>b.x && x<b.x+b.width && y>b.y && y<b.y+b.height);
 }
 const routes={
  1:{pts:[[52.5,222],[52.5,248],[584.5,248],[584.5,222]],links:"M52.5 222V248H584.5V222",color:'#16A34A',label:'NVSwitch path: G0 ↔ NVLink fabric ↔ G6 (0 PCIe / 0 socket hops)'},
  2:{pts:[[84,82],[253,82],[253,122],[114,122],[114,154],[52.5,154],[52.5,209]],links:"M132 82H150 M253 104V122H114V140 M52.5 168V196",color:'#1F407A',label:'Local NUMA 0 ingest: DRAM 0 → CPU 0 → PCIe switch → G0'},
  3:{pts:[[134.5,209],[134.5,163.5],[52.5,163.5],[52.5,209]],links:"M134.5 196V163.5H52.5V196",color:'#1F407A',label:'GPUDirect RDMA: HCA N0 → shared PCIe switch → G0 (bypasses CPU/DRAM)'},
  4:{pts:[[676,82],[507,82],[253,82],[253,122],[114,122],[114,154],[52.5,154],[52.5,209]],links:"M628 82H610 M253 104V122H114V140 M52.5 168V196",color:'#DC2626',label:'Remote DRAM: DRAM 1 → CPU 1 → Socket link → CPU 0 → PCIe → G0'}
 };
 const readouts=[
  'Each NUMA domain has a CPU, host DRAM, two schematic PCIe switches, four GPUs, and four HCAs. The two domains share the eight-GPU NVSwitch fabric.',
  'GPU-to-GPU collective (G0 ↔ G6): uses NVSwitch full-bisection NVLink fabric; 0 PCIe root traversals',
  'NUMA-local host read (DRAM 0 → G0): stays inside NUMA domain 0; 0 inter-socket link crossings',
  'Peer-to-peer RDMA (N0 → G0): turns around inside local PCIe switch; 0 host DRAM copies',
  'Remote host read (DRAM 1 → G0): crosses the socket link once. The effect on ingestion depends on link load and whether input delivery limits the job.',
  'Candidate placement: group the dataloader, DRAM, HCA, and GPU by socket. Compare sustained ingestion with the remote placement under the same workload.'
 ];
 function paint(from,to,p){
  const idx=p<1?from:to,moving=from!==to&&p<1;
  dom0.setAttribute('visibility',(idx===0||idx===2||idx===5)?'visible':'hidden');
  dom1.setAttribute('visibility',(idx===0||idx===5)?'visible':'hidden');
  nvswHi.setAttribute('visibility',(idx===1||idx===5)?'visible':'hidden');
  const r=moving?routes[to]:routes[idx];
  // Recolor the printed socket link so its dash pattern stays intact.
  socketLink.style.stroke=r===routes[4]?r.color:'';
  if(r){
   pathLine.setAttribute('visibility','visible');
   pathLine.setAttribute('d',r.links);
   pathLine.setAttribute('stroke',r.color);
   pkt.setAttribute('fill',r.color);
   const q=from!==to&&routes[to]?p:1,[x,y]=routePt(r.pts,q);
   pkt.setAttribute('visibility',moving && !insideEquipment(x,y)?'visible':'hidden');
   pkt.setAttribute('cx',x);pkt.setAttribute('cy',y);
   showNote(r.label);
  }else{
   pathLine.setAttribute('visibility','hidden');pkt.setAttribute('visibility','hidden');
   showNote(idx===0?'2 NUMA domains (4 GPUs + 4 HCAs each) above shared 8-GPU NVSwitch':'Local placement: PCIe/DRAM per socket + NVSwitch across all 8 GPUs');
  }
  readout.textContent=readouts[idx];
  invariant.textContent='Placement invariant: NVSwitch unifies GPU-to-GPU bandwidth, but host DRAM and NIC paths remain partitioned by CPU socket and PCIe switch.';
  root.dataset.values=JSON.stringify({step:idx,numa_domains:2,gpus:8,cross_socket:idx===4});
 }

 return window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"Which transfers bypass PCIe roots and which cross the inter-socket NUMA link?",
  intro:"Compare NVSwitch GPU traffic against local PCIe paths and cross-socket NUMA transfers across the 2 CPU domains of an 8-GPU node.",
  scope:"Dual-socket 8-GPU node topology: 2 NUMA domains (CPU 0 owns G0\u2013G3 and N0\u2013N3; CPU 1 owns G4\u2013G7 and N4\u2013N7 across 2 schematic PCIe switches per socket) plus an all-to-all NVSwitch fabric across all 8 GPUs. Storage drives also connect through PCIe but are not shown.",
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(panHint,canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
};})();
