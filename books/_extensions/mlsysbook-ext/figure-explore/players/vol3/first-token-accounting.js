/* Original figure reviewed; redesigned causal geometry. Shared player owns time. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v3-vol3-first-token-accounting"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and player required');
 const NS='http://www.w3.org/2000/svg', make=(t,a={},v)=>{const n=document.createElementNS(NS,t);for(const[k,x]of Object.entries(a))n.setAttribute(k,x);if(v!==undefined)n.textContent=v;return n};
 root.classList.add('v3b-mechanism');const canvas=document.createElement('div');canvas.className='v3b-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Mechanism diagram; scroll horizontally to inspect all lanes, or use Expand.');
 let svg;
 const cue=document.createElement('p');cue.className='v3b-cue';cue.textContent='Schematic state transitions; playback speed is not measured time. On a narrow screen, swipe the diagram or use Expand.';
 const readout=document.createElement('p');readout.className='v3b-readout';
 const LANES=[["Service", 35], ["Client", 145], ["Accounting", 245]];
 const palette={compute:['#e0f2fe','#0284c7'],memory:['#dcfce7','#16a34a'],system:['#f3e8ff','#7c3aed'],tool:['#fef3c7','#d97706'],fault:['#fee2e2','#dc2626'],neutral:['#f8fafc','#94a3b8']};
 const box=(id,x,y,w,label,kind='neutral',h=38)=>({id,x,y,w,h,label,kind});
 const RESULTS=[
  "Service state: request in transit to admission queue · Server prefill: not started · Client TTFT: open · Client tokens received: 0 / 3.",
  "Service state: admitted from queue · Server prefill: starting · Client TTFT: open (includes queue wait) · Client tokens received: 0 / 3.",
  "Service state: initial logits ready · Server prefill: complete · Client TTFT: open (sampling + delivery pending) · Client tokens received: 0 / 3.",
  "Service state: token A sampled from initial logits (0 decode passes used) · Client TTFT: open · Client tokens received: 0 / 3.",
  "Service state: A delivered; K − 1 = 2 decode passes remain · Client TTFT: closed on A arrival · Client tokens received: 1 / 3 (A).",
  "Service state: Pass 2 generated token B (buffered at server) · Decode passes run: 1 / 2 · Client tokens received: 1 / 3 (A).",
  "Service state: Pass 3 generated token C (buffered with B) · Decode passes run: 2 / 2 · Client tokens received: 1 / 3 (A).",
  "Service state: buffered chunk flushed · Decode passes run: 2 / 2 · Client tokens received: 3 / 3 (A, then B + C in 1 chunk)."
 ];
 function model(i){let boxes=[box('request',145,35,95,i<1?'Queue':'Admitted','neutral'),box('ttft',145,245,260,i<4?'Client TTFT: open':'Client TTFT: closed','system')];if(i>=1)boxes.push(box('prefill',250,35,145,i>=2?'Initial logits':'Prompt prefill','compute'));if(i>=3)boxes.push(box('A',i>=4?410:410,i>=4?145:35,70,'A','memory'));if(i>=5)boxes.push(box('B',i>=7?500:500,i>=7?145:35,70,'B','compute'));if(i>=6)boxes.push(box('C',i>=7?580:580,i>=7?145:35,70,'C','compute'));return{boxes,notes:[[145,315,'A comes from initial logits; B and C require later passes.']],result:RESULTS[i],invariant:'first token counted once'};}
 const steps=[["Request sent", "The client sends 1 request across the network toward the service queue. Client TTFT opens at send time while 0 of K = 3 output tokens have arrived."], ["Request admitted", "When admission completes, the request leaves the service queue to start prompt prefill. Queue waiting belongs to client TTFT, not server prefill."], ["Initial logits ready", "When prompt prefill completes, initial logits are available at the server. The server prefill interval ends here, while client TTFT stays open."], ["First token sampled", "When sampling completes, token 1 (output A) is drawn from the initial prefill logits at the service without a separate decode pass; delivery is still pending."], ["First token delivered", "When delivery completes, the client receives token 1 (A) and its TTFT bracket closes, leaving K − 1 = 2 remaining tokens for subsequent decode passes."], ["Generate later token B", "Pass 2, the first decode pass after prefill, produces output token 2 (B). The service buffers B while the client still has only A."], ["Generate later token C", "Pass 3, the second decode pass after prefill, produces output token 3 (C). The service buffers C with B before sending the chunk."], ["Deliver buffered chunk", "When chunk delivery completes, the client receives tokens B and C together in 1 buffered chunk, so arrival times do not identify their 2 separate server generation passes."]].map(([label,description])=>({label,description}));
 let currentNodes=new Map(), currentScene=null;
 const template=context.verifiedArtwork.cloneNode(true);let overlay;
 function rect(x,y){const n=[...svg.querySelectorAll('rect')].find(n=>Number(n.getAttribute('x'))===x&&Number(n.getAttribute('y'))===y);if(!n)throw Error('Unreviewed original rectangle '+x+','+y);return n;}
 function text(value,y,optional=false){const n=[...svg.querySelectorAll('text')].find(n=>n.textContent===value&&(y===undefined||Number(n.getAttribute('y'))===y));if(!n&&!optional)throw Error('Unreviewed original label '+value);return n;}
 const chip=(id,cx,cy,label,kind='neutral',w=28,h=20)=>({id,x:cx-w/2,y:cy-h/2,w,h,label,kind});
 const bar=(id,x,y,w,h,kind)=>({id,x,y,w,h,label:'',kind,bar:true});
 function scene(i){
 // Match the completed prefill's work bar over the background and label.
 const completed=1-(1-.12)*(1-.36);
 if(i>=4)text('Sample 1').setAttribute('opacity',1-.36);
 const stages=[[360,55,3],[440,170,4],[450,55,5],[525,55,6],[615,170,7]];
 for(const[x,y,start]of stages){
  const hasBar=y===55&&x>=450;
  rect(x,y).setAttribute('fill-opacity',i===start?1:i>start&&!hasBar?completed:.12);
 }
 text('Token 1').setAttribute('opacity',i>=4?0:.35);text('Tokens 2 … K').setAttribute('opacity',i>=7?0:.35);
 text('Initial logits').setAttribute('opacity',i>=2?1:.3);
 text('… Pass K').textContent='Pass 3';
 rect(210,55).setAttribute('fill-opacity',.12);const items=[bar('prefill-work',210,55,i>=2?150:0,45,'compute'),bar('passB-work',450,55,i>=5?60:0,45,'compute'),bar('passC-work',525,55,i>=6?75:0,45,'compute')];
 if(i>=3)items.push(chip('A',i>=4?475:395,i>=4?185:137,'A','memory'));
 if(i>=5)items.push(chip('B',i>=7?642.5:480,i>=7?185:137,'B','compute'));
 if(i>=6)items.push(chip('C',i>=7?682.5:562.5,i>=7?185:137,'C','compute'));
 if(i<4)items.push(chip('request',i===0?175:i<3?285:395,35,i===0?'request':i<2?'prefill':i<3?'logits':'sampled','neutral',60,16));
 const ttft=make('text',{x:280,y:281,'text-anchor':'middle',class:'v3b-live-text','data-object':'ttft-status',style:'font-size:11px;font-weight:700;fill:'+(i>=4?'#15803d':'#6d28d9')},i>=4?'closed after A delivery':'open: first delivery pending');overlay.append(ttft);
 return{items,focus:i>=5?(i>=6?'C':'B'):i>=3?'A':'request',cue:i>=4?'Client has A; later passes and delivery remain separate.':'Service progress does not close client TTFT.'};
}
 function route(from,to,id){if(id==='A'&&to===4)return[[395,137],[430,137],[430,185],[475,185]];if(id==='B'&&to===7)return[[480,137],[510,137],[510,155],[600,155],[600,185],[642.5,185]];if(id==='C'&&to===7)return[[562.5,137],[600,137],[600,185],[662.5,185],[682.5,185]];return null;}
 function draw(item){const [fill,stroke]=palette[item.kind];const g=make('g',{'data-object':item.id,transform:`translate(${item.x} ${item.y})`});g.append(make('rect',{width:item.w,height:item.h,rx:item.bar?0:2,fill,'fill-opacity':item.bar?.36:1,stroke:item.bar?'none':stroke,'stroke-width':1}));if(item.label)g.append(make('text',{x:item.w/2,y:item.h/2+4,'text-anchor':'middle',class:'v3b-label',style:'font-size:'+Math.min(11,item.h-2)+'px'},item.label));overlay.append(g);currentNodes.set(item.id,g);return g;}
 function follow(item){if(!item)return;const vb=svg.viewBox.baseVal,scale=svg.getBoundingClientRect().width/vb.width;canvas.scrollLeft=Math.max(0,(item.x+item.w/2)*scale-canvas.clientWidth/2);if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,(item.y+item.h/2-vb.y)*scale-canvas.clientHeight/2);}
 function paint(i){svg=template.cloneNode(true);svg.classList.add('v3b-original-art');svg.setAttribute('role','img');svg.setAttribute('aria-label',"When does the first token become visible?"+' Original artwork with live identity/state overlays');canvas.replaceChildren(svg);overlay=make('g',{'data-live-overlay':'true'});svg.append(overlay);currentNodes=new Map();const m=model(i),s=scene(i);(function(s){const vb=s.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),bg=[...s.children].find(n=>n.localName==='rect'&&n.getAttribute('fill')==='#ffffff'&&(+n.getAttribute('x')||0)===0&&(+n.getAttribute('y')||0)===0);if(bg){bg.setAttribute('y',String(vb[1]));bg.setAttribute('width',String(vb[2]));bg.setAttribute('height',String(vb[3]));}if(!s.querySelector('[data-mlsys-focus]')){const fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');s.insertBefore(fg,s.lastElementChild||null);}})(svg);s.items.forEach(draw);
 // The active pass has a solid fill already. Keep its work bar from tinting the label.
 if(i===5||i===6)currentNodes.get(i===5?'passB-work':'passC-work').setAttribute('opacity',0);
 currentScene=s;readout.textContent=m.result;root.dataset.mechanismState=String(i);root.dataset.objects=JSON.stringify(s.items.map(b=>b.id));root.dataset.facts=JSON.stringify(m);root.dataset.invariant=m.invariant||'';root.dataset.originalViewBox=template.getAttribute('viewBox');root.dataset.originalChildCount=String(template.children.length);const focus=s.items.find(x=>x.id===s.focus)||s.items[0];cue.textContent=(s.cue||'')+' Live committed state: '+steps[i].label+'. Swipe the original diagram or use Expand.';if(focus)follow(focus);else{canvas.scrollLeft=0;canvas.scrollTop=0;}return s;}
 function render(i,{stage,details}){if(!canvas.isConnected){stage.append(canvas);details.append(cue,readout);}paint(i);if(!details.querySelector('.v3-original-guard')){const p=document.createElement('p');p.className='v3-original-guard';p.textContent="Client TTFT includes transit, queueing, prefill, sampling, and first-token delivery. This schematic does not equate server prefill with TTFT or infer accelerator timing from client chunks.";details.append(p);}}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=currentScene,old=new Map(a.items.map(x=>[x.id,x]));
 // Build the destination on a detached verified clone to obtain its live geometry,
 // then restore source DOM and committed facts while the shared clock moves objects.
 const sourceSvg=svg,sourceOverlay=overlay,sourceNodes=currentNodes,sourceCue=cue.textContent;const destinationSvg=template.cloneNode(true);svg=destinationSvg;overlay=make('g');svg.append(overlay);const b=scene(to);svg=sourceSvg;overlay=sourceOverlay;currentNodes=sourceNodes;
 const movements=[];for(const target of b.items){const source=old.get(target.id);let n=currentNodes.get(target.id);if(!n){n=draw({...target,label:target.label});n.setAttribute('opacity',0);}movements.push({n,source,target,route:route(from,to,target.id)});n.dataset.motionObject='true';}
 const active=b.items.find(t=>{const s=old.get(t.id);return s&&(s.x!==t.x||s.y!==t.y||s.w!==t.w);})||b.items.find(t=>!old.has(t.id))||b.items.find(t=>t.id===b.focus);
 if(to===7)text('Tokens 2 … K').setAttribute('opacity',0);
 cue.textContent='Pending action: '+steps[to].label+'. '+(a.cue||'');
 onFrame(p=>{root.dataset.animationProgress=String(p);for(const{n,source,target,route}of movements){if(source){let x=source.x+(target.x-source.x)*p,y=source.y+(target.y-source.y)*p;if(route){const q=p*(route.length-1),k=Math.min(route.length-2,Math.floor(q)),f=q-k;x=route[k][0]+(route[k+1][0]-route[k][0])*f-target.w/2;y=route[k][1]+(route[k+1][1]-route[k][1])*f-target.h/2;}n.setAttribute('transform',`translate(${x} ${y})`);n.querySelector('rect').setAttribute('width',source.w+(target.w-source.w)*p);}else n.setAttribute('opacity',String(p));}if(active){const track=movements.find(m=>m.target.id===active.id),matrix=track?.n.transform.baseVal.consolidate()?.matrix,r=track?.n.querySelector('rect');if(matrix&&r)follow({x:matrix.e,y:matrix.f,w:Number(r.getAttribute('width')),h:Number(r.getAttribute('height'))});}readout.textContent=model(from).result+' Destination state remains pending until the movement completes.';});}
 const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:"When does the first token become visible?",intro:"Trace 1 request producing K = 3 output tokens (A, B, and C) to separate server prefill from client time to first token and buffered chunk delivery.",scope:"Original service-and-client timeline with K = 3 illustrative output tokens (A, B, and C): 1 initial token from prefill logits plus K − 1 = 2 subsequent decode passes. Horizontal distances and playback durations are schematic.",steps,render,transition});
 // The shared player rebuilds option text during moves. Keep full narration titles.
 const sequence=root.querySelector('.mlsys-original-sequence select');
 if(!sequence)return player;
 const shortLabels=new Map([[steps[5].label,'Generate B'],[steps[6].label,'Generate C'],[steps[7].label,'Deliver chunk']]);
 function shortenOptions(){
  for(const option of sequence.options){
   const title=option.textContent.split(' · ').pop();
   if(shortLabels.has(title))option.textContent=option.textContent.replace(title,shortLabels.get(title));
  }
 }
 shortenOptions();
 const observer=new MutationObserver(shortenOptions);
 observer.observe(sequence,{childList:true,subtree:true});
 const destroy=player.destroy;
 player.destroy=()=>{observer.disconnect();destroy();};
 return player;
};})();
