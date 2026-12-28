/* Original figure reviewed; redesigned causal geometry. Shared player owns time. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v3-vol3-index-invalidation"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and player required');
 const NS='http://www.w3.org/2000/svg', make=(t,a={},v)=>{const n=document.createElementNS(NS,t);for(const[k,x]of Object.entries(a))n.setAttribute(k,x);if(v!==undefined)n.textContent=v;return n};
 root.classList.add('v3b-mechanism');const canvas=document.createElement('div');canvas.className='v3b-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Mechanism diagram; scroll horizontally to inspect all lanes, or use Expand.');
 let svg;
 const cue=document.createElement('p');cue.className='v3b-cue';cue.textContent='Schematic state transitions; playback speed is not measured time. On a narrow screen, swipe the diagram or use Expand.';
 const readout=document.createElement('p');readout.className='v3b-readout';
 const LANES=[["Synchronous", 25], ["Unchecked async", 100], ["Guarded async", 175], ["Source / worker", 270]];
 const palette={compute:['#e0f2fe','#0284c7'],memory:['#dcfce7','#16a34a'],system:['#f3e8ff','#7c3aed'],tool:['#fef3c7','#d97706'],fault:['#fee2e2','#dc2626'],neutral:['#f8fafc','#94a3b8']};
 const box=(id,x,y,w,label,kind='neutral',h=38)=>({id,x,y,w,h,label,kind});
 const comparison='In the original r18 comparison, the synchronous write completes and affected queries can return r18, and the unchecked index begins serving r18 entries.';
 const cost='During the refresh, queries received a direct read or a partial result. Background workers still had to rebuild the index.';
 function model(i){const boxes=[box('sync',145,25,430,i===0?'Serves r17':i<4?'Write blocked · affected queries held':'Serves r18','memory'),box('unsafe',145,100,430,i===0?'Serves r17':i<4?'r17 admitted as current':'Serves r18',i>0&&i<4?'fault':'memory'),box('safe',145,175,430,i===0?'Serves r17':i<6?'Old entries excluded · direct read / partial':'Serves r19 · current published','memory'),box('source',145,270,155,'Guarded source '+(i===0?'r17':i<3?'r18':'r19'),'system')];if(i>=2)boxes.push(box('querySync',585,25,150,i<4?'Affected query held':'Query: r18','neutral'),box('queryUnsafe',585,100,150,i<4?'Query: r17|as current':'Query: r18',i<4?'fault':'memory'),box('querySafe',585,175,150,i<6?'Direct read|or partial':'Query: r19','memory'));if(i>=1)boxes.push(box('worker18',i>=4?530:325,270,180,i>=4?'r18 rejected':i===3?'r18 superseded':'Worker r18',i>=4?'fault':'compute'));if(i>=5)boxes.push(box('worker19',325,270,180,i>=6?'r19 published':'Worker r19 ready','compute'));const results=['Step 1 readout | Source: r17 | Synchronous re-index serves r17 | Background re-index with no generation check (unchecked) serves r17 | Background re-index with exclusion (guarded) serves r17.','Step 2 readout | Source commits r18 | Synchronous: write blocked and affected queries held until r18 entries are ready | Unchecked async: still admits stale r17 | Guarded async: excludes r17 entries.','Step 3 readout | Query during refresh | Synchronous: the index holds affected queries until r18 entries are ready | Unchecked async: returns stale r17 as current | Guarded async: serves direct read or explicit partial result.','Step 4 readout | The source commits r19 in the background re-index with exclusion | In-flight r18 worker is superseded by generation r19; old entries stay excluded.','Step 5 readout | Superseded worker r18 finishes | publish-if-current rejects r18 (r18 != r19) so stale vectors cannot overwrite generation r19. '+comparison,'Step 6 readout | The background worker finishes rebuilding the index for r19.','Step 7 readout | Guarded async: publish-if-current verifies r19 == r19 and publishes r19 entries; refresh gap closes cleanly. '+cost];return{boxes,strategies:{synchronous:{source:i===0?'r17':'r18',index:i===0?'r17':i<4?'held':'r18',writeComplete:i===0||i>=4},unchecked:{source:i===0?'r17':'r18',index:i<4?'r17':'r18',excludesOldEntries:false},guarded:{source:i===0?'r17':i<3?'r18':'r19',index:i<6?'r17':'r19',excludesOldEntries:i>=1,publicationGeneration:i===0?'r17':i<3?'r18':'r19',supersededWorkerRejected:i>=4}},result:results[i],invariant:'publish iff generation current'};}
 const steps=[["Source at r17", "The three strategies are synchronous re-index, background re-index with no generation check (unchecked), and background re-index with exclusion (guarded). Each starts with its canonical file and derived retrieval index aligned at generation r17."], ["Commit edit r18", "When the agent commits edit r18, synchronous re-indexing blocks write completion and holds affected queries until r18 entries are ready. Unchecked background indexing still admits r17 as current, while guarded background indexing excludes r17 atomically with the source commit."], ["Query during refresh", "The repair agent needs the result of its r18 edit. The synchronous index holds affected queries until r18 entries are ready. During refresh, unchecked background retrieval returns stale r17 entries as current. Guarded retrieval excludes r17 and supplies a direct read or an explicitly partial answer."], ["New edit r19", "In the background re-index with exclusion, a newer edit r19 commits before the r18 worker finishes, advancing the authoritative source generation from r18 to r19. The in-flight r18 worker is now superseded."], ["r18 worker attempts to publish", "When the superseded r18 worker finishes its build and attempts to publish (r18 \u00d7), the publish-if-current generation check compares worker generation r18 against current source generation r19 and rejects the stale publication. "+comparison], ["Build r19", "The background worker finishes rebuilding the index for r19."], ["Publish current generation", "Because worker generation r19 matches the current source generation r19, publish-if-current atomically publishes the r19 index entries (r19 \u2713), closing the refresh gap without ever exposing stale r17 or r18 vectors. "+cost]].map(([label,description])=>({label,description}));
 let currentNodes=new Map(), currentScene=null;
 const template=context.verifiedArtwork.cloneNode(true);let overlay;
 function rect(x,y){const n=[...svg.querySelectorAll('rect')].find(n=>Number(n.getAttribute('x'))===x&&Number(n.getAttribute('y'))===y);if(!n)throw Error('Unreviewed original rectangle '+x+','+y);return n;}
 function text(value,y,optional=false){const n=[...svg.querySelectorAll('text')].find(n=>n.textContent===value&&(y===undefined||Number(n.getAttribute('y'))===y));if(!n&&!optional)throw Error('Unreviewed original label '+value);return n;}
 const chip=(id,cx,cy,label,kind='neutral',w=28,h=20)=>({id,x:cx-w/2,y:cy-h/2,w,h,label,kind});
 const bar=(id,x,y,w,h,kind)=>({id,x,y,w,h,label:'',kind,bar:true});
 // The worker check fits in the post-window column (524..690).
 // The r19 result sits over the start of the published entries.
 const readyX=635,edit19X=380;
 function publishEntries(){
  const excluded=rect(244,374),entries=rect(524,374),label=text('r18 entries',389);
  const right=Number(entries.getAttribute('x'))+Number(entries.getAttribute('width'));
  excluded.setAttribute('width',readyX-244);
  text('r17 excluded',389).setAttribute('x',(244+readyX)/2);
  entries.setAttribute('x',readyX);
  entries.setAttribute('width',right-readyX);
  entries.setAttribute('stroke-width',2.6);
  label.setAttribute('x',(readyX+right)/2);
  label.setAttribute('font-size',10);
  label.textContent='r19 entries';
  [...svg.querySelectorAll('line,path')].filter(n=>{const x=+(n.getAttribute('x1')||0),y2=+(n.getAttribute('y2')||0);return (x>=520&&x<=526&&y2>=310)||(n.getAttribute('d')||'').includes('524,3');}).forEach(n=>n.setAttribute('opacity','.2'));
  [...svg.querySelectorAll('text')].filter(n=>n.textContent.includes('ready')&&+n.getAttribute('y')>=305).forEach(n=>n.setAttribute('opacity','.25'));
 }
 function scene(i){
 // All three original panels, their agent/worker/index lanes, refresh bands,
 // source commit and ready boundaries remain the primary geometry.
 for(const[x,y,start]of [[150,54,1],[150,186,1],[150,318,1],[244,54,1],[530,54,4],[244,110,1],[524,110,4],[300,186,2],[244,242,1],[524,242,4],[290,318,2],[244,374,1],[524,374,6]])rect(x,y).setAttribute('opacity',i>=start?1:.18);
 for(const y of [82,214,346])rect(244,y).setAttribute('fill-opacity',i>=1?1:.15);
 for(const[val,y,start]of [['edit r18',69,1],['edit r18',201,1],['edit r18',333,1],['write blocked',69,1],['parse, update postings, embed r18',97,1],['query gets r18',69,4],['affected queries held',125,1],['r18 entries',125,4],['query gets r17 as current',201,2],['rebuild r18 in background',229,1],['r17 admitted as current',257,1],['r18 entries',257,4],['query: direct read or partial',333,2],['rebuild r18 in background',361,1],['r17 excluded',389,1],['publish if current',361,1],['r18 entries',389,6]])text(val,y).setAttribute('opacity',i>=start?1:.22);
 const workerBar=text('rebuild r18 in background',361);
 if(i>=1&&i<4)workerBar.setAttribute('opacity',0);
 if(i>=4)text('publish if current',361).setAttribute('opacity',0);
 if(i===4){
  workerBar.textContent='r18 worker superseded';
  workerBar.setAttribute('x',506);
  workerBar.setAttribute('text-anchor','end');
 }
 if(i>=5){
  const past=rect(244,346),current=past.cloneNode(false),currentLabel=workerBar.cloneNode(false);
  const left=Number(past.getAttribute('x')),right=left+Number(past.getAttribute('width'));
  past.setAttribute('width',edit19X-left);
  past.setAttribute('fill',palette.neutral[0]);
  past.setAttribute('stroke',palette.neutral[1]);
  workerBar.setAttribute('x',(left+edit19X)/2);
  workerBar.setAttribute('fill','#475569');
  workerBar.textContent='r18 rebuild';
  current.setAttribute('x',edit19X);
  current.setAttribute('width',right-edit19X);
  past.after(current);
  currentLabel.setAttribute('x',(edit19X+right)/2);
  currentLabel.textContent='rebuild r19 · current';
  workerBar.after(currentLabel);
 }
 const items=[];
 if(i>=1)items.push(chip('source',i>=3?edit19X:240,456,i>=3?'guarded edit r19':'r18','system',i>=3?100:42,16));
 if(i>=1&&i<4)items.push(chip('worker18',380,357,i===3?'r18 superseded':'r18','compute',i===3?112:48,17));
 if(i===4)items.push(chip('worker18',607,357,'publish if current: r18 ×','compute',150,17));
 if(i===5)items.push(chip('worker18',560,357,'r18 ×','compute',48,17));
 if(i>=2){text('query gets r17 as current').setAttribute('opacity',0);text('query: direct read or partial').setAttribute('opacity',0);items.push(chip('queryUnsafe',400,197,'query: r17','fault',85,16),chip('querySafe',400,329,'direct / partial','tool',104,16));}
 if(i===5)items.push(chip('worker19',readyX,357,'r19 ready','memory',70,17));
 if(i===6){
  items.push(chip('worker19',607,357,'publish if current: r19 ✓','memory',150,17));
  publishEntries();
 }
 const note=make('text',{x:360,y:480,'text-anchor':'middle',class:'v3b-live-text'},i>=3?'Guarded-row extension: r19 supersedes the r18 worker before publication.':'Original r18 comparison; source commit and rebuild readiness are separate.');overlay.append(note);
 return{items,focus:i>=5?'worker19':i>=4?'worker18':i>=2?'querySafe':'source',cue:'Three strategies retain separate agent, worker, and index lanes. The extra r19 edit extends only the guarded row.'};
}
 function route(from,to,id){return null;}
 function draw(item){const [fill,stroke]=palette[item.kind];const g=make('g',{'data-object':item.id,transform:`translate(${item.x} ${item.y})`});g.append(make('rect',{width:item.w,height:item.h,rx:item.bar?0:2,fill,'fill-opacity':item.bar?.36:1,stroke:item.bar?'none':stroke,'stroke-width':item.id===currentScene?.focus?2.6:1.2}));if(item.label)g.append(make('text',{x:item.w/2,y:item.h/2+4,'text-anchor':'middle',class:'v3b-label',style:'font-size:'+Math.min(11,item.h-2)+'px'},item.label));overlay.append(g);currentNodes.set(item.id,g);return g;}
 // Keep the right edge of the guarded panel in view for the worker's check.
 function follow(item){
  if(!item)return;
  const vb=svg.viewBox.baseVal,scale=svg.getBoundingClientRect().width/vb.width;
  const left=Math.min(item.x+item.w/2,530)*scale-canvas.clientWidth/2;
  const right=item.x>=524?700*scale-canvas.clientWidth:0;
  canvas.scrollLeft=Math.max(0,left,right);
  if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,(item.y+item.h/2-vb.y)*scale-canvas.clientHeight/2);
 }
 function paint(i){svg=template.cloneNode(true);svg.setAttribute('viewBox','0 0 736 492');svg.classList.add('v3b-original-art');svg.setAttribute('role','img');svg.setAttribute('aria-label',"Can a stale worker publish after a newer edit?"+' | original artwork with live identity/state overlays');canvas.replaceChildren(svg);overlay=make('g',{'data-live-overlay':'true'});svg.append(overlay);currentNodes=new Map();const m=model(i),s=scene(i);(function(s){const vb=s.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),bg=[...s.children].find(n=>n.localName==='rect'&&n.getAttribute('fill')==='#ffffff'&&(+n.getAttribute('x')||0)===0&&(+n.getAttribute('y')||0)===0);if(bg){bg.setAttribute('y',String(vb[1]));bg.setAttribute('width',String(vb[2]));bg.setAttribute('height',String(vb[3]));}if(!s.querySelector('[data-mlsys-focus]')){const fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');s.insertBefore(fg,s.lastElementChild||null);}})(svg);currentScene=s;s.items.forEach(draw);readout.textContent=m.result;root.dataset.mechanismState=String(i);root.dataset.objects=JSON.stringify(s.items.map(b=>b.id));root.dataset.facts=JSON.stringify(m);root.dataset.invariant=m.invariant||'';root.dataset.originalViewBox=template.getAttribute('viewBox');root.dataset.originalChildCount=String(template.children.length);const focus=s.items.find(x=>x.id===s.focus)||s.items[0];cue.textContent=(s.cue||'')+' Live committed state: '+steps[i].label+'. Swipe the original diagram or use Expand.';if(focus)follow(focus);else{canvas.scrollLeft=0;canvas.scrollTop=0;}return s;}
 function render(i,{stage,details}){if(!canvas.isConnected){stage.append(canvas);details.append(cue,readout);}paint(i);if(!details.querySelector('.v3-original-guard')){const p=document.createElement('p');p.className='v3-original-guard';p.textContent="Generation exclusion and source mutation require coordinated visibility. The schematic does not claim exclusion is free, fallback is complete, or synchronous completion can return before its required rebuild. Index consistency is separate from retrieval quality.";details.append(p);}}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=currentScene,old=new Map(a.items.map(x=>[x.id,x]));
 // Build the destination on a detached verified clone to obtain its live geometry,
 // then restore source DOM and committed facts while the shared clock moves objects.
 const sourceSvg=svg,sourceOverlay=overlay,sourceNodes=currentNodes,sourceCue=cue.textContent;const destinationSvg=template.cloneNode(true);svg=destinationSvg;overlay=make('g');svg.append(overlay);const b=scene(to);svg=sourceSvg;overlay=sourceOverlay;currentNodes=sourceNodes;
 if(to===4)text('publish if current',361).setAttribute('opacity',0);
 if(to===6)text('r18 entries',389).setAttribute('opacity',0);
 const movements=[];for(const target of b.items){const source=old.get(target.id);let n=currentNodes.get(target.id);if(!n){n=draw({...target,label:target.label});n.setAttribute('opacity',0);}movements.push({n,source,target,route:route(from,to,target.id)});n.dataset.motionObject='true';}
 const active=b.items.find(t=>{const s=old.get(t.id);return s&&(s.x!==t.x||s.y!==t.y||s.w!==t.w);})||b.items.find(t=>!old.has(t.id))||b.items.find(t=>t.id===b.focus);
 cue.textContent='Pending action: '+steps[to].label+'. '+(b.cue||'');
 onFrame(progress=>{root.dataset.animationProgress=String(progress);
 // Clear one side of the worker row before the other expands into it.
 if(to===6)currentNodes.get('worker18').setAttribute('opacity',Math.max(0,1-2*progress));
 for(const{n,source,target,route}of movements){
 const p=to===5&&target.id==='worker18'?Math.min(1,2*progress):
  to>=5&&target.id==='worker19'?Math.max(0,2*progress-1):progress;
 if(source){let x=source.x+(target.x-source.x)*p,y=source.y+(target.y-source.y)*p;if(route){const q=p*(route.length-1),k=Math.min(route.length-2,Math.floor(q)),f=q-k;x=route[k][0]+(route[k+1][0]-route[k][0])*f-target.w/2;y=route[k][1]+(route[k+1][1]-route[k][1])*f-target.h/2;}n.setAttribute('transform',`translate(${x} ${y})`);const width=source.w+(target.w-source.w)*p;n.querySelector('rect').setAttribute('width',width);
 if((target.id==='worker18'||target.id==='worker19')&&source.w!==target.w){
  const label=n.querySelector('text');label.setAttribute('x',width/2);
  label.textContent=width<source.w?target.label:source.label;
 }}else n.setAttribute('opacity',String(p));}if(active){const track=movements.find(m=>m.target.id===active.id),matrix=track?.n.transform.baseVal.consolidate()?.matrix,r=track?.n.querySelector('rect');if(matrix&&r)follow({x:matrix.e,y:matrix.f,w:Number(r.getAttribute('width')),h:Number(r.getAttribute('height'))});}readout.textContent=model(from).result+' Destination state remains pending until the movement completes.';});}
 return window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:"Can a stale worker publish after a newer edit?",intro:"Compare synchronous, unchecked, and guarded index updates across edits r18 and r19 to see how exclusion blocks stale r17 reads and rejects superseded worker publication.",scope:"The timelines follow one file. The cost labels cover incremental indexing or local metadata work for the eight-file edit. They exclude the shared commit, coordination, and fallback retrieval. The remote indexing cost covers the entire edit with one request per file. The second edit, r19, occurs only on the guarded timeline.",steps,render,transition});};})();
