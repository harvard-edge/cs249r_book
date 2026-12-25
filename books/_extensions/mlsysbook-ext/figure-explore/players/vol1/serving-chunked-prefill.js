/* Authored mechanism derived from the verified chapter figure; endpoints are authoritative. */
(()=>{'use strict';
const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;};
const sum=a=>a.reduce((a,b)=>a+b,0),cell=(text,kind='')=>{const n=el('span','v1c-cell '+kind,text);return n;};
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v1-serving-chunked-prefill"]=async(root,{outer,verifiedArtwork})=>{
 if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add('mlsys-v1c','mlsys-v1-serving-chunked-prefill');const diagram=el('div','v1c-diagram'),status=el('p','v1c-status'),inspection=el('details','v1c-original');inspection.append(el('summary','','Inspect the unchanged source drawing'));const art=verifiedArtwork.cloneNode(true);art.removeAttribute('width');art.removeAttribute('height');art.setAttribute('aria-label','Verified original chapter artwork');inspection.append(art);
 const region=(title,columns=1)=>{const box=el('section','v1c-region');box.append(el('strong','',title));const grid=el('div','v1c-grid');grid.style.setProperty('--columns',columns);box.append(grid);diagram.append(box);return grid;};
 const detail=el('div','v1c-calc-body');const equation=el('p');detail.append(equation);
 let steps=[],tracks=[],current=0;
 const svgNS='http://www.w3.org/2000/svg',sv=(tag,attrs={},text)=>{const n=document.createElementNS(svgNS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};
 const anchor=el('figure','v1c-source-anchor'),source=verifiedArtwork.cloneNode(true);source.removeAttribute('width');source.removeAttribute('height');source.setAttribute('role','img');source.setAttribute('aria-label','The original chapter visual scaffold with the current operation layered into its actual objects.');
 const cue=el('figcaption','v1c-source-cue');anchor.append(source,el('p','v1c-source-key','Darker orange: prefill · Lighter orange: decode · Green dot: emitted output token'),cue);const sourceLayer=sv('g',{'data-live-source-layer':''}),focusGuard=sv('rect',{fill:'none',stroke:'none','data-mlsys-focus':''});source.append(sourceLayer,focusGuard);
 const syncFocus=()=>{const [bx,by,bw,bh]=source.getAttribute('viewBox').split(/\s+/).map(Number);focusGuard.setAttribute('x',bx+bw*.08);focusGuard.setAttribute('y',by+bh*.10);focusGuard.setAttribute('width',bw*.84);focusGuard.setAttribute('height',bh*.80);};syncFocus();
 const cameraOptions=[["whole", "Whole original schedules", "0 0 329.066 221.802"], ["whole-prompt", "Whole-prompt admission", "0 0 329.066 94"], ["chunked", "Chunked admission and token cadence", "0 96 329.066 106"]];cameraOptions.push(['follow','Follow operation','0 0 128 112']);const cameraLabel=el('label','v1c-source-camera','Inspect source '),camera=el('select');camera.setAttribute('aria-label','Inspect source geometry');for(const[v,t]of cameraOptions){const o=el('option','',t);o.value=v;camera.append(o);}cameraLabel.append(camera);
 let autoCamera=matchMedia('(max-width:600px)').matches;
 function frameStep(i){
  if(!autoCamera)return;
  // The first step, the comparison, and the conclusion name both schedules.
  camera.value=i===0||i===steps.length-1||steps[i].kind==='compare'?'whole':'follow';
  if(camera.value==='whole'&&source.getAttribute('viewBox')!==cameraOptions[0][2]){source.setAttribute('viewBox',cameraOptions[0][2]);cleanAdjacentLabels();syncFocus();}
 }
 camera.addEventListener('change',()=>{autoCamera=false;controller.pause();if(controller.state.target!==null)controller.go(controller.state.index);if(camera.value==='follow')followEndpoint(current);else{source.setAttribute('viewBox',cameraOptions.find(x=>x[0]===camera.value)[2]);cleanAdjacentLabels();syncFocus();}});
 const sourcePaths=[...source.querySelectorAll('path')],byFill=color=>sourcePaths.filter(p=>p.getAttribute('fill')===color);
 const sourceBox=n=>{const v=n.getAttribute('d').match(/-?\d*\.?\d+(?:e[+-]?\d+)?/gi).map(Number),m=new DOMMatrix(n.getAttribute('transform')||undefined),ps=[0,2,4,6].map(i=>new DOMPoint(v[i],v[i+1]).matrixTransform(m));return{x:Math.min(...ps.map(p=>p.x)),y:Math.min(...ps.map(p=>p.y)),w:Math.max(...ps.map(p=>p.x))-Math.min(...ps.map(p=>p.x)),h:Math.max(...ps.map(p=>p.y))-Math.min(...ps.map(p=>p.y))};};
 const sourceLabel=(b,text,color='#17242b')=>{const g=sv('g'),bg=sv('rect',{x:b.x+.5,y:b.y+.5,width:b.w-1,height:b.h-1,fill:'#e3f2fa'}),t=sv('text',{x:b.x+b.w/2,y:b.y+b.h/2,'dominant-baseline':'middle','text-anchor':'middle','font-family':'sans-serif','font-size':Math.min(5,b.w/3.5),fill:color},text);g.append(bg,t);sourceLayer.append(g);return{g,t,b};};
 let updateSource=()=>{},sourceTransition=()=>{};

 
 const whole=region('A · Admit all of P before the next decode',5),chunk=region('B · Pair each prefill chunk with a decode step',8),cache=region('Prompt P progress · prefill in A and chunks in B',4),tokens=region('Active stream · completed output tokens',2);
 const wn=['1/4','2/4','3/4','4/4','Decode'].map(t=>{const n=cell(t,'empty');whole.append(n);return n;}),cn=['Chunk 1','Decode','Chunk 2','Decode','Chunk 3','Decode','Chunk 4','Decode'].map(t=>{const n=cell(t,'empty');chunk.append(n);return n;}),progress=Array.from({length:4},(_,k)=>{const n=cell(`A ${k+1}/4, B Chunk ${k+1}: pending`,'empty');cache.append(n);return n;}),outputs=[cell('A: token 0','green'),cell('B: token 0','green')];tokens.append(...outputs);
 let a=0,b=0,ta=0,tb=0;const save=(label,description,kind,k)=>steps.push({label,description,kind,k,evidence:{a,b,ta,tb}});save('One prompt, one active stream, two alternatives','Neither schedule has admitted prompt P yet, and the active stream starts with token 0 already emitted in both schedules.','start',0);
 const fractions=['One quarter','Half','Three quarters'];
 for(let k=0;k<4;k++){
  a++;
  if(a===4)save('Whole prompt: prefill complete',"The prefill for P is complete. The active stream has waited at token 0. The worker can now resume that stream's decode.",'whole',k);
  else save(`Whole prompt: ${fractions[k].toLowerCase()} of prefill complete`,`${fractions[k]} of the prefill for P is complete. The worker runs the whole prefill without a decode step, so the active stream waits at token 0. The worker retains the KV state already computed for P.`,'whole',k);
 }
 ta++;save('Whole prompt: run decode and emit token 1','Only after the complete prefill of P finishes does schedule A run 1 decode iteration and emit token 1, ending the gap between the active stream’s first two markers.','whole',4);
 save('Compare chunked admission from the same starting point','Schedule A remains visible for comparison. In schedule B, the worker schedules a decode step alongside each of 4 chunks of the same prompt. The active stream emits a token at the end of each iteration.','compare',0);
 for(let k=0;k<4;k++){
  save(`Chunked: schedule Chunk ${k+1} with a decode step`,`The worker schedules Chunk ${k+1} and one decode step in the same iteration. Token ${tb} remains the latest output until the iteration ends.`,'chunk',2*k);
  b++;tb++;
  save(`Chunked: end iteration ${b} and emit token ${tb}`,`The worker has completed Chunk ${b} and its decode step. The active stream emits token ${tb} at the end of the iteration. ${b===4?'The active stream emitted a token in every iteration instead of waiting for the complete prefill. The cost is that prompt P finishes later than in schedule A.':'The worker retains the KV state for the completed prompt chunks.'}`,'chunk',2*k+1);
 }
 const scheduledPair=s=>s.kind==='chunk'&&s.k%2===0?Math.floor(s.k/2):null;
 function draw(i){root.querySelectorAll('.v1c-flight').forEach(n=>n.remove());const e=steps[i].evidence;wn.forEach((n,k)=>{const ready=k<4?k<e.a:e.ta>0;n.className='v1c-cell '+(ready?(k===4?'green':'orange'):'empty');});cn.forEach((n,k)=>{const ready=k%2===0?Math.floor(k/2)<e.b:Math.floor(k/2)<e.tb;n.className='v1c-cell '+(ready?(k%2?'green':'orange'):Math.floor(k/2)===scheduledPair(steps[i])?'empty active':'empty');});progress.forEach((n,k)=>{n.textContent=`A ${k+1}/4 ${k<e.a?'✓':'–'} · B Chunk ${k+1} ${k<e.b?'✓':'–'}`;n.className='v1c-cell '+(k<e.b||k<e.a?'orange':'empty');});outputs[0].textContent=`A: tokens 0–${e.ta}`;outputs[1].textContent=`B: tokens 0–${e.tb}`;status.textContent=`A completed ${e.a}/4 of the prefill for P; emitted after start: ${e.ta}. B completed P chunks: ${e.b}/4; emitted after start: ${e.tb}. Prompt work is identical; scheduling changes decode opportunities.`;equation.textContent=`In A, P finishes before the next decode step. In B, P finishes later, at the end of the final paired iteration. Bar widths and token spacing are schematic. Playback duration does not predict throughput or latency.`;}
 if(source.getAttribute('viewBox')!=='0 0 329.066 221.802')throw Error('Review schedule source mapping');
 const prefillBars=byFill('rgb(98.429871%, 86.509705%, 74.900818%)'),decodeBars=byFill('rgb(99.116516%, 92.411804%, 85.879517%)'),tokenDots=byFill('rgb(85.882568%, 99.215698%, 65.098572%)');if(prefillBars.length!==6||decodeBars.length!==8||tokenDots.length!==8)throw Error('Schedule objects changed');
 tokenDots.forEach((n,k)=>n.dataset.sourceToken=String(k));const progressBar=sourceBox(prefillBars[0]),fillProgress=sv('rect',{x:progressBar.x,y:progressBar.y,width:0,height:progressBar.h,fill:'#fad4af','fill-opacity':.3,stroke:'#a75200','stroke-width':.4}),focusRect=sv('rect',{fill:'none',stroke:'#b45100','stroke-width':1.6,rx:2,'data-schedule-focus':''});sourceLayer.insertBefore(fillProgress,sourceLayer.firstChild);sourceLayer.append(focusRect);
 // Give partial progress the same orange base beneath the tint as the full bar.
 const progressBase=sv('rect',{x:progressBar.x,y:progressBar.y,height:progressBar.h,fill:prefillBars[0].getAttribute('fill')});
 sourceLayer.insertBefore(progressBase,fillProgress);
 function setProgressWidth(width){
  progressBase.setAttribute('width',width===progressBar.w?0:width);
  fillProgress.setAttribute('width',width);
 }
 // The two glyph groups after the bar spell "Complete prefill" in the source SVG.
 const completeWord=prefillBars[0].nextElementSibling,prefillWord=completeWord.nextElementSibling;
 const labelBacking=sv('rect',{x:128,y:21,width:54,height:9,fill:'white'});
 sourceLayer.append(labelBacking,completeWord,prefillWord);
 function iterationBox(k){
  const prefill=sourceBox(prefillBars[k+1]),decode=sourceBox(decodeBars[k+2]);
  return {...prefill,h:decode.y+decode.h-prefill.y};
 }
 updateSource=i=>{const s=steps[i],e=s.evidence,pair=scheduledPair(s);
  labelBacking.style.display=s.kind==='whole'&&(s.k===1||s.k===2)?'':'none';
  prefillBars[0].style.opacity=e.a===4?'1':'.15';setProgressWidth(progressBar.w*e.a/4);prefillBars.slice(1,5).forEach((n,k)=>n.style.opacity=k<e.b||k===pair?'1':'.16');decodeBars.forEach((n,k)=>{if(k===7)return;const visible=k===0||k===6||(k===1?e.ta>0:k-2<e.tb||k-2===pair);n.style.opacity=visible?'1':'.15';});tokenDots.forEach((n,k)=>{if(k===7)return;const shown=k===0||k===6||(k===1?e.ta>0:k-2<e.tb);n.style.opacity=shown?'1':'0';});const fb=s.kind==='whole'?(s.k<4?{x:progressBar.x+progressBar.w*s.k/4,y:progressBar.y,w:progressBar.w/4,h:progressBar.h}:sourceBox(decodeBars[1])):s.kind==='compare'?{x:52,y:112,w:273.5,h:69}:s.kind==='chunk'?iterationBox(Math.floor(s.k/2)):null;focusRect.style.visibility=fb?'visible':'hidden';if(fb){focusRect.setAttribute('x',fb.x-1.5);focusRect.setAttribute('y',fb.y-1.5);focusRect.setAttribute('width',fb.w+3);focusRect.setAttribute('height',fb.h+3);focusRect.setAttribute('stroke-dasharray',s.kind==='compare'?'4 2':'none');}cue.textContent=`Prefill progress and new tokens · A: ${e.a}/4 of the prefill, ${e.ta} new ${e.ta===1?'token':'tokens'}. B: ${e.b}/4 chunks, ${e.tb} new ${e.tb===1?'token':'tokens'}. In B, each green marker after token 0 marks the end of an iteration that pairs prefill with decode. P finishes later in B.`;};
 function prepare(i){const s=steps[i];tracks=[];if(s.kind==='whole'&&s.k===4)tracks=[{source:decodeBars[1],dest:tokenDots[1],text:'t1'}];if(s.kind==='chunk'&&s.k%2){const k=Math.floor(s.k/2);tracks=[{source:decodeBars[k+2],dest:tokenDots[k+2],text:`t${k+1}`}];}}
 sourceTransition=(to,onFrame)=>{const s=steps[to];if(s.kind==='whole'&&s.k<4){const before=steps[current].evidence.a;if(s.k===1||s.k===2)labelBacking.style.display='';onFrame(t=>setProgressWidth(progressBar.w*(before+(s.evidence.a-before)*t)/4));}const pair=scheduledPair(s);if(pair!==null){onFrame(t=>{prefillBars[pair+1].style.opacity=String(.16+.84*t);decodeBars[pair+2].style.opacity=String(.15+(1-.15)*t);});}};
 detail.insertBefore(diagram,equation);
 function render(i,{stage,details}){current=i;tracks=[];if(!stage.contains(anchor))stage.append(anchor);if(!details.contains(detail))details.append(status,detail);draw(i);updateSource(i);syncFocus();root.dataset.lessonState=String(i);root.dataset.stateEvidence=JSON.stringify(steps[i].evidence||{});}

 const sourceMotion=sv('g',{'aria-hidden':'true','data-source-motion':''});source.append(sourceMotion);
 const worldBox=n=>{const b=n.getBBox(),m=new DOMMatrix(n.getAttribute('transform')||undefined),ps=[[b.x,b.y],[b.x+b.width,b.y],[b.x,b.y+b.height],[b.x+b.width,b.y+b.height]].map(([x,y])=>new DOMPoint(x,y).matrixTransform(m));return{x:Math.min(...ps.map(p=>p.x)),y:Math.min(...ps.map(p=>p.y)),w:Math.max(...ps.map(p=>p.x))-Math.min(...ps.map(p=>p.x)),h:Math.max(...ps.map(p=>p.y))-Math.min(...ps.map(p=>p.y))};};
 const center=n=>{const b=worldBox(n);return{x:b.x+b.w/2,y:b.y+b.h/2};},clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),visualCamera={from:0,to:0,progress:1};

 function schedulePoint(i){const s=steps[i],e=s.evidence;if(i===0)return{x:74,y:43,panel:'A'};if(s.kind==='whole')return{x:s.k<4?progressBar.x+progressBar.w*(s.k+.5)/4:center(tokenDots[1]).x,y:43,panel:'A'};if(i===6)return{x:74,y:145,panel:'B'};if(s.kind==='chunk'){const n=s.k%2?tokenDots[Math.floor(s.k/2)+2]:prefillBars[Math.floor(s.k/2)+1];return{x:center(n).x,y:145,panel:'B'};}return{x:74,y:145,panel:'B'};}
 function cleanAdjacentLabels(){const [x,y,w,h]=source.getAttribute('viewBox').split(/\s+/).map(Number);source.querySelectorAll('g').forEach(g=>{if(g.closest('defs')||![...g.children].some(n=>n.tagName==='use'))return;const b=worldBox(g);const inPartialBar=prefillBars.slice(1,5).some(n=>{const a=worldBox(n);return(a.x<x||a.x+a.w>x+w)&&b.x+b.w/2>=a.x&&b.x+b.w/2<=a.x+a.w&&b.y+b.h/2>=a.y&&b.y+b.h/2<=a.y+a.h;});g.style.visibility=camera.value==='follow'&&(inPartialBar||b.x<x||b.y<y||b.x+b.w>x+w||b.y+b.h>y+h)?'hidden':'';});} function setFollow(point){source.setAttribute('viewBox',`${clamp(point.x-64,0,329.066-128)} ${point.panel==='A'?12:112} 128 ${point.panel==='A'?76:80}`);cleanAdjacentLabels();syncFocus();}
 function followEndpoint(i){frameStep(i);visualCamera.from=i;visualCamera.to=i;visualCamera.progress=1;root.dataset.sourceCameraPhase=String(i);root.dataset.sourceCameraProgress='1';if(camera.value==='follow')setFollow(schedulePoint(i));}
 function beginFollow(to,onFrame){frameStep(to);const begin=schedulePoint(current),end=schedulePoint(to);if(begin.panel!==end.panel)Object.assign(begin,end);visualCamera.from=current;visualCamera.to=to;visualCamera.progress=0;root.dataset.sourceCameraPhase=String(to);root.dataset.sourceCameraProgress='0';if(camera.value==='follow')setFollow(begin);onFrame(t=>{visualCamera.progress=t;root.dataset.sourceCameraProgress=String(t);if(camera.value==='follow')setFollow({x:begin.x+(end.x-begin.x)*t,panel:end.panel});});const s=steps[to];if(s.kind==='whole'&&s.k===4)onFrame(t=>decodeBars[1].style.opacity=String(.3+.7*t));}

 const committedSource=updateSource;updateSource=i=>{sourceMotion.replaceChildren();committedSource(i);followEndpoint(i);};
 const controller=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Follow the same prompt under whole and chunked admission. Locate each opportunity for the active stream to emit its next token, then compare when the prompt finishes.',viewControls:cameraLabel,title:"When can the active stream emit another token?",scope:"Prompt P and an active decode stream share one worker. Both schedules begin with token 0 already emitted. In A, the worker runs one uninterrupted prefill for P. In B, each iteration pairs a prefill chunk with a decode step and ends with the stream emitting a token. The time axis is schematic.",steps,render,transition:({to,onFrame})=>{
  tracks=[];prepare(to);sourceTransition(to,onFrame);beginFollow(to,onFrame);sourceMotion.replaceChildren();
  const packets=tracks.map(({source:a,dest:b,text,kind})=>{const from=center(a),to=center(b),g=sv('g',{'data-source-flight':'','data-payload':text}),width=Math.max(12,text.length*3.4+5),height=10;g.append(sv('rect',{x:-width/2,y:-height/2,width,height,rx:1.5,fill:'#ffe1a6',stroke:'#a44c00','stroke-width':.7}),sv('text',{'text-anchor':'middle','dominant-baseline':'middle','font-family':'sans-serif','font-size':6,fill:'#17242b'},text));sourceMotion.append(g);g.setAttribute('transform',`translate(${from.x} ${from.y-9})`);return{g,from,to,release:kind==='release'};});
  status.textContent='Pending: '+steps[to].label+'. Stored values and completed counts remain at the last completed endpoint until arrival.';
  onFrame(t=>packets.forEach(({g,from,to,release})=>{g.setAttribute('transform',`translate(${from.x+(to.x-from.x)*t} ${from.y+(to.y-from.y)*t-9})`);if(release)g.style.opacity=String(1-t);}));
 }
 });return controller;
};})();
