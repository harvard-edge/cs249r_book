/* Original figure reviewed; redesigned causal geometry. Shared player owns time. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v3-vol3-overlapping-trace-intervals"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and player required');
 const NS='http://www.w3.org/2000/svg', make=(t,a={},v)=>{const n=document.createElementNS(NS,t);for(const[k,x]of Object.entries(a))n.setAttribute(k,x);if(v!==undefined)n.textContent=v;return n};
 root.classList.add('v3b-mechanism');const canvas=document.createElement('div');canvas.className='v3b-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Mechanism diagram; scroll horizontally to inspect all lanes, or use Expand.');
 let svg;
 const cue=document.createElement('p');cue.className='v3b-cue';cue.textContent='Schematic state transitions; playback speed is not measured time. On a narrow screen, swipe the diagram or use Expand.';
 const readout=document.createElement('p');readout.className='v3b-readout';
 const LANES=[["Trajectory", 20], ["Context / model", 75], ["Tests", 130], ["Lint", 185], ["Operation B", 270]];
 const palette={compute:['#e0f2fe','#0284c7'],memory:['#dcfce7','#16a34a'],system:['#f3e8ff','#7c3aed'],tool:['#fef3c7','#d97706'],fault:['#fee2e2','#dc2626'],neutral:['#f8fafc','#94a3b8']};
 const box=(id,x,y,w,label,kind='neutral',h=38)=>({id,x,y,w,h,label,kind});
 const x=t=>145+t/11.7*575;function model(i){const boxes=[box('trajectory',145,20,575,'Enclosing elapsed interval · 11.7 s','system'),box('retrieval',145,75,x(.2)-145,'','memory'),box('planning',x(.2),75,x(3.2)-x(.2),'Planning','compute')];if(i>=1){boxes.push(box('tests',x(3.2),130,x(i<3?i===1?3.2:5.2:9.2)-x(3.2),i>=3?'Tests · 6.0 s':i===1?'run':'Tests active','tool'));boxes.push(box('lint',x(3.2),185,x(i<2?3.2:5.2)-x(3.2),i>=2?'Lint · 2.0 s':'run','tool'));}if(i>=3)boxes.push(box('gap',x(9.2),75,x(9.7)-x(9.2),'','neutral'));if(i>=4)boxes.push(box('synthesis',x(9.7),75,x(11.7)-x(9.7),'Synthesis','compute'));if(i>=5){boxes.push(box('client',145,270,160,'Client: timeout','fault'),box('operation',335,270,185,i>=6?'Operation: resolved':'Operation unresolved','system'));}if(i>=6)boxes.push(box('callback',550,270,170,'Correlated callback','memory'));const leaf=.2+3+6+2+2,wall=11.7,gap=9.7-9.2;const results=[
'Panel A [0, 3.2] s: Retrieval (0.2 s) + Planning (3.0 s) = 3.2 s serial leaf work | Critical path so far: 3.2 s | Elapsed host time: 3.2 s.',
'Panel A at 3.2 s fork: Targeted tests ([3.2, 9.2] s) and Static lint ([3.2, 5.2] s) launch concurrently in parallel lanes and share elapsed clock time.',
'Panel A at 5.2 s: Static lint finishes (2.0 s), bringing completed leaf work to 5.2 s, but Targeted tests (6.0 s total) still hold the join gate open.',
'Panel A at 9.2 s join + [9.2, 9.7] s gap: Leaf sum so far = 0.2 + 3.0 + 6.0 + 2.0 = 11.2 s | Critical-path work = 3.2 + max(6.0, 2.0) = 9.2 s | Unattributed gap before Synthesis = 0.5 s.',
'Panel A [0, 11.7] s complete: Leaf-duration sum = 13.2 s | Critical-path work = 11.2 s (2.0 s overlap counted once) + 0.5 s gap = 11.7 s elapsed (enclosing Trajectory span is never added to children).',
'Panel B timeout boundary: Client span closes on timeout, but remote Operation state remains unresolved (leaf sum 13.2 s vs. elapsed 11.7 s in Panel A).',
'The late callback from the sandbox carries an authenticated result for the original operation. The operation table records that result. The client span retains its timeout, and task acceptance still requires separate verification.'
];return{boxes,notes:[[145,245,'Observed gap: '+gap.toFixed(1)+' s · no cause assigned']],result:results[i],invariant:'enclosing span never added to children'};}
 const steps=[
  ["Retrieve then plan", "In Panel A's Context/model lane, Retrieval runs across [0, 0.2] s (0.2 s) followed serially by Planning across [0.2, 3.2] s (3.0 s) on the shared host clock, accumulating 3.2 s of elapsed time."],
  ["Fork checks", "At 3.2 s, Planning finishes and the two start marks align on the clock. No check time has elapsed. The independent branches are Targeted tests ([3.2, 9.2] s, 6.0 s) and Static lint ([3.2, 5.2] s, 2.0 s). Because both run concurrently, their intervals overlap on the time axis."],
  ["Lint finishes", "At 5.2 s, Static lint finishes its 2.0 s interval while the targeted tests are still running (4.0 s remaining). Because Synthesis waits at the join arrow for both checks, completing the shorter lint branch does not advance Synthesis."],
  ["Tests finish and join", "At 9.2 s, the targeted tests complete their 6.0 s interval (dark critical-path outline), satisfying the join at 3.2 + max(6.0, 2.0) = 9.2 s of accounted work, followed by an unattributed 0.5 s gap ([9.2, 9.7] s) before Synthesis dispatches."],
  ["Synthesis finishes", "Synthesis runs across [9.7, 11.7] s (2.0 s), completing the enclosing 11.7 s Trajectory bar. Summing all 5 leaf durations yields 13.2 s, whereas critical-path work (11.2 s) plus the 0.5 s gap equals 11.7 s of elapsed time."],
  ["Client timeout", "In Panel B's separate example, the client span (red) ends when the caller's wait timer expires. The operation remains unresolved because a client timeout does not prove remote failure."],
  ["Correlate late result", "The late callback from the sandbox carries an authenticated result for the original operation. The operation table can now record the outcome. The client span keeps its timeout, and the task still needs its own acceptance verdict."]
 ].map(([label,description])=>({label,description}));
 let currentNodes=new Map(), currentScene=null;
 const template=context.verifiedArtwork.cloneNode(true);let overlay;
 function rect(x,y){const n=[...svg.querySelectorAll('rect')].find(n=>Number(n.getAttribute('x'))===x&&Number(n.getAttribute('y'))===y);if(!n)throw Error('Unreviewed original rectangle '+x+','+y);return n;}
 function text(value,y,optional=false){const n=[...svg.querySelectorAll('text')].find(n=>n.textContent===value&&(y===undefined||Number(n.getAttribute('y'))===y));if(!n&&!optional)throw Error('Unreviewed original label '+value);return n;}
 const chip=(id,cx,cy,label,kind='neutral',w=28,h=20)=>({id,x:cx-w/2,y:cy-h/2,w,h,label,kind});
 const bar=(id,x,y,w,h,kind)=>({id,x,y,w,h,label:'',kind,bar:true});
 function scene(i){
 for(const[x,y]of [[278,165],[278,220],[538,95]])rect(x,y).setAttribute('fill-opacity',0);
 [...svg.querySelectorAll('rect')].filter(n=>Number(n.getAttribute('x'))===278&&Number(n.getAttribute('y'))===165)[1]?.setAttribute('opacity',i>=3?1:.15);
 rect(150,40).setAttribute('opacity',i>=4?1:.35);
 text('6.0 s').setAttribute('opacity',i>=3?1:.2);text('2.0 s').setAttribute('opacity',i>=2?1:.2);text('Synthesis').setAttribute('opacity',i>=4?1:.2);
 const testEnd=i<=1?3.2:i===2?5.2:9.2,lintEnd=i<=1?3.2:5.2;
 if(i===1){
  for(const y of [165,220])overlay.append(make('line',{x1:278,x2:278,y1:y,y2:y+35,stroke:palette.tool[1],'stroke-width':3}));
 }
 const items=[bar('tests',278,165,(testEnd-3.2)*40,35,'tool'),bar('lint',278,220,(lintEnd-3.2)*40,35,'tool'),bar('synthesis',538,95,i>=4?80:0,35,'compute')];
 for(const x of [20,240,460])rect(x,390).setAttribute('opacity',i>=5&&(x<460||i>=6)?1:.2);
 if(i>=6)text('Operation: unresolved').textContent='Operation: resolved';
 if(i>=5)items.push(chip('operation',330,454,i>=6?'correlated outcome':'unresolved after timeout','system',182,16));
 return{items,focus:i>=5?'operation':i>=4?'synthesis':i>=1?'tests':'lint',cue:'The original shared elapsed-time axis, dependency fork/join, critical tests outline, gap, and separate late-outcome panel remain visible.'};
}
 function route(from,to,id){return null;}
 function draw(item){const [fill,stroke]=palette[item.kind];const g=make('g',{'data-object':item.id,transform:`translate(${item.x} ${item.y})`});g.append(make('rect',{width:item.w,height:item.h,rx:item.bar?0:2,fill,'fill-opacity':item.bar?.75:1,stroke:item.bar?'none':stroke,'stroke-width':1}));if(item.label)g.append(make('text',{x:item.w/2,y:item.h/2+4,'text-anchor':'middle',class:'v3b-label',style:'font-size:'+Math.min(11,item.h-2)+'px'},item.label));if(item.bar) {
   const originalRect = rect(item.x,item.y);
   originalRect.after(g);
 } else overlay.append(g);
 currentNodes.set(item.id,g);return g;}
 function follow(item){if(!item)return;const vb=svg.viewBox.baseVal,scale=svg.getBoundingClientRect().width/vb.width;canvas.scrollLeft=Math.max(0,(item.x+item.w/2)*scale-canvas.clientWidth/2);if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,(item.y+item.h/2-vb.y)*scale-canvas.clientHeight/2);}
 function paint(i){svg=template.cloneNode(true);svg.setAttribute('viewBox','0 0 680 486');svg.classList.add('v3b-original-art');svg.setAttribute('role','img');svg.setAttribute('aria-label',"Why is elapsed time smaller than the sum of work?"+' — original artwork with live identity/state overlays');canvas.replaceChildren(svg);overlay=make('g',{'data-live-overlay':'true'});svg.append(overlay);currentNodes=new Map();const m=model(i),s=scene(i);(function(s){const vb=s.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),bg=[...s.children].find(n=>n.localName==='rect'&&n.getAttribute('fill')==='#ffffff'&&(+n.getAttribute('x')||0)===0&&(+n.getAttribute('y')||0)===0);if(bg){bg.setAttribute('y',String(vb[1]));bg.setAttribute('width',String(vb[2]));bg.setAttribute('height',String(vb[3]));}if(!s.querySelector('[data-mlsys-focus]')){const fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');s.insertBefore(fg,s.lastElementChild||null);}})(svg);s.items.forEach(draw);currentScene=s;readout.textContent=m.result;root.dataset.mechanismState=String(i);root.dataset.objects=JSON.stringify(s.items.map(b=>b.id));root.dataset.facts=JSON.stringify(m);root.dataset.invariant=m.invariant||'';root.dataset.originalViewBox=template.getAttribute('viewBox');root.dataset.originalChildCount=String(template.children.length);const focus=s.items.find(x=>x.id===s.focus)||s.items[0];cue.textContent=(s.cue||'')+' Live committed state: '+steps[i].label+'. Swipe the original diagram or use Expand.';if(focus)follow(focus);else{canvas.scrollLeft=0;canvas.scrollTop=0;}return s;}
 function render(i,{stage,details}){if(!canvas.isConnected){stage.append(canvas);details.append(cue,readout);}paint(i);
 if(i===6 && canvas.scrollWidth>canvas.clientWidth){
  const callback=rect(460,390);
  callback.setAttribute('data-mlsys-keep','');
  // Leave the player inset at the right edge and keep the rest for Operation.
  const right=callback.getBoundingClientRect().right-canvas.getBoundingClientRect().left-canvas.clientLeft;
  canvas.scrollLeft+=Math.ceil(right+8-canvas.clientWidth);
 }
 if(!details.querySelector('.v3-original-guard')){const p=document.createElement('p');p.className='v3-original-guard';p.textContent="The intervals are hypothetical observations from the chapter. Segment boundaries share one clock. The gap remains unattributed; overlapping time is not necessarily idle. A late callback requires correlation and endpoint-contract evidence, not merely arrival.";details.append(p);}}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=currentScene,old=new Map(a.items.map(x=>[x.id,x]));
 // Build the destination on a detached verified clone to obtain its live geometry,
 // then restore source DOM and committed facts while the shared clock moves objects.
 const sourceSvg=svg,sourceOverlay=overlay,sourceNodes=currentNodes,sourceCue=cue.textContent;const destinationSvg=template.cloneNode(true);svg=destinationSvg;overlay=make('g');svg.append(overlay);const b=scene(to);svg=sourceSvg;overlay=sourceOverlay;currentNodes=sourceNodes;
 const movements=[];for(const target of b.items){const source=old.get(target.id);let n=currentNodes.get(target.id);if(!n){n=draw({...target,label:target.label});n.setAttribute('opacity',0);}movements.push({n,source,target,route:route(from,to,target.id)});n.dataset.motionObject='true';}
 const active=b.items.find(t=>{const s=old.get(t.id);return s&&(s.x!==t.x||s.y!==t.y||s.w!==t.w);})||b.items.find(t=>!old.has(t.id))||b.items.find(t=>t.id===b.focus);
 cue.textContent='Pending action: '+steps[to].label+'. '+(b.cue||'');
 onFrame(p=>{root.dataset.animationProgress=String(p);for(const{n,source,target,route}of movements){if(source){let x=source.x+(target.x-source.x)*p,y=source.y+(target.y-source.y)*p;if(route){const q=p*(route.length-1),k=Math.min(route.length-2,Math.floor(q)),f=q-k;x=route[k][0]+(route[k+1][0]-route[k][0])*f-target.w/2;y=route[k][1]+(route[k+1][1]-route[k][1])*f-target.h/2;}n.setAttribute('transform',`translate(${x} ${y})`);n.querySelector('rect').setAttribute('width',source.w+(target.w-source.w)*p);}else n.setAttribute('opacity',String(p));}if(active){const track=movements.find(m=>m.target.id===active.id),matrix=track?.n.transform.baseVal.consolidate()?.matrix,r=track?.n.querySelector('rect');if(matrix&&r)follow({x:matrix.e,y:matrix.f,w:Number(r.getAttribute('width')),h:Number(r.getAttribute('height'))});}readout.textContent=model(from).result+' Destination state remains pending until the movement completes.';});}
 return window.MLSysOriginalPlayer.create({root,outer:context.outer,title:"Why is elapsed time smaller than the sum of work?",intro:"Compare the 13.2 s sum of leaf durations against the 11.7 s elapsed trajectory and trace how a late correlated callback resolves an operation whose client span timed out.",layout:"compact",scope:"Two observability views from the chapter: Panel A plots hypothetical host-clock intervals for ws_r19 (Retrieval [0, 0.2] s, Planning [0.2, 3.2] s, concurrent Targeted tests [3.2, 9.2] s and Static lint [3.2, 5.2] s, an unattributed [9.2, 9.7] s gap, and Synthesis [9.7, 11.7] s inside an enclosing 11.7 s trajectory span). Panel B traces a separate remote operation whose client span times out before a late correlated callback arrives.",steps,render,transition});};})();
