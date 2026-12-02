/* Authored mechanism derived from the verified chapter figure; endpoints are authoritative. */
(()=>{'use strict';
const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;};
const sum=a=>a.reduce((a,b)=>a+b,0),cell=(text,kind='')=>{const n=el('span','v1c-cell '+kind,text);return n;};
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v1-block-sparse-gemm"]=async(root,{outer,verifiedArtwork})=>{
 if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add('mlsys-v1c','mlsys-v1-block-sparse-gemm');const diagram=el('div','v1c-diagram'),status=el('p','v1c-status'),inspection=el('details','v1c-original');inspection.append(el('summary','','Inspect the unchanged source drawing'));const art=verifiedArtwork.cloneNode(true);art.removeAttribute('width');art.removeAttribute('height');art.setAttribute('aria-label','Verified original chapter artwork');inspection.append(art);
 const region=(title,columns=1)=>{const box=el('section','v1c-region');box.append(el('strong','',title));const grid=el('div','v1c-grid');grid.style.setProperty('--columns',columns);box.append(grid);diagram.append(box);return grid;};
 const detail=el('div','v1c-calc-body');const equation=el('p');detail.append(equation);
 let steps=[],tracks=[],current=0,clearResize=()=>{};
 const svgNS='http://www.w3.org/2000/svg',sv=(tag,attrs={},text)=>{const n=document.createElementNS(svgNS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};
 const anchor=el('figure','v1c-source-anchor'),source=verifiedArtwork.cloneNode(true);source.removeAttribute('width');source.removeAttribute('height');source.setAttribute('role','img');source.setAttribute('aria-label','The original chapter visual scaffold with the current operation layered into its actual objects.');
 const cue=el('figcaption','v1c-source-cue');anchor.append(source,cue);const sourceLayer=sv('g',{'data-live-source-layer':''}),focusGuard=sv('rect',{fill:'none',stroke:'none','data-mlsys-focus':''});source.append(sourceLayer,focusGuard);
 const syncFocus=()=>{const [bx,by,bw,bh]=source.getAttribute('viewBox').split(/\s+/).map(Number);focusGuard.setAttribute('x',bx+bw*.08);focusGuard.setAttribute('y',by+bh*.10);focusGuard.setAttribute('width',bw*.84);focusGuard.setAttribute('height',bh*.80);};syncFocus();
 const cameraOptions=[["whole", "Whole original drawing", "0 0 256.316 211.61"], ["packed", "Packed tiles and coordinate index", "86 94 109 117.61"]];const cameraLabel=el('label','v1c-source-camera','Inspect source '),camera=el('select');camera.setAttribute('aria-label','Inspect source geometry');for(const[v,t]of cameraOptions){const o=el('option','',t);o.value=v;camera.append(o);}cameraLabel.append(camera);camera.addEventListener('change',()=>{controller.pause();if(controller.state.target!==null)controller.go(controller.state.index);source.setAttribute('viewBox',cameraOptions.find(x=>x[0]===camera.value)[2]);syncFocus();});
 const sourcePaths=[...source.querySelectorAll('path')],byFill=color=>sourcePaths.filter(p=>p.getAttribute('fill')===color);
 const sourceBox=n=>{if(n.tagName==='rect')return{x:+n.getAttribute('x'),y:+n.getAttribute('y'),w:+n.getAttribute('width'),h:+n.getAttribute('height')};const v=n.getAttribute('d').match(/-?\d*\.?\d+(?:e[+-]?\d+)?/gi).map(Number),m=new DOMMatrix(n.getAttribute('transform')||undefined),ps=[0,2,4,6].map(i=>new DOMPoint(v[i],v[i+1]).matrixTransform(m));return{x:Math.min(...ps.map(p=>p.x)),y:Math.min(...ps.map(p=>p.y)),w:Math.max(...ps.map(p=>p.x))-Math.min(...ps.map(p=>p.x)),h:Math.max(...ps.map(p=>p.y))-Math.min(...ps.map(p=>p.y))};};
 const sourceLabel=(b,text,color='#17242b')=>{const g=sv('g'),bg=sv('rect',{x:b.x+.5,y:b.y+.5,width:b.w-1,height:b.h-1,fill:'#e3f2fa'}),t=sv('text',{x:b.x+b.w/2,y:b.y+b.h/2,'dominant-baseline':'middle','text-anchor':'middle','font-family':'sans-serif','font-size':Math.min(5,b.w/3.5),fill:color},text);g.append(bg,t);sourceLayer.append(g);return{g,t,b};};
 let updateSource=()=>{},sourceTransition=()=>{};

 

 if(source.getAttribute('viewBox')!=='0 0 256.316 211.61')throw Error('Review source tile mapping');
 const blueColors=['rgb(32.939148%, 51.371765%, 85.096741%)','rgb(9.020996%, 26.667786%, 58.822632%)','rgb(56.861877%, 69.410706%, 92.939758%)'],blue=sourcePaths.filter(n=>blueColors.includes(n.getAttribute('fill'))),green=byFill('rgb(85.882568%, 99.215698%, 65.098572%)').sort((a,b)=>{const x=sourceBox(a),y=sourceBox(b);return Math.abs(x.y-y.y)>.05?x.y-y.y:x.x-y.x;}),orange=byFill('rgb(98.039246%, 83.137512%, 68.624878%)').sort((a,b)=>{const x=sourceBox(a),y=sourceBox(b);return Math.abs(x.y-y.y)>.05?x.y-y.y:x.x-y.x;}),inputCells=byFill('rgb(91.372681%, 87.057495%, 86.274719%)').sort((a,b)=>{const x=sourceBox(a),y=sourceBox(b);return Math.abs(x.y-y.y)>.05?x.y-y.y:x.x-y.x;});
 if(blue.length!==108||green.length!==36||orange.length!==6||inputCells.length!==36)throw Error('Block source object count changed');
 sourcePaths.filter(n=>n.getAttribute('stroke')==='rgb(100%, 0%, 0%)').forEach(n=>n.style.opacity='0');
 const coords=[[0,0],[0,1],[1,0],[1,2],[2,1],[2,2]],a=[[1,2,3],[4,5,6],[7,8,9]],cw=sourceBox(green[0]).w,ch=sourceBox(green[0]).h;
 blue.forEach(n=>{const b=sourceBox(n);sourceLayer.append(sv('text',{x:b.x+b.w/2,y:b.y+b.h/2,'dominant-baseline':'middle','text-anchor':'middle','data-source-weight':'1','font-size':4.2,'font-family':'sans-serif',fill:n.getAttribute('fill')===blueColors[1]?'white':'#0a2249'},'1'));});
 // Widen the index cells about their common divider so both coordinates clear the borders.
 const indexDivider = sourceBox(orange[1]).x;
 const indexBounds = orange.map((node, k) => {
   const box = sourceBox(node);
   const width = box.w * 1.6;
   const x = box.x < indexDivider ? indexDivider - width : indexDivider;
   sourceLayer.append(
     sv('rect', {x, y:box.y, width, height:box.h, fill:node.getAttribute('fill'), stroke:'#333', 'stroke-width':0.7}),
     sv('text', {x:x+width/2, y:box.y+box.h/2, 'dominant-baseline':'middle', 'text-anchor':'middle', 'font-size':4.5, 'font-weight':'600', 'font-family':'sans-serif', fill:'#17242b'}, `(${coords[k].join(',')})`)
   );
   return {x, y:box.y, w:width, h:box.h};
 });
 const yTexts=[],srcOuts=[],srcInputs=[];
 for(let r=0;r<9;r++){const gb=sourceBox(green[r*4]),ib=sourceBox(inputCells[r*4]);const t=sv('text',{x:gb.x+gb.w/2,y:gb.y+gb.h/2,'dominant-baseline':'middle','text-anchor':'middle','font-size':4.4,'font-weight':'600','data-source-output-row':r,'font-family':'sans-serif',fill:'#17242b'},'0');sourceLayer.append(t);yTexts.push(t);sourceLayer.append(sv('text',{x:ib.x+ib.w/2,y:ib.y+ib.h/2,'dominant-baseline':'middle','text-anchor':'middle','font-size':4.4,'font-weight':'600','font-family':'sans-serif',fill:'#17242b'},String(r+1)));if(r%3===0){const out=sv('rect',{x:gb.x,y:gb.y,width:gb.w,height:gb.h*3,fill:'transparent'}),inp=sv('rect',{x:ib.x,y:ib.y,width:ib.w,height:ib.h*3,fill:'transparent'});sourceLayer.append(out,inp);srcOuts.push(out);srcInputs.push(inp);}}
 green.forEach((n,k)=>{if(k%4)n.style.opacity='.28';});inputCells.forEach((n,k)=>{if(k%4)n.style.opacity='.28';});
 const packed=blue.map(sourceBox).filter(b=>b.x>90),px=Math.min(...packed.map(b=>b.x)),py=Math.min(...packed.map(b=>b.y)),scalarW=packed[0].w,scalarH=packed[0].h,tileW=scalarW*3,tileH=scalarH*3;
 const tileHit=coords.map((_,k)=>{const n=sv('rect',{x:px+(k%2)*tileW,y:py+Math.floor(k/2)*tileH,width:tileW,height:tileH,fill:'transparent'});sourceLayer.append(n);return n;}),focus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':1.1}),indexFocus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':.8}),xFocus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':.9}),yFocus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':.9});sourceLayer.append(focus,indexFocus,xFocus,yFocus);
 const tile=region('W · 3×3',3),xin=region('X · 3×1',1),yout=region('Y · 3×1',1);diagram.classList.add('v1c-block-detail');const weightNodes=Array.from({length:9},()=>{const n=cell('1');tile.append(n);return n;}),xs=Array.from({length:3},()=>{const n=cell('—','pink');xin.append(n);return n;}),ys=Array.from({length:3},()=>{const n=cell('0','green');yout.append(n);return n;});
 const magnificationLabel=el('p','v1c-detail-label','Initial selected objects: W(0,0), X0 and Y0');let partial=[0,0,0];steps=[{label:'Start with zero output accumulators',description:'The original 3 × 3 grid of 3 × 3 tiles, the 6 packed dense tiles, the adjacent coordinate index, and the activation and output matrices form the main drawing. Numeric values follow the first activation column (1 through 9); the remaining 3 columns stay schematic. Output partial sums Y0, Y1, and Y2 start at 0.',evidence:{partial:[...partial],tiles:0}}];coords.forEach(([r,c],k)=>{partial[r]+=sum(a[c]);steps.push({label:`Read index ${k}: W(${r},${c}) × X${c}`,description:`Coordinate (${r},${c}) at index ${k} selects packed 3 × 3 weight tile W(${r},${c}), activation slice X${c} = [${a[c].join(', ')}], and output block Y${r} (rows ${r*3}–${r*3+2}). Multiplying the all-ones 3 × 3 tile by X${c} adds ${a[c].join(' + ')} = ${sum(a[c])} to each of the 3 rows in Y${r} (new Y${r} row sum: ${partial[r]}), while non-target output blocks stay unchanged.`,evidence:{partial:[...partial],tiles:k+1,r,c,k}});});steps.push({label:'All output rows complete',description:`All 6 stored tiles have accumulated into the first output column. Each row of Y0 now holds ${partial[0]}, each row of Y1 holds ${partial[1]}, and each row of Y2 holds ${partial[2]}. This column required 54 scalar multiply-accumulates instead of 81 because the index skips the 3 empty tiles.`,evidence:{partial:[...partial],tiles:6,complete:true}});
 const outline=(node,b)=>{for(const[k,v]of Object.entries({x:b.x,y:b.y,width:b.w,height:b.h}))node.setAttribute(k,v);};
 function draw(i) {
   root.querySelectorAll('.v1c-flight').forEach(n => n.remove());
   const e = steps[i].evidence;
   const active = e.k !== undefined;
   root.dataset.activeBlockCoordinate = active ? e.r + ',' + e.c : '';
   [focus, indexFocus, xFocus, yFocus].forEach(n => n.style.visibility = active ? 'visible' : 'hidden');
   yFocus.setAttribute('stroke', e.complete ? '#1b7f37' : '#bd4e00');
   yFocus.setAttribute('stroke-width', e.complete ? '1.5' : '.9');
   if (active) {
     outline(focus, sourceBox(tileHit[e.k]));
     outline(indexFocus, indexBounds[e.k]);
     outline(xFocus, sourceBox(srcInputs[e.c]));
     outline(yFocus, sourceBox(srcOuts[e.r]));
   } else if (e.complete) {
     const first = sourceBox(srcOuts[0]), last = sourceBox(srcOuts[2]);
     outline(yFocus, {x:first.x, y:first.y, w:first.w, h:last.y+last.h-first.y});
     yFocus.style.visibility = 'visible';
   }
   yTexts.forEach((node, row) => node.textContent = String(e.partial[Math.floor(row/3)]));
   const r = e.r ?? 0, c = e.c ?? 0;
   const groups = e.partial.map(value => '[' + Array(3).fill(value).join(', ') + ']');
   status.textContent = `${e.tiles} of ${coords.length} block products complete (${e.tiles*3*3} scalar MACs). First output column: ${groups.join(' · ')}. The packed array stores ${coords.length*3*3} weights and one coordinate per tile.`;
   diagram.hidden = magnificationLabel.hidden = Boolean(e.complete);
   if (e.complete) {
     const terms = coords.filter(([row]) => row === 0).map(([, col]) => sum(a[col]));
     cue.textContent = 'The green outline marks the completed first output column. The other output columns are schematic.';
     equation.textContent = `In the first block row, W(0,0) multiplies X0 and W(0,1) multiplies X1. Each row of Y0 receives both contributions: ${terms.join(' + ')} = ${e.partial[0]}.`;
   } else {
     xs.forEach((node, k) => node.textContent = String(a[c][k]));
     ys.forEach(node => node.textContent = String(e.partial[r]));
     magnificationLabel.textContent = active ? `Completed index ${e.k}: W(${r},${c}) × X${c} → Y${r}` : 'Before the first read: W(0,0), X0 and Y0';
     cue.textContent = active
       ? `Index ${e.k} selects W(${r},${c}), reads activation rows ${c*3}–${c*3+2}, and accumulates into output rows ${r*3}–${r*3+2}.`
       : 'The left grid and the packed array represent the same weights. The worked example follows the first activation column.';
     equation.textContent = `The selected tile contributes ${a[c].map(v => '1 × '+v).join(' + ')} = ${sum(a[c])} per output row.`;
   }
   root.dataset.sourceBlueCells = '108';
 }
 function prepare(i){const e=steps[i].evidence;if(e.k!==undefined){diagram.hidden=magnificationLabel.hidden=false;[focus,indexFocus,xFocus,yFocus].forEach(n=>n.style.visibility='visible');outline(focus,sourceBox(tileHit[e.k]));outline(indexFocus,indexBounds[e.k]);outline(xFocus,sourceBox(srcInputs[e.c]));outline(yFocus,sourceBox(srcOuts[e.r]));root.dataset.activeBlockCoordinate=e.r+','+e.c;const retained=steps[current].evidence.partial[e.r];xs.forEach((n,k)=>n.textContent=String(a[e.c][k]));ys.forEach(n=>n.textContent=String(retained));magnificationLabel.textContent=`Selected operands W(${e.r},${e.c}) × X${e.c}; retained Y${e.r} before arrival`;equation.textContent=`Pending contribution: ${a[e.c].map(v=>'1 × '+v).join(' + ')} = ${sum(a[e.c])} per row. Y${e.r} retains ${retained} per row until this read/accumulation completes.`;cue.textContent=`Pending read · index ${e.k} selects W(${e.r},${e.c}) and activation rows ${e.c*3}–${e.c*3+2}, targeting output rows ${e.r*3}–${e.r*3+2}. Outlines and operand detail show this read. Output partials and the MAC ledger retain their committed values until arrival.`;}tracks=e.k===undefined?[]:[{source:tileHit[e.k],dest:srcOuts[e.r],text:`W${e.k}`},{source:srcInputs[e.c],dest:srcOuts[e.r],text:`+${sum(a[e.c])}`}];}
 function render(i,{stage,details}){clearResize();current=i;tracks=[];if(!stage.contains(anchor))stage.append(anchor);if(!details.contains(detail))details.append(magnificationLabel,diagram,status,detail);draw(i);syncFocus();root.dataset.lessonState=String(i);root.dataset.stateEvidence=JSON.stringify(steps[i].evidence||{});}
 const controller=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Step through 6 non-zero 3 × 3 weight blocks to see how block coordinates select activation rows and accumulate output rows.',viewControls:cameraLabel,title:"How do block coordinates select reads and retain output sums?",scope:"Source pattern: a 3 \u00d7 3 grid of tiles, each dense tile 3 \u00d7 3; six stored tiles at (0,0),(0,1),(1,0),(1,2),(2,1),(2,2). Supporting numeric case: every stored scalar weight is 1; the activation column contains 1\u20139. Colors in the original do not encode these toy values.",steps,render,transition:({to,onFrame,signal})=>{
  const old=current;tracks=[];prepare(to);const flight=tracks.filter(({source:a,dest:b})=>{const v=source.getBoundingClientRect();return[a,b].every(n=>{if(n.namespaceURI!==svgNS)return true;const q=n.getBoundingClientRect();return q.left>=v.left-1&&q.right<=v.right+1&&q.top>=v.top-1&&q.bottom<=v.bottom+1;});}).map(({source,dest,text,kind})=>{const n=cell(text,kind||'moving');n.classList.add('v1c-flight');anchor.append(n);return{n,source,dest,release:kind==='release'};});status.textContent='Pending: '+steps[to].label+'. Displayed storage and completed results remain at the preceding endpoint until this operation finishes.';
  let progress=0;
  const paint=()=>{const r=anchor.getBoundingClientRect();flight.forEach(({n,source,dest,release})=>{const a=source.getBoundingClientRect(),b=dest.getBoundingClientRect();n.style.left=(a.left-r.left)+'px';n.style.top=(a.top-r.top-16)+'px';n.style.width=Math.min(Math.max(a.width,38),86)+'px';n.style.height=Math.min(Math.max(a.height,24),38)+'px';n.style.transform=`translate(${(b.left-a.left)*progress}px,${(b.top-a.top)*progress}px)`;if(release)n.style.opacity=String(1-progress);});};
  let resizeFrame=0;const resize=()=>{if(!resizeFrame)resizeFrame=requestAnimationFrame(()=>{resizeFrame=0;paint();});};
  const observer=new ResizeObserver(resize);observer.observe(anchor);observer.observe(source);
  const relocation=new MutationObserver(resize);relocation.observe(outer,{childList:true,subtree:true});
  const cleanup=()=>{observer.disconnect();relocation.disconnect();cancelAnimationFrame(resizeFrame);window.removeEventListener('resize',resize);signal.removeEventListener('abort',cleanup);if(clearResize===cleanup)clearResize=()=>{};};clearResize=cleanup;signal.addEventListener('abort',cleanup,{once:true});window.addEventListener('resize',resize,{passive:true});
  onFrame(t=>{progress=t;paint();});
 }});return controller;
};})();