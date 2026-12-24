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
 const cameraOptions=[["whole", "Whole original drawing", "0 0 256.316 209.487"], ["packed", "Packed tiles and block indices", "86 91.877 109 117.61"]];const cameraLabel=el('label','v1c-source-camera','Inspect source '),camera=el('select');camera.setAttribute('aria-label','Inspect source geometry');for(const[v,t]of cameraOptions){const o=el('option','',t);o.value=v;camera.append(o);}cameraLabel.append(camera);camera.addEventListener('change',()=>{controller.pause();if(controller.state.target!==null)controller.go(controller.state.index);source.setAttribute('viewBox',cameraOptions.find(x=>x[0]===camera.value)[2]);syncFocus();});
 const sourcePaths=[...source.querySelectorAll('path')],byFill=color=>sourcePaths.filter(p=>p.getAttribute('fill')===color);
 const sourceBox=n=>{if(n.tagName==='rect')return{x:+n.getAttribute('x'),y:+n.getAttribute('y'),w:+n.getAttribute('width'),h:+n.getAttribute('height')};const v=n.getAttribute('d').match(/-?\d*\.?\d+(?:e[+-]?\d+)?/gi).map(Number),m=new DOMMatrix(n.getAttribute('transform')||undefined),ps=[0,2,4,6].map(i=>new DOMPoint(v[i],v[i+1]).matrixTransform(m));return{x:Math.min(...ps.map(p=>p.x)),y:Math.min(...ps.map(p=>p.y)),w:Math.max(...ps.map(p=>p.x))-Math.min(...ps.map(p=>p.x)),h:Math.max(...ps.map(p=>p.y))-Math.min(...ps.map(p=>p.y))};};
 const sourceLabel=(b,text,color='#17242b')=>{const g=sv('g'),bg=sv('rect',{x:b.x+.5,y:b.y+.5,width:b.w-1,height:b.h-1,fill:'#e3f2fa'}),t=sv('text',{x:b.x+b.w/2,y:b.y+b.h/2,'dominant-baseline':'middle','text-anchor':'middle','font-family':'sans-serif','font-size':Math.min(5,b.w/3.5),fill:color},text);g.append(bg,t);sourceLayer.append(g);return{g,t,b};};
 let updateSource=()=>{},sourceTransition=()=>{};

 

 if(source.getAttribute('viewBox')!=='0 0 256.316 209.487')throw Error('Review source tile mapping');
 const blueColors=['rgb(32.939148%, 51.371765%, 85.096741%)','rgb(9.020996%, 26.667786%, 58.822632%)','rgb(56.861877%, 69.410706%, 92.939758%)'],blue=sourcePaths.filter(n=>blueColors.includes(n.getAttribute('fill'))),green=byFill('rgb(85.882568%, 99.215698%, 65.098572%)').sort((a,b)=>{const x=sourceBox(a),y=sourceBox(b);return Math.abs(x.y-y.y)>.05?x.y-y.y:x.x-y.x;}),orange=byFill('rgb(98.039246%, 83.137512%, 68.624878%)').sort((a,b)=>{const x=sourceBox(a),y=sourceBox(b);return Math.abs(x.y-y.y)>.05?x.y-y.y:x.x-y.x;}),inputCells=byFill('rgb(91.372681%, 87.057495%, 86.274719%)').sort((a,b)=>{const x=sourceBox(a),y=sourceBox(b);return Math.abs(x.y-y.y)>.05?x.y-y.y:x.x-y.x;});
 if(blue.length!==108||green.length!==36||orange.length!==6||inputCells.length!==36)throw Error('Block source object count changed');
 const dotProduct=sourcePaths.filter(n=>n.getAttribute('stroke')==='rgb(100%, 0%, 0%)');
 // The two red glyph groups after the leader spell "Dot Product".
 const leader=dotProduct.find(n=>n.nextElementSibling?.getAttribute('fill')==='rgb(100%, 0%, 0%)');
 for(let g=leader?.nextElementSibling;g?.getAttribute('fill')==='rgb(100%, 0%, 0%)';g=g.nextElementSibling)dotProduct.push(g);
 const otherPackedWeights=[];
 const showDotProduct=visible=>{
   dotProduct.forEach(n=>n.style.opacity=visible?'1':'0');
   otherPackedWeights.forEach(n=>n.style.visibility=visible?'hidden':'visible');
 };
 const indices=[[1,2],[1,3],[2,3]],blocks=indices.flatMap((row,i)=>row.map(c=>({r:i+1,c}))),a=[[1,2,3],[4,5,6],[7,8,9]],cw=sourceBox(green[0]).w,ch=sourceBox(green[0]).h;
 const indexBounds=orange.map(sourceBox);
 const yTexts=[],srcOuts=[],srcInputs=[];
 for(let r=0;r<9;r++){const gb=sourceBox(green[r*4]),ib=sourceBox(inputCells[r*4]);const t=sv('text',{x:gb.x+gb.w/2,y:gb.y+gb.h/2,'dominant-baseline':'middle','text-anchor':'middle','font-size':4.4,'font-weight':'600','data-source-output-row':r,'font-family':'sans-serif',fill:'#17242b'},'0');sourceLayer.append(t);yTexts.push(t);sourceLayer.append(sv('text',{x:ib.x+ib.w/2,y:ib.y+ib.h/2,'dominant-baseline':'middle','text-anchor':'middle','font-size':4.4,'font-weight':'600','font-family':'sans-serif',fill:'#17242b'},String(r+1)));if(r%3===0){const out=sv('rect',{x:gb.x,y:gb.y,width:gb.w,height:gb.h*3,fill:'transparent'}),inp=sv('rect',{x:ib.x,y:ib.y,width:ib.w,height:ib.h*3,fill:'transparent'});sourceLayer.append(out,inp);srcOuts.push(out);srcInputs.push(inp);}}
 green.forEach((n,k)=>{if(k%4)n.style.opacity='.28';});inputCells.forEach((n,k)=>{if(k%4)n.style.opacity='.28';});
 const packed=blue.map(sourceBox).filter(b=>b.x>90),px=Math.min(...packed.map(b=>b.x)),py=Math.min(...packed.map(b=>b.y)),scalarW=packed[0].w,scalarH=packed[0].h,tileW=scalarW*3,tileH=scalarH*3;
 blue.forEach(n=>{const b=sourceBox(n);const label=sv('text',{x:b.x+b.w/2,y:b.y+b.h/2,'dominant-baseline':'middle','text-anchor':'middle','data-source-weight':'1','font-size':4.2,'font-family':'sans-serif',fill:n.getAttribute('fill')===blueColors[1]?'white':'#0a2249'},'1');
   // The printed outline crosses the next packed row below the dot product.
   if(b.x>=px && b.y>py+scalarH/2)otherPackedWeights.push(label);
   sourceLayer.append(label);
 });
 const tileHit=blocks.map((_,k)=>{const n=sv('rect',{x:px+(k%2)*tileW,y:py+Math.floor(k/2)*tileH,width:tileW,height:tileH,fill:'transparent'});sourceLayer.append(n);return n;}),focus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':1.1}),indexFocus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':.8}),xFocus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':.9}),yFocus=sv('rect',{fill:'none',stroke:'#bd4e00','stroke-width':.9});sourceLayer.append(focus,indexFocus,xFocus,yFocus);
 const tile=region('W · 3×3',3),xin=region('X · 3×1',1),yout=region('Y · 3×1',1);diagram.classList.add('v1c-block-detail');const weightNodes=Array.from({length:9},()=>{const n=cell('1');tile.append(n);return n;}),xs=Array.from({length:3},()=>{const n=cell('','pink');xin.append(n);return n;}),ys=Array.from({length:3},()=>{const n=cell('0','green');yout.append(n);return n;});
 const magnificationLabel=el('p','v1c-detail-label');
 const operands=({r,c})=>`W(${r},${c}) × X${c}`;
 const rows=block=>`${(block-1)*3+1}–${block*3}`;
 const read=({r,c})=>`In block row ${r}, index ${c} selects activation rows ${rows(c)} for output rows ${rows(r)}.`;
 let partial=[0,0,0];
 steps=[{label:'Start with zero output accumulators',description:'The orange cells store one-based block-column indices. Each packed block row determines the output block. The first input column contains the values 1 through 9, and all output entries start at zero.',evidence:{partial:[...partial],tiles:0}}];
 blocks.forEach(({r,c},k)=>{
   const input=a[c-1];
   partial[r-1]+=sum(input);
   steps.push({label:`Block row ${r}, index ${c} · ${operands({r,c})}`,description:`Index ${c} selects X${c} = [${input.join(', ')}]. Block row ${r} determines the output block Y${r}. Each row of the blue tile contains three ones, so each outlined output entry gains ${sum(input)} and now holds ${partial[r-1]}.`,evidence:{partial:[...partial],tiles:k+1,r,c,k}});
 });
 steps.push({label:'All output rows complete',description:`All 6 stored tiles have contributed to the first output column. Each row of Y1 now holds ${partial[0]}, each row of Y2 holds ${partial[1]}, and each row of Y3 holds ${partial[2]}. This column required 54 scalar multiply-accumulates instead of 81 because the kernel skips the 3 empty tiles.`,evidence:{partial:[...partial],tiles:6,complete:true}});
 const outline=(node,b)=>{for(const[k,v]of Object.entries({x:b.x,y:b.y,width:b.w,height:b.h}))node.setAttribute(k,v);};
 function selectBlock(e) {
   showDotProduct(false);
   root.dataset.activeBlockCoordinate=e.r+','+e.c;
   outline(focus,sourceBox(tileHit[e.k]));
   outline(indexFocus,indexBounds[e.k]);
   outline(xFocus,sourceBox(srcInputs[e.c-1]));
   outline(yFocus,sourceBox(srcOuts[e.r-1]));
 }
 function draw(i) {
   root.querySelectorAll('.v1c-flight').forEach(n => n.remove());
   const e = steps[i].evidence;
   const active = e.k !== undefined;
   if (!active) {
     root.dataset.activeBlockCoordinate = '';
     showDotProduct(!e.complete);
   }
   [focus, indexFocus, xFocus, yFocus].forEach(n => n.style.visibility = active ? 'visible' : 'hidden');
   yFocus.setAttribute('stroke', e.complete ? '#1b7f37' : '#bd4e00');
   yFocus.setAttribute('stroke-width', e.complete ? '1.5' : '.9');
   if (active) {
     selectBlock(e);
   } else if (e.complete) {
     const first = sourceBox(srcOuts[0]), last = sourceBox(srcOuts[2]);
     outline(yFocus, {x:first.x, y:first.y, w:first.w, h:last.y+last.h-first.y});
     yFocus.style.visibility = 'visible';
   }
   yTexts.forEach((node, row) => node.textContent = String(e.partial[Math.floor(row/3)]));
   const {r,c} = active ? e : blocks[0];
   const groups = e.partial.map(value => '[' + Array(3).fill(value).join(', ') + ']');
   status.textContent = `${e.tiles} of ${blocks.length} block products complete (${e.tiles*3*3} scalar MACs). First output column: ${groups.join(' · ')}. The packed array stores ${blocks.length*3*3} weights and one block-column index per tile.`;
   diagram.hidden = magnificationLabel.hidden = Boolean(e.complete);
   if (e.complete) {
     const terms = indices[0].map(col => sum(a[col-1]));
     cue.textContent = 'The green outline marks the completed first output column. The other output columns are schematic.';
     equation.textContent = `In the first block row, W(1,1) multiplies X1 and W(1,2) multiplies X2. Each row of Y1 receives the sum ${terms.join(' + ')} = ${e.partial[0]}.`;
   } else {
     xs.forEach((node, k) => node.textContent = String(a[c-1][k]));
     ys.forEach(node => node.textContent = String(e.partial[r-1]));
     magnificationLabel.textContent = active ? `Completed ${operands(e)} → Y${r}` : 'The first read uses W(1,1), X1 and Y1';
     cue.textContent = active ? read(e)
       : 'Red outlines mark the first packed weight row, its indices 1 and 2, the first six entries of the first input column, and the first output cell.';
     equation.textContent = `The selected tile contributes ${a[c-1].map(v => '1 × '+v).join(' + ')} = ${sum(a[c-1])} per output row.`;
   }
   root.dataset.sourceBlueCells = '108';
 }
 function prepare(i){
   const e=steps[i].evidence;
   if(e.k===undefined)return;
   diagram.hidden=magnificationLabel.hidden=false;
   [focus,indexFocus,xFocus,yFocus].forEach(n=>n.style.visibility='visible');
   selectBlock(e);
   const input=a[e.c-1],dest=srcOuts[e.r-1],retained=steps[current].evidence.partial[e.r-1];
   xs.forEach((n,k)=>n.textContent=String(input[k]));
   ys.forEach(n=>n.textContent=String(retained));
   magnificationLabel.textContent=`Selected operands ${operands(e)} → Y${e.r}`;
   equation.textContent=`The pending contribution is ${input.map(v=>'1 × '+v).join(' + ')} = ${sum(input)} per row. Y${e.r} retains ${retained} per row until the read completes.`;
   cue.textContent=`Pending read. ${read(e)} The output sums and MAC count remain unchanged until the read completes.`;
   tracks=[{source:tileHit[e.k],dest,text:`W(${e.r},${e.c})`},{source:srcInputs[e.c-1],dest,text:`+${sum(input)}`}];
 }
 function render(i,{stage,details}){clearResize();current=i;tracks=[];if(!stage.contains(anchor))stage.append(anchor);if(!details.contains(detail))details.append(magnificationLabel,diagram,status,detail);draw(i);syncFocus();root.dataset.lessonState=String(i);root.dataset.stateEvidence=JSON.stringify(steps[i].evidence||{});}
 const controller=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Follow 6 nonzero 3 × 3 weight blocks. Each block-column index selects input rows, and the packed block row determines which output rows receive the product.',viewControls:cameraLabel,title:"How do block-column indices select input rows?",scope:"The 3 × 3 grid contains six stored 3 × 3 tiles. The one-based block-column indices are 1 and 2, 1 and 3, and 2 and 3 in successive block rows. In this example, every stored weight is 1 and the first input column contains 1–9. The colors do not encode these example values.",steps,render,transition:({to,onFrame,signal})=>{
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