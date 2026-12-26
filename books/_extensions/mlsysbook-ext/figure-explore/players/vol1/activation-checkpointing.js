/* The original five activation positions, with inspectable allocation and last use. */
(() => {
  'use strict';
  const NS='http://www.w3.org/2000/svg';
  const make=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;};
  const values=[.5],weights=[1,1,1,1];for(const w of weights)values.push(Math.tanh(w*values.at(-1)));
  const fmt=n=>Number(n).toFixed(3),steps=[];let live=['checkpoint',null,null,null,null],gradients=[null,null,null,null],adjoint=null,recomputed=0,computed=0;
  function state(label,description,kind,at,phase='forward',equation=''){steps.push({label,description,kind,at,phase,equation,live:[...live],gradients:[...gradients],adjoint,recomputed,computed});}
  function forward(i){live[i]=i===3?'checkpoint':'temporary';computed=i;state(`Compute a${i}${i===3?' and save its checkpoint':''}`,`Layer ${i} reads a${i-1} and produces a${i} = ${fmt(values[i])}. ${i===3?'Retain this boundary for backward.':'The new output remains live until its forward consumer finishes.'}`,'compute',i,'forward',`a${i} = tanh(1 × ${fmt(values[i-1])}) = ${fmt(values[i])}`);}
  function discard(i){live[i]=null;state(`Discard a${i}`,`The next layer has finished reading a${i}. The forward pass drops this activation, leaving a dashed gray circle. The backward pass will need its value again.`,'release',i);}
  state('Keep the input checkpoint','The five circles in each row name activation boundaries a0 through a4. Save a0; a3 will be the other checkpoint. The two rows show phases of the same chain, not two copies of its storage.','start',0);
  forward(1);forward(2);discard(1);forward(3);discard(2);forward(4);
  adjoint=1;state('The loss consumes the output','Use the toy loss L = a4, so the backward seed is dL/da4 = 1. The loss has finished reading a4. The chapter’s algorithm keeps the final output. This drawing shows a different schedule that discards a4 and recomputes it from a3.','loss',4);
  live[4]=null;state('Discard the output value','Solid green circles mark stored checkpoints a0 and a3. Dashed gray circles mark the dropped activations. The backward seed alone cannot supply the values needed for the layer derivatives.','release',4);
  const forwardEnd=steps.at(-1);
  function reconstruct(i){if(!live[i-1])throw new Error('Recomputation input missing.');live[i]='reconstructed';recomputed++;state(`Recompute a${i} from a${i-1}`,`${live[i-1]==='checkpoint'?'Replay starts at the nearest stored checkpoint to the left.':'Replay from checkpoint a0 continues through the recomputed a1.'} Layer ${i} runs forward on a${i-1} = ${fmt(values[i-1])} to recompute a${i} = ${fmt(values[i])} (call ${recomputed}). The orange activation remains live until layer ${i} finishes its backward step.`,'recompute',i,'backward',`a${i} = tanh(1 × ${fmt(values[i-1])}) = ${fmt(values[i])}`);}
  function backward(i){if(!live[i]||!live[i-1])throw new Error('Backward activation missing.');const incoming=adjoint,dz=incoming*(1-values[i]*values[i]);gradients[i-1]=dz*values[i-1];adjoint=dz*weights[i-1];state(`Backward layer ${i}`,`Read retained a${i-1} = ${fmt(values[i-1])} and a${i} = ${fmt(values[i])} to compute parameter gradient dL/dw${i} = ${fmt(gradients[i-1])} and pass activation gradient dL/da${i-1} = ${fmt(adjoint)} left. Both activations stay allocated until the next release step.`,'backward',i,'backward',`dL/dw${i} = ${fmt(incoming)} × (1 − ${fmt(values[i])}²) × ${fmt(values[i-1])} = ${fmt(gradients[i-1])}`);}
  function release(i){live[i]=null;state(`Release a${i} after its last use`,`The last backward consumer of a${i} has finished. Its activation slot can be reused; already computed parameter gradients remain retained.`,'release',i,'backward');}
  reconstruct(4);backward(4);release(4);reconstruct(1);reconstruct(2);backward(3);release(3);backward(2);release(2);backward(1);release(1);release(0);
  state('Gradients remain; activation slots are free','The four parameter gradients are complete. At most four activations (a0 through a3) were held at once, not all five, at the cost of three replayed layer calls. These counts exclude other training memory and do not measure elapsed time.','complete',0,'backward');
  window.MLSysFigureLessons=window.MLSysFigureLessons||{};
  window.MLSysFigureLessons['original-activation-checkpointing']=async(root,{outer,verifiedArtwork})=>{
    if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw new Error('Verified checkpoint artwork and shared player required.');
    root.classList.add('mlsys-original-activation-checkpointing');const svg=verifiedArtwork.cloneNode(true);svg.removeAttribute('width');svg.removeAttribute('height');svg.setAttribute('role','img');svg.setAttribute('aria-label','Green circles mark stored checkpoints, blue circles show temporary outputs, and dashed gray circles mark dropped activations. Backward steps proceed left. Forward replay proceeds right from the nearest stored checkpoint to recompute the orange activations.');const originalBox=svg.getAttribute('viewBox');if(originalBox!=='0 0 341.117 73.672')throw new Error('Checkpoint artwork geometry changed.');
    const circles=[...svg.querySelectorAll('path[stroke]')].filter(p=>p.getAttribute('d')?.includes(' C ')&&p.getAttribute('d').includes(' Z '));if(circles.length!==10)throw new Error('Expected the original ten activation circles.');
    // The clipped a4 circles have separate printed fills. Only the state-dependent fill should show.
    for(const circle of circles)if(circle.getAttribute('fill')==='none'){
      const fillGroup=circle.parentElement.previousElementSibling;
      if(fillGroup?.matches('g[clip-path]'))fillGroup.style.display='none';
    }
    const centers=circles.map(p=>{const d=p.getAttribute('d').match(/-?\d*\.?\d+(?:e[+-]?\d+)?/gi).map(Number),m=new DOMMatrix(p.getAttribute('transform')||undefined);const point=new DOMPoint(d[0]-11.337,d[1]).matrixTransform(m);return{x:point.x,y:point.y};});
    const layer=make('g',{'data-checkpoint-overlay':''}),motion=make('g',{'aria-hidden':'true'});svg.append(layer,motion);
    const labels=centers.map((c,i)=>{const group=make('g',{'data-activation-node':String(i)});const mask=make('circle',{cx:c.x,cy:c.y,r:10.5,fill:'white'}),name=make('text',{x:c.x,y:c.y-1.5,'text-anchor':'middle','font-size':5.6,'font-family':'sans-serif',fill:'#17242b'},`a${i%5}`),value=make('text',{x:c.x,y:c.y+4.5,'text-anchor':'middle','font-size':5.2,'font-family':'sans-serif',fill:'#17242b'},'');group.append(mask,name,value);layer.append(group);return{group,mask,name,value};});
    const focus=make('circle',{r:13,fill:'none',stroke:'#005f8e','stroke-width':1.2,'data-mlsys-focus':''});const inputFocus=focus.cloneNode(false);layer.append(focus,inputFocus);
    // The artwork draws the backward shafts from a4 to a1, each followed by its arrowhead.
    const backwardArrows=[...svg.querySelectorAll('path[stroke][d*=" L "]')].slice(-4).reverse();
    function highlightBackward(s){
      const active=s.kind==='backward';
      inputFocus.style.visibility=active?'visible':'hidden';
      if(active){
        const input=centers[5+s.at-1];
        inputFocus.setAttribute('cx',input.x);
        inputFocus.setAttribute('cy',input.y);
      }
      backwardArrows.forEach((shaft,i)=>{
        const selected=active&&s.at===i+1;
        shaft.style.stroke=selected?'#005f8e':'';
        shaft.style.strokeWidth=selected?'1.8':'';
        shaft.nextElementSibling.style.fill=selected?'#005f8e':'';
      });
    }
    // Final endpoint: the whole backward row (every slot free) is the step's focus.
    const rowFocus=make('rect',{x:88,y:32,width:254,height:27,rx:6,fill:'none',stroke:'#005f8e','stroke-width':1.2,'data-mlsys-focus':''});layer.append(rowFocus);
    // Static Stored/Recomputed captions become a state-derived legend below.
    layer.append(make('rect',{x:90,y:59,width:245,height:14,fill:'white'}));
    // Views: the whole chain padded so the focus ring (r = 13 around a circle at the art's edge) keeps
    // a margin; Follow is a 145-unit window that puts the focus right of center, so the left neighbor it
    // reads stays in view, and pins the row names in a white column while the art's own names are cropped.
    const WHOLE='0 -10 358 83.672',FOLLOW_W=145,PIN_W=42,FOCUS_AT=115;
    const pin=make('g',{'data-row-labels':'','aria-hidden':'true'});pin.append(make('rect',{x:0,y:-10,width:PIN_W,height:83.672,fill:'white'}),make('line',{x1:PIN_W,y1:-6,x2:PIN_W,y2:62,stroke:'#c4cbd0','stroke-width':.5}));
    for(const[text,y]of [['Forward Pass',centers[0].y],['Backward Pass',centers[5].y]])pin.append(make('text',{x:PIN_W-2.5,y,'text-anchor':'end','dominant-baseline':'middle','font-size':5.2,'font-family':'sans-serif',fill:'#17242b'},text));
    const viewport=document.createElement('div');viewport.className='checkpoint-viewport';viewport.append(svg);
    const viewLabel=document.createElement('label');viewLabel.className='checkpoint-view';viewLabel.textContent='Diagram view ';const view=document.createElement('select');view.setAttribute('aria-label','Diagram view');for(const [value,text]of [['follow','Follow'],['whole','Whole']]){const o=document.createElement('option');o.value=value;o.textContent=text;view.append(o);}view.value=matchMedia('(max-width:600px)').matches?'follow':'whole';viewLabel.append(view);
    // Color key directly under the drawing it explains (kept uncovered by the dock and pill).
    const legend=document.createElement('p');legend.className='checkpoint-legend';legend.dataset.mlsysKeep='';
    for(const[kind,text]of [['checkpoint','Stored checkpoint'],['temporary','Temporary forward output'],['reconstructed','Recomputed activation'],['empty','Dropped activation'],['absent','Not in memory']]){const item=document.createElement('span');item.className='checkpoint-key';const sw=document.createElement('span');sw.className='checkpoint-swatch';sw.dataset.kind=kind;sw.setAttribute('aria-hidden','true');item.append(sw,document.createTextNode(text));legend.append(item);}
    const inventory=document.createElement('p');inventory.className='checkpoint-inventory';inventory.setAttribute('aria-live','off');
    // One readout zone under the narration (live slots + gradients), then one disclosure.
    const readoutZone=document.createElement('div');readoutZone.className='checkpoint-readout';
    const gradientBox=document.createElement('div');gradientBox.className='checkpoint-gradients';gradientBox.setAttribute('aria-label','Retained parameter gradients');const gradientNodes=gradients.map((_,i)=>{const n=document.createElement('span');n.dataset.gradient=String(i+1);gradientBox.append(n);return n;});
    const detail=document.createElement('details'),summary=document.createElement('summary'),formula=document.createElement('p');summary.textContent='Inspect the local calculation';detail.append(summary,formula);let current=0;
    function follow(index){const s=steps[index];let left=0;if(view.value==='whole'||s.kind==='complete')svg.setAttribute('viewBox',WHOLE);else{left=Math.max(0,Math.min(358-FOLLOW_W,centers[s.at].x-FOCUS_AT));svg.setAttribute('viewBox',`${left} -10 ${FOLLOW_W} 83.672`);}
      pin.style.display=left>5?'':'none';pin.setAttribute('transform',`translate(${left} 0)`);}
    view.addEventListener('change',()=>follow(current));
    function replayArrow(s){layer.querySelectorAll('[data-replay-arrow]').forEach(n=>n.remove());
      if(s.kind==='loss'){
        const a=centers[4],b=centers[9],y=b.y+20.5;
        const g=make('g',{'data-replay-arrow':'','data-mlsys-keep':''});
        // Route the pointer outside the dimmed backward a4 to the highlighted output.
        g.append(
          make('path',{d:`M ${b.x+15} ${y} H ${a.x+19} V ${a.y} H ${a.x+15}`,stroke:'#b45100','stroke-width':1.1,fill:'none'}),
          make('path',{d:`M ${a.x+18} ${a.y-2} L ${a.x+15} ${a.y} L ${a.x+18} ${a.y+2}`,stroke:'#b45100','stroke-width':1.1,fill:'none'}),
          make('rect',{x:b.x-47,y:y-5.5,width:62,height:11,rx:2,fill:'#ffe5cc',stroke:'#b45100','stroke-width':.8}),
          make('text',{x:b.x-16,y,'text-anchor':'middle','dominant-baseline':'middle','font-size':5.6,'font-weight':'700','font-family':'sans-serif',fill:'#8f3b00'},'L = a4 → dL/da4 = 1')
        );
        layer.append(g);return;
      }
      if(s.kind!=='recompute')return;const a=centers[s.at-1+5],b=centers[s.at+5],y=29;const g=make('g',{'data-replay-arrow':''});g.append(make('path',{d:`M ${a.x} ${y} L ${b.x-3} ${y}`,stroke:'#cc5500','stroke-width':.8,'stroke-dasharray':'2 1',fill:'none'}),make('path',{d:`M ${b.x-3} ${y-1.6} L ${b.x} ${y} L ${b.x-3} ${y+1.6}`,stroke:'#cc5500','stroke-width':.8,fill:'none'}),make('text',{x:(a.x+b.x)/2,y:y-3,'text-anchor':'middle','font-size':4.4,'font-family':'sans-serif',fill:'#8f3b00'},'replay forward'));layer.append(g);}
    function paintNodes(s){
      labels.forEach((label,i)=>{
        const at=i%5,isBack=i>=5,active=(s.phase==='backward')===isBack;
        // The dimmed forward row preserves the checkpoint pattern at the end of the pass.
        const shown=active?s.live[at]:isBack?null:forwardEnd.live[at];
        const dropped=!isBack&&!shown&&at<=s.computed;
        const fill=shown==='checkpoint'?'#d4efdf':shown==='reconstructed'?'#ffe5cc':shown?'#dff2ff':dropped?'#f3f3f3':'white';
        const stroke=shown==='checkpoint'?'#008f45':shown==='reconstructed'?'#cc5500':shown?'#006395':dropped?'#59656d':'#c4cbd0';
        label.group.style.opacity=circles[i].style.opacity=active?'1':'.23';
        label.mask.setAttribute('fill',fill);
        label.value.textContent=shown?fmt(values[at]):'–';
        circles[i].style.fill=fill;
        circles[i].style.stroke=stroke;
        circles[i].style.strokeDasharray=dropped?'2 2':'none';
        label.group.dataset.live=String(!!shown&&active);
      });
    }
    function render(index,{stage,details}){current=index;const s=steps[index];if(!stage.contains(viewport)){layer.append(pin);stage.append(viewport,legend);readoutZone.append(inventory,gradientBox);details.append(readoutZone);}if(!details.contains(detail))details.append(detail);motion.replaceChildren();
      paintNodes(s);
      highlightBackward(s);
      const c=centers[s.at+(s.phase==='backward'?5:0)];focus.setAttribute('cx',c.x);focus.setAttribute('cy',c.y);focus.setAttribute('stroke',s.kind==='loss'?'#b45100':'#005f8e');focus.setAttribute('stroke-width',s.kind==='loss'?'1.8':'1.2');focus.style.visibility=s.kind==='complete'?'hidden':'visible';rowFocus.style.visibility=s.kind==='complete'?'visible':'hidden';
      const names=s.live.flatMap((kind,i)=>kind?[`a${i} (${kind==='reconstructed'?'recomputed':kind})`]:[]);inventory.textContent=`${names.length?`Live activations (${names.length} ${names.length===1?'slot':'slots'}): ${names.join(', ')}.`:'Live activations: none retained.'} Recomputed layer calls: ${s.recomputed}. Weights and completed parameter gradients are separate.`;
      gradientNodes.forEach((node,i)=>{node.textContent=`dL/dw${i+1}: ${s.gradients[i]===null?'waiting':fmt(s.gradients[i])}`;node.dataset.ready=String(s.gradients[i]!==null);});
      formula.textContent=(s.equation||'Toy layers: aᵢ = tanh(wᵢ aᵢ₋₁), all wᵢ = 1; input a0 = 0.5; loss L = a4. Backward needs the layer input and output to compute its parameter gradient.')+' Values are displayed rounded; computation uses unrounded values.';
      root.dataset.checkpointStep=String(index);root.dataset.checkpointLive=s.live.map((x,i)=>x?i:null).filter(x=>x!==null).join(',');root.dataset.checkpointRecomputed=String(s.recomputed);root.dataset.checkpointGradients=String(s.gradients.filter(x=>x!==null).length);root.dataset.checkpointPhase=s.phase;replayArrow(s);follow(index);
    }
    // Compact layout pilot (wide figure). The chain and its color key sit above the bar; the view switch
    // rides above the chain. Intro facts, in step order: backward recomputes a4 from checkpoint a3
    // (reconstruct(4)), then a1 and a2 from checkpoint a0 (reconstruct(1), reconstruct(2)), each before
    // the backward layer that reads it. Mid-move only the target's title shows under "Next ·".
    return window.MLSysOriginalPlayer.create({root,outer,title:'Which activations must survive until backward?',scope:'The five circles in each row name activation boundaries a0 through a4. The toy chain has four deterministic layers. The drawing saves a0 and a3 and replays a4 after the loss reads it. The chapter’s algorithm keeps a4. Weights stay fixed. Layers use tanh(w × input), w = 1, input a0 = 0.5, loss L = a4. Colors and counts describe activation lifetime, not total memory or a speedup.',
      layout:'compact',intro:'Trace leftward backpropagation across activation boundaries a0 through a4 as forward replay recomputes dropped activations from stored checkpoints a0 and a3.',viewControls:viewLabel,
      steps:steps.map(step=>({...step})),render,transition:({from,to,onFrame})=>{const s=steps[to],row=s.phase==='backward'?5:0;follow(to);replayArrow(s);if(s.phase==='backward'&&steps[from].phase==='forward'){paintNodes({...steps[from],phase:s.phase});}if(s.kind==='release'){const old=labels[s.at+row];onFrame(t=>old.group.style.opacity=String(1-t*.8));return;}if(!['compute','recompute','backward'].includes(s.kind))return;const source=s.kind==='backward'?centers[s.at+5]:centers[s.at-1+row],dest=centers[s.kind==='backward'?s.at-1+5:s.at+row];const packet=make('g');packet.append(make('rect',{x:-13,y:-5.5,width:26,height:11,rx:2,fill:s.kind==='backward'?'#e5e9ee':s.kind==='recompute'?'#ffe5cc':'#dff2ff',stroke:'#59656d','stroke-width':.6}),make('text',{'text-anchor':'middle','dominant-baseline':'middle','font-size':4.7,'font-family':'sans-serif',fill:'#17242b'},s.kind==='backward'?'gradient':fmt(values[s.at-1])));motion.append(packet);onFrame(t=>packet.setAttribute('transform',`translate(${source.x+(dest.x-source.x)*t} ${source.y+(dest.y-source.y)*t})`));}});
  };
})();
