(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons["original-v1-grad-accumulation"]=async(root,{outer,verifiedArtwork})=>{
if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified gradient accumulation drawing required');root.classList.add("original-v1-grad-accumulation");const svg=verifiedArtwork.cloneNode(true);svg.removeAttribute('width');svg.removeAttribute('height');
const [left,top,width,height]=svg.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number);
if(left!==0||top!==0||![413.442,424.781].includes(width)||height!==108.215)throw Error('Original gradient geometry changed');
// Only the micro-batch column widens. All subsequent columns move together.
const shift=width-413.442;
svg.setAttribute('viewBox',`-8 -8 ${width+20} 160`);
const ns='http://www.w3.org/2000/svg',subs='₀₁₂₃';
function add(tag,attrs,text){
  const n=document.createElementNS(ns,tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
  // Keep Unicode subscripts in the label and enlarge their small glyphs.
  if(tag==='text'&&text!=null){
    for(const part of text.split(/([₀₁₂₃])/)){
      if(part)n.append(subs.includes(part)?add('tspan',{'font-family':'Helvetica Neue, DejaVu Sans, system-ui, sans-serif','font-size':'1.25em'},part):part);
    }
  }else if(text!=null)n.textContent=text;
  return n;
}
const layer=add('g',{});svg.append(layer);const viewport=document.createElement('div');viewport.className='vb-diagram';viewport.append(svg);const status=document.createElement('p');status.className='vb-readout';let overlay;
const highlight={stroke:'#b45100','stroke-width':1.6,'data-mlsys-focus':''};
function stamp(x,y,w,h,text,fill,active=false,size=6.3){
  const g=add('g',{});
  const label=add('text',{x:x+w/2,y:y+h/2,'text-anchor':'middle','dominant-baseline':'middle','font-family':'sans-serif','font-size':size,'font-weight':active?'700':'500',fill:'#142832'},text);
  g.append(add('rect',{x,y,width:w,height:h,fill,...(active?{...highlight,rx:1.5}:{})}),label);
  layer.append(g);
  return g;
}
const mobile=add('svg',{viewBox:'-12 0 324 446',class:'vb-mobile','aria-label':'The same three loss-gradient rows, accumulated once, adapted for a narrow screen'});viewport.append(mobile);
function mobileDraw(i,live,done,sum){
  mobile.replaceChildren();
  const outline=(active,stroke)=>active?{...highlight,'stroke-width':2.5}:{stroke};
  for(let row=1;row<=3;row++){
    const y=18+(row-1)*78,sub=subs[row];
    mobile.append(
      add('rect',{x:5,y,width:132,height:58,rx:3,fill:['#ddf8b3','#fbe3e9','#d3f2fc'][row-1],...outline(live===row||i===2*row,'#007a9c')}),
      add('text',{x:71,y:y+20,'text-anchor':'middle','font-size':13,fill:'#142832'},`Micro-batch ${row} → L${sub}`),
      add('text',{x:71,y:y+42,'text-anchor':'middle','font-size':12,fill:'#142832'},live===row?`A${sub} live`:done>=row?`A${sub} released`:'not evaluated'),
      add('path',{d:`M137 ${y+29} H160`,stroke:'#667575',fill:'none'}),
      add('rect',{x:160,y,width:125,height:58,rx:3,fill:'#f5d9fb',...outline(i===2*row||i===8,'#7f3985')}),
      add('text',{x:222,y:y+33,'text-anchor':'middle','font-size':13,fill:'#142832'},`g${sub} ${done>=row?i===8?'consumed':'added':'pending'}`),
      add('path',{d:`M285 ${y+29} H296 V274 H150 V287`,stroke:'#667575',fill:'none'})
    );
  }
  mobile.append(
    add('rect',{x:20,y:287,width:260,height:58,rx:3,fill:'#f8d6b2',...outline([2,4,6,8].includes(i),'#b66016')}),
    add('text',{x:150,y:309,'text-anchor':'middle','font-size':13,fill:'#142832'},'Persistent accumulator'),
    add('text',{x:150,y:332,'text-anchor':'middle','font-size':15,fill:'#142832'},sum),
    add('path',{d:'M150 345 V370',stroke:'#667575',fill:'none'}),
    add('rect',{'data-mlsys-keep':'',x:20,y:370,width:260,height:50,rx:3,fill:'#e1f4de',...outline(i===7,'#276b35')}),
    add('text',{x:150,y:401,'text-anchor':'middle','font-size':14,fill:'#142832'},i>=7?'θ₁ · updated once':'θ₀ · fixed weights')
  );
  __syncFocusGuard(mobile);
}
const steps=[
  {"label": "Empty accumulator", "description": "Weights start at θ₀ and the persistent gradient accumulator starts at zero. None of the 3 micro-batches have been evaluated yet, and no activations are live.", "menu": "Empty accumulator"},
  {"label": "Forward micro-batch 1", "description": "Micro-batch 1 runs forward at weights θ₀ and saves activations A₁ for backward. Its mean loss divided by three gives L₁, this micro-batch’s share of the effective batch mean loss.", "menu": "Forward 1"},
  {"label": "Backward micro-batch 1", "description": "Backward on L₁ writes its gradient g₁ into the persistent accumulator. Because L₁ includes the one-third weight, g₁ does too. Backward then releases A₁.", "menu": "Backward 1"},
  {"label": "Forward micro-batch 2", "description": "Micro-batch 2 runs forward using the same weights θ₀ to produce L₂ and allocates A₂ in the freed activation memory while g₁ stays in the accumulator.", "menu": "Forward 2"},
  {"label": "Backward micro-batch 2", "description": "Backward on L₂ adds g₂ in-place to form g₁ + g₂ in the persistent accumulator and releases A₂. Weights remain at θ₀.", "menu": "Backward 2"},
  {"label": "Forward micro-batch 3", "description": "Micro-batch 3 runs forward at the same weights θ₀ to produce L₃ and allocates A₃ (still only 1 micro-batch of activations live at a time) while g₁ + g₂ persists.", "menu": "Forward 3"},
  {"label": "Backward micro-batch 3", "description": "Backward on L₃ adds g₃ into the accumulator to complete the 3-micro-batch sum g₁ + g₂ + g₃ and frees A₃.", "menu": "Backward 3"},
  {"label": "Update parameters once", "description": "The optimizer applies g₁ + g₂ + g₃ once. Each loss is one third of its micro-batch mean loss, so the sum equals the gradient of the effective batch mean loss at θ₀.", "menu": "Update once"},
  {"label": "Clear for next effective batch", "description": "After the single optimizer step to θ₁, clear the accumulator for the next effective batch. Only one micro-batch of activations was live at a time, at the cost of three sequential forward and backward passes.", "menu": "Clear buffer"}
];
// The shared player rebuilds option text as moves start and finish.
// Keep its counter and pending arrow, and leave narration titles intact.
function shortenMenu(){
  const menu=root.querySelector('.mlsys-original-sequence select');
  if(!menu)return;
  function shorten(option){
    const text=option.firstChild;
    const step=steps.find(s=>text.data.endsWith(s.label));
    if(step&&step.menu!==step.label)text.data=text.data.slice(0,-step.label.length)+step.menu;
  }
  Array.from(menu.options).forEach(shorten);
  new MutationObserver(records=>{
    for(const {target} of records)if(target.tagName==='OPTION')shorten(target);
  }).observe(menu,{childList:true,subtree:true});
}
const baseDescriptions=steps.map(s=>s.description);function pending(to){steps[to].description=baseDescriptions[to];const p=root.querySelector('.mlsys-original-narration p');if(p)p.textContent=steps[to].description;}
function render(i,{stage,details}){steps.forEach((s,j)=>s.description=baseDescriptions[j]);if(!viewport.isConnected)stage.append(viewport);if(details&&!status.isConnected)details.append(status);layer.replaceChildren();const live=[1,3,5].includes(i)?(i+1)/2:0,n=i===8?0:Math.min(3,Math.floor(i/2)),done=Math.min(3,Math.floor(i/2));
  const sum=n?Array.from({length:n},(_,j)=>`g${subs[j+1]}`).join(' + '):'zero';
  for(let row=1;row<=3;row++){
    const y=19+(row-1)*30.3,sub=subs[row];
    stamp(14.3,y+1,55+shift,18,`Micro-batch ${row}`,['#ddf8b3','#fbe3e9','#d3f2fc'][row-1],live===row);
    stamp(97.3+shift,y+1,56,18,live===row?`L${sub} · A${sub} live`:done>=row?`L${sub} · A${sub} freed`:'not evaluated',['#ddf8b3','#fbe3e9','#d3f2fc'][row-1],live===row);
    stamp(234.3+shift,y+1,56,18,done>=row?i===8?`g${sub}: consumed`:`g${sub}: added`:'no contribution','#f5d9fb',i===2*row||i===8);
  }
  stamp(346+shift,50,56,18.7,sum,'#f8d6b2',[2,4,6,8].includes(i));
  // Widen leftward below the artwork, keeping the right edge at the arrow.
  stamp(402+shift-90,128-11,90,22,i>=7?'θ₁ · one update':'θ₀ · fixed','#e1f4de',i===7,10);
  layer.append(add('path',{d:`M${402.8+shift} 59.4 H${407+shift} V128 H${405+shift}`,fill:'none',stroke:'#64716b','stroke-width':.8}),add('path',{d:`M${402.4+shift} 128 l4 -2.2 v4.4 z`,fill:'#64716b'}));__syncFocusGuard(svg);mobileDraw(i,live,done,sum);root.dataset.endpoint=String(i);root.dataset.activations=String(live);root.dataset.contributions=String(n);root.dataset.updates=String(i>=7?1:0);status.textContent=`Saved activations: ${live?'A'+subs[live]+' allocated; released after backward':'none retained'} · persistent accumulator: ${sum} · weights: ${i>=7?'θ₁; one optimizer update':'θ₀; no optimizer update'}`;}
const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};[...viewport.querySelectorAll('svg')].forEach(__syncFocusGuard);const player=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Step through 3 equal-sized micro-batches in sequence at fixed weights θ₀ to accumulate g₁ + g₂ + g₃ in one buffer while keeping only 1 micro-batch of activations live.',title:'What survives between micro-batches?',scope:"The objective averages over examples. L₁, L₂, and L₃ each equal one third of the corresponding micro-batch’s mean loss. The micro-batches have equal size, so these losses sum to the effective batch mean loss. The example assumes each example’s computation is independent of its batch companions. No parameter update between micro-batches. Saved-activation labels indicate schematic storage, not a complete memory budget.",steps,render,transition:({to,onFrame})=>{pending(to);if(to===8)return;const row=to<=6?Math.ceil(to/2):3,y=29+(row-1)*30.3;const forward=to%2===1&&to<=5,a=to===7?[374+shift,58]:forward?[42+shift/2,y]:[263+shift,y],b=to===7?[374+shift,127]:forward?[125+shift,y]:[374+shift,58];const token=add('g',{});token.append(add('rect',{x:-18,y:-7,width:36,height:14,rx:2,fill:forward?'#d3f2fc':'#f8d6b2',stroke:'#875000','stroke-width':.6}),add('text',{'text-anchor':'middle','dominant-baseline':'middle','font-size':5,fill:'#142832'},to===7?'optimizer':forward?'activations':`add g${subs[row]}`));layer.append(token);const mt=add('circle',{r:7,fill:'#b66016',stroke:'#4d3300'});mobile.append(mt);const ma=to===7?[150,345]:forward?[25,47+(row-1)*78]:[222,47+(row-1)*78],mb=to===7?[150,390]:forward?[115,47+(row-1)*78]:[150,310];onFrame(p=>{token.setAttribute('transform',`translate(${a[0]+(b[0]-a[0])*p} ${a[1]+(b[1]-a[1])*p})`);mt.setAttribute('cx',ma[0]+(mb[0]-ma[0])*p);mt.setAttribute('cy',ma[1]+(mb[1]-ma[1])*p);});}});
shortenMenu();
return player;
};})();