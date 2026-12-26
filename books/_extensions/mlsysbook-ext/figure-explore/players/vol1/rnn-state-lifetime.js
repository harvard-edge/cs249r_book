/* Original RNN unfolding; the same three hidden states live, wait, and are freed differently in inference and BPTT. */
(()=>{'use strict';
const NAME='original-v1-rnn-state-lifetime',NS='http://www.w3.org/2000/svg';
// Counts come from original-v1-rnn-state-lifetime.calc.py (RNNCompute's Scenarios.ElmanRnnStep in MLSysIM);
// `calc.py --check` asserts this block. The browser performs no arithmetic on lesson values.
// BEGIN calc.py output
const D={"hidden":128,"hidden_text":"128","input":100,"input_text":"100","recurrent_macs":16384,"recurrent_text":"16,384","input_macs":12800,"input_macs_text":"12,800","per_step":29184,"per_step_text":"29,184","steps_drawn":3,"inference_peak":128,"inference_peak_text":"128","training_peak":384,"training_peak_text":"384","input_ahead_text":"38,400","total_text":"87,552","chapter":{"T":1000,"T_text":"1,000","inference_values":128,"training_values":128000,"inference_bytes":512,"training_bytes":512000,"inference_values_text":"128","training_values_text":"128,000","inference_bytes_text":"512","training_bytes_text":"512,000"},"states":[{"mode":"inference","phase":"forward","nodes":["next","blocked","blocked"],"inputs":["pending","pending","pending"],"active":null,"grad":null,"retained":0,"retainedValues":0,"recurrentSteps":0,"recurrentMacs":0,"inputSteps":0,"inputMacs":0,"totalMacs":0,"whhReads":0,"peakValues":128,"retainedText":"0 values","recurrentText":"0","inputText":"0","totalText":"0","peakSoFar":0,"peakSoFarText":"0"},{"mode":"inference","phase":"forward","nodes":["live","next","blocked"],"inputs":["current","pending","pending"],"active":0,"grad":null,"retained":1,"retainedValues":128,"recurrentSteps":1,"recurrentMacs":16384,"inputSteps":1,"inputMacs":12800,"totalMacs":29184,"whhReads":1,"peakValues":128,"retainedText":"1 × 128 = 128 values","recurrentText":"1 × 16,384 = 16,384","inputText":"1 × 12,800 = 12,800","totalText":"29,184","peakSoFar":128,"peakSoFarText":"128"},{"mode":"inference","phase":"forward","nodes":["freed","live","next"],"inputs":["discarded","current","pending"],"active":1,"grad":null,"retained":1,"retainedValues":128,"recurrentSteps":2,"recurrentMacs":32768,"inputSteps":2,"inputMacs":25600,"totalMacs":58368,"whhReads":2,"peakValues":128,"retainedText":"1 × 128 = 128 values","recurrentText":"2 × 16,384 = 32,768","inputText":"2 × 12,800 = 25,600","totalText":"58,368","peakSoFar":128,"peakSoFarText":"128"},{"mode":"inference","phase":"forward","nodes":["freed","freed","live"],"inputs":["discarded","discarded","current"],"active":2,"grad":null,"retained":1,"retainedValues":128,"recurrentSteps":3,"recurrentMacs":49152,"inputSteps":3,"inputMacs":38400,"totalMacs":87552,"whhReads":3,"peakValues":128,"retainedText":"1 × 128 = 128 values","recurrentText":"3 × 16,384 = 49,152","inputText":"3 × 12,800 = 38,400","totalText":"87,552","peakSoFar":128,"peakSoFarText":"128"},{"mode":"training","phase":"forward","nodes":["next","blocked","blocked"],"inputs":["present","present","present"],"active":null,"grad":null,"retained":0,"retainedValues":0,"recurrentSteps":0,"recurrentMacs":0,"inputSteps":3,"inputMacs":38400,"totalMacs":38400,"whhReads":0,"peakValues":384,"retainedText":"0 values","recurrentText":"0","inputText":"3 × 12,800 = 38,400","totalText":"38,400","peakSoFar":0,"peakSoFarText":"0"},{"mode":"training","phase":"forward","nodes":["live","next","blocked"],"inputs":["present","present","present"],"active":0,"grad":null,"retained":1,"retainedValues":128,"recurrentSteps":1,"recurrentMacs":16384,"inputSteps":3,"inputMacs":38400,"totalMacs":54784,"whhReads":1,"peakValues":384,"retainedText":"1 × 128 = 128 values","recurrentText":"1 × 16,384 = 16,384","inputText":"3 × 12,800 = 38,400","totalText":"54,784","peakSoFar":128,"peakSoFarText":"128"},{"mode":"training","phase":"forward","nodes":["live","live","next"],"inputs":["present","present","present"],"active":1,"grad":null,"retained":2,"retainedValues":256,"recurrentSteps":2,"recurrentMacs":32768,"inputSteps":3,"inputMacs":38400,"totalMacs":71168,"whhReads":2,"peakValues":384,"retainedText":"2 × 128 = 256 values","recurrentText":"2 × 16,384 = 32,768","inputText":"3 × 12,800 = 38,400","totalText":"71,168","peakSoFar":256,"peakSoFarText":"256"},{"mode":"training","phase":"forward","nodes":["live","live","live"],"inputs":["present","present","present"],"active":2,"grad":null,"retained":3,"retainedValues":384,"recurrentSteps":3,"recurrentMacs":49152,"inputSteps":3,"inputMacs":38400,"totalMacs":87552,"whhReads":3,"peakValues":384,"retainedText":"3 × 128 = 384 values","recurrentText":"3 × 16,384 = 49,152","inputText":"3 × 12,800 = 38,400","totalText":"87,552","peakSoFar":384,"peakSoFarText":"384"},{"mode":"training","phase":"backward","nodes":["live","live","freed"],"inputs":["present","present","present"],"active":2,"grad":2,"retained":2,"retainedValues":256,"recurrentSteps":3,"recurrentMacs":49152,"inputSteps":3,"inputMacs":38400,"totalMacs":87552,"whhReads":3,"peakValues":384,"retainedText":"2 × 128 = 256 values","recurrentText":"3 × 16,384 = 49,152","inputText":"3 × 12,800 = 38,400","totalText":"87,552","peakSoFar":384,"peakSoFarText":"384"},{"mode":"training","phase":"backward","nodes":["live","freed","freed"],"inputs":["present","present","present"],"active":1,"grad":1,"retained":1,"retainedValues":128,"recurrentSteps":3,"recurrentMacs":49152,"inputSteps":3,"inputMacs":38400,"totalMacs":87552,"whhReads":3,"peakValues":384,"retainedText":"1 × 128 = 128 values","recurrentText":"3 × 16,384 = 49,152","inputText":"3 × 12,800 = 38,400","totalText":"87,552","peakSoFar":384,"peakSoFarText":"384"},{"mode":"training","phase":"backward","nodes":["freed","freed","freed"],"inputs":["present","present","present"],"active":0,"grad":0,"retained":0,"retainedValues":0,"recurrentSteps":3,"recurrentMacs":49152,"inputSteps":3,"inputMacs":38400,"totalMacs":87552,"whhReads":3,"peakValues":384,"retainedText":"0 values","recurrentText":"3 × 16,384 = 49,152","inputText":"3 × 12,800 = 38,400","totalText":"87,552","peakSoFar":384,"peakSoFarText":"384"},{"mode":"compare","phase":"compare","nodes":["idle","idle","idle"],"inputs":["present","present","present"],"active":null,"grad":null,"retained":0,"retainedValues":0,"recurrentSteps":3,"recurrentMacs":49152,"inputSteps":3,"inputMacs":38400,"totalMacs":87552,"whhReads":3,"peakValues":null,"retainedText":"0 values","recurrentText":"3 × 16,384 = 49,152","inputText":"3 × 12,800 = 38,400","totalText":"87,552"}]};
// END calc.py output
// Drawing coordinates in the verified SVG (viewBox 0 0 543.78 206.361): unrolled hidden-node centers,
// their radius, the output/input rows, and the white label plates the arrows pass through.
const HX=[207.49,343.14,478.78],HY=107.38,HR=19.78,YY=16.96,XY=188.77,SR=16.96;
const plate=(x,y,w,h)=>({x,y,w,h});
const WHX=HX.map(c=>plate(c-13.31,145.04,26.62,16.05)),WYH=HX.map(c=>plate(c-13.31,51.95,26.62,17.62));
// W_hh plates: into h_{t-1} (from the unfold arrow), t-1 -> t, t -> t+1, and leaving h_{t+1}.
const WHH=[plate(128.84,101.91,21.93,10.96),plate(261.80,99.36,27.03,16.05),plate(397.45,99.36,27.03,16.05),plate(505.96,101.91,21.93,10.96)];
const INTO=[110.8,227.27,362.92];  // where the horizontal arrow into each hidden node starts
const WIDE='0 -2 543.78 211',NARROW='108 -2 435.78 211';
const ORANGE='#e67817',ORANGE_DARK='#a34700',BLUE='#006395',GRAY='#5f6b73';
const SUB=['t−1','t','t+1'],UNI=['ₜ₋₁','ₜ','ₜ₊₁'],H=UNI.map(s=>'h'+s),X=UNI.map(s=>'x'+s);
const svg=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;};
// Rendered width when attached; a conservative estimate while the panel is still detached.
const measure=(t,size,fallback)=>{let w=0;try{w=t.getComputedTextLength();}catch(e){}return w>0?w:(fallback??t.textContent.length*size*.56);};
const html=(tag,cl,text)=>{const n=document.createElement(tag);if(cl)n.className=cl;if(text!=null)n.textContent=text;return n;};
// "h" with an HTML subscript, for the readable panel below the drawing.
const hsub=(base,k)=>{const s=html('span','rnn-sym',base);s.append(html('sub','',SUB[k]));return s;};
// Keep Unicode subscripts in the shared player's plain-text announcements.
function typesetWeights(el){
 if(!el)return;
 const parts=el.textContent.split(/(Wₕₓ|Wₕₕ|Wᵧₕ)/);
 if(parts.length===1)return;
 const indices={'Wₕₓ':'hx','Wₕₕ':'hh','Wᵧₕ':'yh'};
 el.replaceChildren(...parts.map((part,i)=>{
  if(i%2===0)return part;
  const sym=html('span','rnn-sym rnn-weight');
  sym.append(html('b','','W'),html('sub','',indices[part]));
  return sym;
 }));
}

// Axis-aligned arrow segments with the label plate removed, clipped to fraction p of the path.
function segments(a,b,skip,p=1){
 const horiz=a[1]===b[1],A=horiz?a[0]:a[1],B=horiz?b[0]:b[1],end=A+(B-A)*p,lo=Math.min(A,end),hi=Math.max(A,end),out=[];
 const parts=skip?[[lo,Math.min(hi,skip[0])],[Math.max(lo,skip[1]),hi]]:[[lo,hi]];
 for(const[s,e]of parts)if(e>s+.01)out.push(horiz?[[s,a[1]],[e,a[1]]]:[[a[0],s],[a[0],e]]);
 return out;
}
const span=(pl,horiz)=>horiz?[pl.x,pl.x+pl.w]:[pl.y,pl.y+pl.h];
// Arrows the committed state names as read in its step. kind: 'fwd' (forward read) or 'back' (gradient).
function arrowsFor(s){
 const out=[];
 if(s.phase==='forward'&&s.active!=null){
  const k=s.active;out.push({a:[INTO[k],HY],b:[HX[k]-HR,HY],skip:span(WHH[k],true),kind:'fwd'});
  if(s.mode==='inference')out.push({a:[HX[k],XY-SR],b:[HX[k],HY+HR],skip:span(WHX[k],false),kind:'fwd'});
 }else if(s.mode==='training'&&s.phase==='forward'&&s.active==null){
  HX.forEach((c,k)=>out.push({a:[c,XY-SR],b:[c,HY+HR],skip:span(WHX[k],false),kind:'fwd'}));
 }else if(s.phase==='backward'){
  const k=s.active;out.push({a:[HX[k],YY+SR],b:[HX[k],HY-HR],skip:span(WYH[k],false),kind:'back'});
  if(k<2)out.push({a:[HX[k+1]-HR,HY],b:[HX[k]+HR,HY],skip:span(WHH[k+1],true),kind:'back'});
 }
 return out;
}
function platesFor(s,i){
 if(i===0)return{shared:[...WHX,...WYH,...WHH],read:[]};
 if(s.phase==='forward'&&s.active!=null)return{shared:[],read:s.mode==='inference'?[WHH[s.active],WHX[s.active]]:[WHH[s.active]]};
 if(s.mode==='training'&&s.phase==='forward')return{shared:[],read:WHX};
 if(s.phase==='backward')return{shared:[],read:s.active<2?[WYH[s.active],WHH[s.active+1]]:[WYH[s.active]]};
 return{shared:[],read:[]};
}

// One explanation per committed state; every count is a calc.py string.
function lesson(){
 const S=D.states,C=D.chapter;
 const text=[
  ['Inference: start from a zero state',`Each step uses the same three matrices. Wₕₓ (${D.hidden_text} × ${D.input_text}) maps an input column to the hidden width, Wₕₕ carries the previous state forward, and Wᵧₕ maps the state to the output. The initial state is zero. The first input has yet to arrive, so none of the drawn steps has produced a state.`],
  [`Inference: step t−1 writes ${H[0]}`,`${X[0]} arrives. The step reads the initial state (zeros) through Wₕₕ and ${X[0]} through Wₕₓ: ${D.recurrent_text} + ${D.input_macs_text} = ${D.per_step_text} MACs. It writes ${H[0]}, the only state kept: ${D.hidden_text} values. ${H[1]} cannot be completed until ${X[1]} arrives, and ${H[2]} needs ${H[1]}.`],
  [`Inference: step t reads ${H[0]}, then frees it`,`Step t reads ${X[1]} through Wₕₓ and ${H[0]} through the same Wₕₕ copy, then writes ${H[1]}. That read was the last use of ${H[0]}, so the runtime frees or overwrites it; ${X[0]} was already discarded. Still one state is kept: ${D.hidden_text} values.`],
  [`Inference: step t+1, still one state`,`Step t+1 reads ${X[2]} through Wₕₓ and ${H[1]} through Wₕₕ, writes ${H[2]}, then ${H[1]} is freed. After three steps the kept state is still ${D.hidden_text} values, while Wₕₕ has been read three times from one copy: ${S[3].recurrentText} recurrent MACs, executed in order.`],
  ['Training: inputs project ahead; the recurrence waits',`BPTT starts over on the same three steps with the whole sequence known. The input projections do not depend on any state, so all three may run together: ${S[4].inputText} MACs. Each Wₕₕ product still needs the state before it, so ${H[0]} comes first and ${H[1]}, ${H[2]} wait.`],
  [`Training: forward step t−1 keeps ${H[0]}`,`Step t−1 adds its recurrent product (${D.recurrent_text} MACs) to the precomputed input projection, applies the activation function, and writes ${H[0]}. Training keeps it for the backward pass: ${S[5].retainedText}.`],
  [`Training: forward step t keeps ${H[0]} too`,`Step t reads ${H[0]} and writes ${H[1]}. Inference would free ${H[0]} here; BPTT keeps it, because the backward pass will need it. Retained: ${S[6].retainedText}.`],
  [`Training: forward step t+1, every state kept`,`Step t+1 writes ${H[2]}. All three states are retained: ${S[7].retainedText}, the forward-pass peak. The hidden-state work equals inference's (${S[7].totalText} MACs, output projections not counted); only the retained memory differs.`],
  [`Backward through step t+1, free ${H[2]}`,`Here each output contributes to the loss. The gradient enters ${H[2]} from ${'y'+UNI[2]} through Wᵧₕ. The backward step uses the saved states to compute the activation derivative and the weight gradients; afterward nothing needs ${H[2]}, so it is freed. ${H[1]} stays: step t's backward has not run. Retained: ${S[8].retainedText}.`],
  [`Backward through step t, free ${H[1]}`,`The gradient from the next step passes through the activation derivative and Wₕₕ. It adds to the gradient from ${'y'+UNI[1]}. Step t's backward was the last reader of ${H[1]}, so it is freed. Retained: ${S[9].retainedText}.`],
  [`Backward through step t−1, free ${H[0]}`,`The gradient from step t joins the gradient from ${'y'+UNI[0]}. After this backward step, the runtime frees ${H[0]}. Because the weights are shared, every step's contribution was added into one gradient per matrix, not one per step. Retained: 0 values.`],
  ['Compare: O(H) versus O(T·H)',`Inference kept one state (${D.inference_peak_text} values) at every step; BPTT peaked at ${D.training_peak_text} values for the toy T = ${D.steps_drawn}. For a ${C.T_text}-step sequence, inference still keeps ${C.inference_values_text} values while BPTT keeps ${C.training_values_text}. Both run ${C.T_text} recurrent steps in order. Recomputing saved states instead trades extra work for memory.`]
 ];
 if(!Array.isArray(S)||S.length!==text.length)throw Error('RNN lesson data missing or stale');
 return S.map((s,i)=>({...s,label:text[i][0],description:text[i][1]}));
}

window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons[NAME]=async(root,{outer,verifiedArtwork})=>{
 if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified RNN unfolding diagram and shared player required');
 if(verifiedArtwork.getAttribute('viewBox')!=='0 0 543.78 206.361')throw Error('RNN artwork geometry changed; review the mappings');
 root.classList.add(NAME);
 const states=lesson();
 const art=verifiedArtwork.cloneNode(true);art.removeAttribute('width');art.removeAttribute('height');art.classList.add('rnn-original');
 art.setAttribute('role','img');art.setAttribute('aria-label','Original RNN unfolding with the status of each unrolled hidden state; the same statuses are listed below the diagram.');
 // Layers: read arrows under node marks, then plate outlines, badges, and the in-motion layer on top.
 const arrowLayer=svg('g',{class:'rnn-arrows'}),nodeLayer=svg('g',{class:'rnn-nodes'}),plateLayer=svg('g',{class:'rnn-plates'}),badgeLayer=svg('g',{class:'rnn-badges'}),motion=svg('g',{'aria-hidden':'true',class:'rnn-motion'});
 art.append(arrowLayer,nodeLayer,plateLayer,badgeLayer,motion);
 const source=html('div','rnn-source');source.tabIndex=0;source.setAttribute('aria-label','Original unrolled recurrent network; the status of each hidden state is also listed below.');source.append(art);
 // Readable panel: one slot per unrolled hidden state, the retained-memory ledger, and the work ledger.
 const panel=html('div','rnn-panel'),mode=html('p','rnn-mode'),slots=html('div','rnn-slots'),memory=html('p','rnn-memory'),work=html('p','rnn-work'),compare=html('div','rnn-compare');
 const slotNodes=SUB.map((_,k)=>{const c=html('div','rnn-slot');c.dataset.slot=String(k);const name=html('span','rnn-slot-name');name.append(hsub('h',k));c.append(name,html('span','rnn-slot-status'),html('span','rnn-slot-size'));slots.append(c);return c;});
 panel.append(mode,slots,memory,work,compare);
 const narrow=matchMedia('(max-width:600px)');let committed=0,mounted=false;
 const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};const layout=()=>{art.setAttribute('viewBox',narrow.matches?NARROW:WIDE);__syncFocusGuard(art);};narrow.addEventListener?.('change',layout);layout();
 const steps=states.map((s,i)=>({label:s.label,get description(){return committed===i?s.description:'Pending: '+s.label+'. The retained states and counts below change only when this action completes.';}}));

 const veil=(cx,cy,r,opacity,dash)=>{nodeLayer.append(svg('circle',{cx,cy,r:r+.6,fill:'#fff','fill-opacity':opacity}));if(dash)nodeLayer.append(svg('circle',{cx,cy,r:r+1.6,fill:'none',stroke:dash,'stroke-width':1.1,'stroke-dasharray':'3 2'}));};
 function badge(k,kind,words,sub){
  const g=svg('g',{'data-badge':String(k),'data-kind':kind}),style={kept:['#d6eaf8',BLUE,'#003f5f'],freed:['#fff','#8a949b','#3d4850'],next:['#fce4cc',ORANGE_DARK,'#5c2c00'],waits:['#fff','#8a949b','#3d4850']}[kind];
  const t=svg('text',{x:HX[k]-12,y:81.3,'text-anchor':'end','font-size':10,'font-family':'sans-serif',fill:style[2]},words);
  if(sub){t.append(svg('tspan',{'font-size':7.4,dy:2.2},sub));}
  const box=svg('rect',{y:70.8,height:13.6,rx:2.5,fill:style[0],stroke:style[1],'stroke-width':.8});g.append(box,t);badgeLayer.append(g);
  // The smaller subscript and the short "freed" label need distinct fallback
  // widths to leave space between the phone tags and the gradient chip.
  const fallback={freed:23,waits:sub===SUB[0]?61:53};
  const w=measure(t,10,fallback[kind])+7;box.setAttribute('x',HX[k]-8.5-w);box.setAttribute('width',w);
 }
 function chip(layer,cx,y,label,color,width){
  const g=svg('g',{'data-chip':label}),t=svg('text',{x:cx,y:y+9,'text-anchor':'middle','font-size':8.8,'font-family':'sans-serif',fill:color},label);
  const box=svg('rect',{y,height:11.8,rx:3,fill:'#fff',stroke:color,'stroke-width':.7});
  g.append(box,t);layer.append(g);
  const w=width??measure(t,8.8)+6;
  box.setAttribute('x',cx-w/2);box.setAttribute('width',w);
 }
 function line(layer,{a,b,skip,kind},p=1,width=1.8){
  const horizontal=a[1]===b[1];
  if(kind==='back'&&horizontal){
   // Cover the printed right-pointing tip on the clone, restoring the shaft beneath the trace.
   layer.append(svg('rect',{x:a[0]-10,y:HY-4,width:10,height:8,fill:'#fff'}),
    svg('line',{x1:a[0]-10,x2:a[0],y1:HY,y2:HY,stroke:'#666','stroke-width':.95}));
   chip(layer,(skip[0]+skip[1])/2,83.5,'← ∂L/∂h',ORANGE_DARK);
  }else if(kind==='back'){
   // Hide the upward output tip on the clone while the gradient travels down.
   layer.append(svg('rect',{x:a[0]-4,y:a[1],width:8,height:10,fill:'#fff'}),
    svg('line',{x1:a[0],x2:a[0],y1:a[1],y2:a[1]+10,stroke:'#666','stroke-width':.95}));
  }
  for(const[[x1,y1],[x2,y2]]of segments(a,b,skip,p))layer.append(svg('line',{x1,y1,x2,y2,stroke:ORANGE,'stroke-width':width,'stroke-linecap':'round','stroke-dasharray':kind==='back'?'4 2.5':'none','data-arrow':kind}));
  if(kind==='back'&&p===1)layer.append(svg('path',{d:horizontal?`M${b[0]+5} ${HY}l8 -3.5v7Z`:`M${b[0]} ${b[1]-5}l-3.5 -8h7Z`,fill:ORANGE}));
 }
 function outline(pl,color,dash,role){plateLayer.append(svg('rect',{'data-role':role||'shared',x:pl.x-1.4,y:pl.y-1.2,width:pl.w+2.8,height:pl.h+2.4,rx:2,fill:'none',stroke:color,'stroke-width':1.3,'stroke-dasharray':dash||'none'}));}

 function paint(i){
  const s=states[i];[arrowLayer,nodeLayer,plateLayer,badgeLayer].forEach(n=>n.replaceChildren());
  for(const a of arrowsFor(s))line(arrowLayer,a);
  const{shared,read}=platesFor(s,i);shared.forEach(pl=>outline(pl,BLUE,'3 2'));read.forEach(pl=>outline(pl,ORANGE,null,'read'));
  s.nodes.forEach((st,k)=>{
   const cx=HX[k];
   if(st==='live'){nodeLayer.append(svg('circle',{cx,cy:HY,r:HR+3.4,fill:'none',stroke:BLUE,'stroke-width':2.4,'data-node':'live'}));badge(k,'kept','kept');}
   else if(st==='freed'){veil(cx,HY,HR,.74,GRAY);badge(k,'freed','freed');}
   else if(st==='next'){veil(cx,HY,HR,.45,null);nodeLayer.append(svg('circle',{cx,cy:HY,r:HR+3.4,fill:'none',stroke:ORANGE_DARK,'stroke-width':1.5,'stroke-dasharray':'3 2'}));badge(k,'next','next');}
   else if(st==='blocked'){veil(cx,HY,HR,.6,GRAY);badge(k,'waits','waits for h',SUB[k-1]);}
   // An output exists only once its hidden state has been written.
   if(st==='next'||st==='blocked')veil(cx,YY,SR,.55,null);
  });
  s.inputs.forEach((st,k)=>{if(st==='pending')veil(HX[k],XY,SR,.62,GRAY);else if(st==='discarded')veil(HX[k],XY,SR,.6,null);});
  // Use the attached width even when the initial frame renders in a hidden tab.
  if(s.nodes[0]==='next'||(s.phase==='forward'&&s.active===0))chip(badgeLayer,146,86.2,'initial state = zeros',GRAY,79);
  // Panel: mode, slots, ledgers.
  mode.textContent={inference:'Inference (streaming)',training:s.phase==='backward'?'Training (BPTT), backward pass':'Training (BPTT), forward pass',compare:'Comparison'}[s.mode];
  mode.dataset.mode=s.mode;
  // The phone mode line repeats the drawing's cue.
  const cue=s.nodes[0]==='next'||(s.phase==='forward'&&s.active===0)?'initial state = zeros':s.phase==='backward'?'gradient flows ←':'';
  if(cue)mode.append(html('span','rnn-mode-cue',' · '+cue));
  const word={live:'kept',freed:'freed',next:'next',idle:''};
  s.nodes.forEach((st,k)=>{const c=slotNodes[k],status=c.children[1];c.dataset.status=st;status.replaceChildren();
   if(st==='blocked'){status.append('waits for ',hsub('h',k-1));}else status.textContent=word[st];
   c.children[2].textContent=st==='live'?D.hidden_text+' values':'';});
  slots.hidden=s.mode==='compare';
  if(s.mode==='compare'){
   const C=D.chapter;memory.textContent=`Retained hidden state: inference ${D.inference_peak_text} values at every step; BPTT peak ${D.training_peak_text} values at toy T = ${D.steps_drawn}.`;
   work.textContent=`Same hidden-state work in both: ${D.total_text} MACs for three steps (output projections not counted), three ordered forward reads of one Wₕₕ copy (backward work not counted).`;
   compare.replaceChildren(
    row('Inference',1,`${C.inference_values_text} values (${C.inference_bytes_text} bytes in FP32) at any sequence length`),
    row('BPTT',3,`${D.training_peak_text} values at toy T = ${D.steps_drawn}; ${C.training_values_text} values (${C.training_bytes_text} bytes) at T = ${C.T_text}`));
   compare.hidden=false;
  }else{
   compare.hidden=true;compare.replaceChildren();
   memory.textContent=`Retained hidden state: ${s.retainedText} · peak so far ${s.peakSoFarText} values`;
   work.textContent=s.phase==='backward'
    ?`Forward MACs (backward work not counted): recurrent ${s.recurrentText} (in order) · input ${s.inputText} · Wₕₕ: one copy, forward reads ${s.whhReads}×`
    :`MACs so far: recurrent ${s.recurrentText} (in order) · input ${s.inputText} · Wₕₕ: one copy, read ${s.whhReads}×`;
  }
  root.dataset.ledger=JSON.stringify({mode:s.mode,phase:s.phase,nodes:s.nodes,inputs:s.inputs,retainedValues:s.retainedValues,peakSoFar:s.peakSoFar??null,recurrentMacs:s.recurrentMacs,inputMacs:s.inputMacs,totalMacs:s.totalMacs,whhReads:s.whhReads});
  root.dataset.endpoint=String(i);root.dataset.retained=String(s.retainedValues);
 }
 function row(name,count,note){const r=html('div','rnn-compare-row');r.dataset.regime=name.toLowerCase();const bar=html('span','rnn-compare-bar');for(let k=0;k<3;k++){const cell=html('span','rnn-compare-cell');cell.dataset.filled=String(k<count);bar.append(cell);}r.append(html('strong','',name),bar,html('span','rnn-compare-note',note));return r;}

 const detailReadout=html('p','rnn-detail-readout');
 const player=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Compare streaming inference, which keeps one 128-value hidden state at a time across three steps, against BPTT training, which retains every hidden state until backpropagation.',title:'Why does training keep every state that inference frees?',
  scope:`Each output contributes to the loss in this example. With a loss on the final state alone, only the last step receives a direct loss gradient. The figure's three drawn steps are treated as a toy complete sequence (T = ${D.steps_drawn}) entered from an initial state of zeros, with the caption's ${D.hidden_text}-wide hidden state and ${D.input_text}-wide input. Per-step MACs (${D.recurrent_text} recurrent + ${D.input_macs_text} input) come from the chapter's RNNCompute cell in MLSysIM; output projections and backward-pass work are not counted. Counts are hidden states held after each step completes, following the chapter's list h₁ … h_T; inputs and other saved tensors are not counted. During an inference update the old and new state briefly coexist. The ${D.chapter.T_text}-step comparison uses the same MLSysIM scenario. Motion is illustrative and does not encode time.`,
  steps,
  render(i,{stage,details}){
   committed=i;if(!mounted){stage.append(source);if(details)details.append(detailReadout,panel);mounted=true;}
   motion.replaceChildren();paint(i);detailReadout.textContent=`${mode.textContent} · ${memory.textContent} · ${work.textContent}`;
   typesetWeights(work);typesetWeights(detailReadout);
   // The shared player inserts its plain-text paragraph immediately after render returns.
   queueMicrotask(()=>typesetWeights(root.querySelector('.mlsys-original-narration p')));
   delete root.dataset.pending;
  },
  transition({from,to,onFrame}){
   root.dataset.pending=String(to);motion.replaceChildren();
   // Read traces are events of the committed step, not retained state: clear them so only the moving read shows.
   arrowLayer.replaceChildren();plateLayer.querySelectorAll('[data-role=read]').forEach(n=>n.remove());
   const a=states[from],b=states[to],paths=arrowsFor(b),layers=paths.map(()=>svg('g'));layers.forEach(g=>motion.append(g));
   // Releases fade in after the read reaches its node; a newly kept node's ring appears last.
   const fades=[],rings=[];
   b.nodes.forEach((st,k)=>{
    if(st==='freed'&&a.nodes[k]==='live'&&a.mode===b.mode){const v=svg('circle',{cx:HX[k],cy:HY,r:HR+.6,fill:'#fff','fill-opacity':0});motion.append(v);fades.push(v);}
    if(st==='live'&&a.nodes[k]!=='live'){const r=svg('circle',{cx:HX[k],cy:HY,r:HR+3.4,fill:'none',stroke:BLUE,'stroke-width':2.4,opacity:0});motion.append(r);rings.push(r);}
   });
   onFrame(p=>{
    const reach=Math.min(1,p/.65);paths.forEach((path,j)=>{layers[j].replaceChildren();line(layers[j],path,reach,2.6);});
    const late=Math.max(0,(p-.65)/.35);fades.forEach(v=>v.setAttribute('fill-opacity',String(.74*late)));rings.forEach(r=>r.setAttribute('opacity',String(late)));
    root.dataset.animationProgress=String(p);
   });
  }});
 return player;
};})();
