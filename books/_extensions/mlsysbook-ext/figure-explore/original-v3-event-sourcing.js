/* Original chapter artwork with inspectable, endpoint-driven systems state. */
(() => {
'use strict';
const spec = {
  "viewBox": "0 0 760 370",
  "asset": "vol3-event-sourcing.svg",
  "question": "What survives a crash, and what must remain unknown?",
  "intro": "After a crash, a replacement worker folds the events in 5 log cells through the deterministic reducer to reconstruct trajectory state without calling the model or any tool.",
  "scope": "A crash erases runtime memory (top panel). The durable append-only log (bottom panel) retains 5 ordered cells from e1 (TaskStarted) through ej (ToolIntent test_r18) at boundary j. The reservation in e2 covers the model call. The reservation in e4 covers test_r18 on workspace ws_r18. The log contains no ToolResult. Each moving packet represents a deterministic fold step R_k = apply(R_{k-1}, e_k) without a network or tool call.",
  "purpose": "Make the durable log survive while volatile state disappears, then rebuild admission, reservation, and unresolved intent without replaying external effects.",
  "guard": "The log is authoritative only within its declared durability and payload-retention contract. Missing outcomes remain unknown. Reducer replay is not a model call or a tool invocation; crash recovery does not release an unresolved reservation.",
  "slots": {
    "header": {
      "x": 630,
      "y": 78,
      "width": 160,
      "font": 13
    },
    "admit": {
      "x": 630,
      "y": 108,
      "width": 150,
      "font": 12
    },
    "reserved": {
      "x": 630,
      "y": 132,
      "width": 150,
      "font": 12
    },
    "result": {
      "x": 630,
      "y": 156,
      "width": 150,
      "font": 12
    },
    "reducer": {
      "x": 380,
      "y": 120,
      "width": 160,
      "font": 12
    }
  },
  "defaults": {},
  "fields": [
    "Durable log",
    "Projection",
    "Reservation",
    "Test outcome",
    "Replay side effects"
  ],
  "states": [
    {
      "label": "Retain the durable event tape",
      "description": "Before the crash, the durable append-only log spans 5 cells from e1 (TaskStarted) through ej (ToolIntent test_r18) at boundary j. The dashed cell beyond boundary j shows that no ToolResult was recorded.",
      "text": {
        "header": "Live record before crash",
        "admit": "admission held",
        "reserved": "reservation held",
        "result": "test_r18 unresolved",
        "reducer": "apply(R, e)"
      },
      "values": [
        "5 durable cells (e1..ej at boundary j)",
        "Live Rj in runtime memory",
        "Test reservation held in log and live projection",
        "No recorded ToolResult past boundary j",
        "0 model or tool calls during replay"
      ],
      "facts": {
        "crashed": false,
        "folded": 0,
        "authorized": true,
        "projection_reserved": true,
        "durable_reservation": true,
        "projection_intent": true,
        "durable_intent": true,
        "result_recorded": false,
        "model_reexecuted": false,
        "tool_reexecuted": false,
        "log_intact": true
      },
      "camera": [
        630,
        125
      ],
      "fade": []
    },
    {
      "label": "Lose the volatile projection",
      "description": "A worker crash wipes the dashed top region (Runtime memory), erasing the in-memory trajectory projection. The replacement worker starts from initial base state R0 and prepares to fold the events in the 5 surviving cells in log order.",
      "text": {
        "header": "Projection lost on crash",
        "admit": "volatile record lost",
        "reserved": "rebuild from R0",
        "result": "outcome still unknown",
        "reducer": "apply(R, e)"
      },
      "values": [
        "5 cells intact on durable tape (e1..ej)",
        "Reset to base R0 after crash (0 / 5 folded)",
        "Log retains reservations for the model call (e2) and test (e4)",
        "No recorded ToolResult",
        "0 model or tool re-executions"
      ],
      "facts": {
        "crashed": true,
        "folded": 0,
        "authorized": false,
        "projection_reserved": false,
        "durable_reservation": true,
        "projection_intent": false,
        "durable_intent": true,
        "result_recorded": false,
        "model_reexecuted": false,
        "tool_reexecuted": false,
        "log_intact": true
      },
      "camera": [
        630,
        125
      ],
      "fade": [
        "admit",
        "reserved",
        "result"
      ]
    },
    {
      "label": "Fold TaskStarted",
      "description": "Event e1 (TaskStarted) is folded first: R1 = apply(R0, e1). R0 already holds the task, grants, and limits; the fold records that the task has started, without re-initializing external resources.",
      "text": {
        "header": "Reconstructed record",
        "admit": "task started",
        "reserved": "no admitted operations",
        "result": "no tool result replayed",
        "reducer": "apply(R0, e1)"
      },
      "values": [
        "Folding e1 (TaskStarted), 1 / 5",
        "R1 = apply(R0, e1): task started",
        "Reservations in e2 and e4 await replay",
        "No recorded ToolResult",
        "Deterministic reducer only (no I/O)"
      ],
      "facts": {
        "crashed": true,
        "folded": 1,
        "authorized": false,
        "projection_reserved": false,
        "durable_reservation": true,
        "projection_intent": false,
        "durable_intent": true,
        "result_recorded": false,
        "model_reexecuted": false,
        "tool_reexecuted": false,
        "log_intact": true
      },
      "camera": [
        630,
        125
      ],
      "fade": [],
      "motion": {
        "label": "e1",
        "route": [
          [
            95,
            292
          ],
          [
            95,
            235
          ],
          [
            380,
            235
          ],
          [
            380,
            172
          ],
          [
            380,
            115
          ],
          [
            538,
            115
          ],
          [
            630,
            115
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Fold ContextBuilt and BudgetReserved",
      "description": "Cell e2 records the input manifest (ContextBuilt) and the budget reservation for the model call (BudgetReserved) before dispatch. The reducer restores both without rebuilding the prompt from live files.",
      "text": {
        "header": "Reconstructed record",
        "admit": "context reconstructed",
        "reserved": "model budget reserved",
        "result": "no tool result replayed",
        "reducer": "apply(R1, e2)"
      },
      "values": [
        "Folding e2 (ContextBuilt + BudgetReserved), 2 / 5",
        "R2 = apply(R1, e2) restores the input manifest and model reservation",
        "R2 includes only the model reservation (e2)",
        "No recorded ToolResult",
        "Deterministic reducer only (no I/O)"
      ],
      "facts": {
        "crashed": true,
        "folded": 2,
        "authorized": false,
        "projection_reserved": true,
        "durable_reservation": true,
        "projection_intent": false,
        "durable_intent": true,
        "result_recorded": false,
        "model_reexecuted": false,
        "tool_reexecuted": false,
        "log_intact": true
      },
      "camera": [
        630,
        125
      ],
      "fade": [],
      "motion": {
        "label": "e2",
        "route": [
          [
            205,
            276
          ],
          [
            205,
            235
          ],
          [
            380,
            235
          ],
          [
            380,
            172
          ],
          [
            380,
            115
          ],
          [
            538,
            115
          ],
          [
            630,
            115
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Fold ModelReplied",
      "description": "Event e3 (ModelReplied) folds through R3 = apply(R2, e3), restoring the recorded completion proposing test_r18 from the log payload without invoking the foundation model or spending fresh tokens.",
      "text": {
        "header": "Reconstructed record",
        "admit": "proposal recorded",
        "reserved": "model budget reserved",
        "result": "no tool result replayed",
        "reducer": "apply(R2, e3)"
      },
      "values": [
        "Folding e3 (ModelReplied), 3 / 5",
        "R3 = apply(R2, e3): model proposal restored",
        "R3 retains the model reservation (e2)",
        "No recorded ToolResult",
        "0 model calls (saved completion replayed)"
      ],
      "facts": {
        "crashed": true,
        "folded": 3,
        "authorized": false,
        "projection_reserved": true,
        "durable_reservation": true,
        "projection_intent": false,
        "durable_intent": true,
        "result_recorded": false,
        "model_reexecuted": false,
        "tool_reexecuted": false,
        "log_intact": true
      },
      "camera": [
        630,
        125
      ],
      "fade": [],
      "motion": {
        "label": "e3",
        "route": [
          [
            315,
            292
          ],
          [
            315,
            235
          ],
          [
            380,
            235
          ],
          [
            380,
            172
          ],
          [
            380,
            115
          ],
          [
            538,
            115
          ],
          [
            630,
            115
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Fold test authorization and reservation",
      "description": "Cell e4 records authorization for test_r18 (Authorized) and its separate budget reservation (BudgetReserved). The reducer restores the test admission and reservation in the green rows. Both can be rebuilt because cell e4 survived the crash in the log.",
      "text": {
        "header": "Reconstructed record",
        "admit": "admission held",
        "reserved": "reservation held",
        "result": "no tool result replayed",
        "reducer": "apply(R3, e4)"
      },
      "values": [
        "Folding e4 (Authorized + BudgetReserved), 4 / 5",
        "R4 = apply(R3, e4) restores test admission and reservation",
        "Test reservation held in log and reconstructed R4",
        "No recorded ToolResult",
        "Crash does not release locked budget"
      ],
      "facts": {
        "crashed": true,
        "folded": 4,
        "authorized": true,
        "projection_reserved": true,
        "durable_reservation": true,
        "projection_intent": false,
        "durable_intent": true,
        "result_recorded": false,
        "model_reexecuted": false,
        "tool_reexecuted": false,
        "log_intact": true
      },
      "camera": [
        630,
        125
      ],
      "fade": [],
      "motion": {
        "label": "e4",
        "route": [
          [
            425,
            292
          ],
          [
            425,
            235
          ],
          [
            380,
            235
          ],
          [
            380,
            172
          ],
          [
            380,
            115
          ],
          [
            538,
            115
          ],
          [
            630,
            115
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Fold the unresolved tool intent",
      "description": "Event ej (ToolIntent test_r18) folds through Rj = apply(R4, ej) at boundary j. The empty ToolResult cell leaves test_r18 unresolved. Replay neither infers an outcome nor dispatches the test. The log alone cannot show whether the request was sent before the crash.",
      "text": {
        "header": "Reconstructed record",
        "admit": "admission held",
        "reserved": "reservation held",
        "result": "test_r18 unresolved",
        "reducer": "apply(R4, ej)"
      },
      "values": [
        "Folded ej (ToolIntent test_r18), 5 / 5",
        "Rj = fold(R0, [e1..ej]) complete at boundary j",
        "Test reservation held in log and reconstructed Rj",
        "test_r18 unresolved (ToolResult absent)",
        "0 tool calls; reconcile in-doubt test_r18"
      ],
      "facts": {
        "crashed": true,
        "folded": 5,
        "authorized": true,
        "projection_reserved": true,
        "durable_reservation": true,
        "projection_intent": true,
        "durable_intent": true,
        "result_recorded": false,
        "model_reexecuted": false,
        "tool_reexecuted": false,
        "log_intact": true
      },
      "camera": [
        630,
        125
      ],
      "fade": [],
      "motion": {
        "label": "ej",
        "route": [
          [
            535,
            292
          ],
          [
            535,
            235
          ],
          [
            380,
            235
          ],
          [
            380,
            172
          ],
          [
            380,
            115
          ],
          [
            538,
            115
          ],
          [
            630,
            115
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    }
  ],
  "name": "original-v3-event-sourcing"
};
const NS='http://www.w3.org/2000/svg';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons[spec.name]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),vb=svg.viewBox.baseVal;
 if(svg.getAttribute('viewBox')!==spec.viewBox)throw Error('Unreviewed original diagram geometry');
 root.classList.add(spec.name);svg.setAttribute('role','img');svg.setAttribute('aria-label',spec.question+' Original chapter diagram with synchronized state.');
 const node=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(a).forEach(([k,v])=>n.setAttribute(k,String(v)));if(text!==undefined)n.textContent=text;return n;};
 const textNodes=[...svg.querySelectorAll('text')],bindings={};
 for(const [key,b]of Object.entries(spec.slots)){const matches=textNodes.filter(n=>Number(n.getAttribute('x'))===b.x&&Number(n.getAttribute('y'))===b.y);if(matches.length!==1)throw Error('Original slot changed: '+key);bindings[key]={node:matches[0],original:matches[0].innerHTML,font:matches[0].getAttribute('font-size'),fill:matches[0].getAttribute('fill'),weight:matches[0].getAttribute('font-weight')};}
 const circles=[...svg.querySelectorAll('circle')].map(n=>({n,fill:n.getAttribute('fill'),stroke:n.getAttribute('stroke'),'stroke-width':n.getAttribute('stroke-width')}));
 const baseRects=[...svg.querySelectorAll('rect')].filter(r=>+r.getAttribute('width')<500&&+r.getAttribute('height')<260);
 const overlay=node('g',{class:'v3-original-overlay'});svg.append(overlay);(function(s){const vb=s.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),bg=[...s.children].find(n=>n.localName==='rect'&&n.getAttribute('fill')==='#ffffff'&&(+n.getAttribute('x')||0)===0&&(+n.getAttribute('y')||0)===0);if(bg){bg.setAttribute('y',String(vb[1]));bg.setAttribute('width',String(vb[2]));bg.setAttribute('height',String(vb[3]));}if(!s.querySelector('[data-mlsys-focus]')){const fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');s.insertBefore(fg,s.lastElementChild||null);}})(svg);
 const markerLayer=node('g');overlay.append(markerLayer);
 const packet=node('g',{class:'v3-original-packet',visibility:'hidden'});packet.append(node('rect',{x:-24,y:-10,width:48,height:20,rx:3}),node('text',{'text-anchor':'middle',y:4}));overlay.append(packet);
 const canvas=document.createElement('div');canvas.className='v3-original-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original diagram. Swipe horizontally or vertically to inspect; the view follows the active object.');canvas.append(svg);
 const cue=document.createElement('p');cue.className='v3-original-cue';cue.textContent='Swipe the original diagram to inspect. The view follows the active object; Expand keeps the same state.';
 const readout=document.createElement('div');readout.className='v3-original-readout';readout.setAttribute('aria-label','Current systems state');
 const values=spec.fields.map(label=>{const row=document.createElement('div'),name=document.createElement('span'),value=document.createElement('strong');name.textContent=label;row.append(name,value);readout.append(row);return value;});
 let variant=spec.variants?.[0].id||'',player,active=[vb.width/2,vb.height/2];
 const frames=()=>spec.variants?spec.variants.find(v=>v.id===variant).states:spec.states;
 const steps=frames().map(s=>({label:s.label,description:s.description}));
 let choice;
 if(spec.variants){choice=document.createElement('label');choice.className='v3-original-choice';choice.textContent=spec.variantLabel+' ';const select=document.createElement('select');select.setAttribute('aria-label',spec.variantLabel);spec.variants.forEach(v=>{const o=document.createElement('option');o.value=v.id;o.textContent=v.label;select.append(o);});select.addEventListener('change',()=>{variant=select.value;frames().forEach((s,i)=>Object.assign(steps[i],{label:s.label,description:s.description}));player.go(0);});choice.append(select);}
 function follow(x,y,showBoundary=false){
  active=[x,y,showBoundary];
  const atEdge=showBoundary&&matchMedia('(max-width:600px)').matches;
  const scale=svg.getBoundingClientRect().width/vb.width;
  if(atEdge){
   // Recheck after the Explore panel and the step-specific SVG width settle.
   const target=active;
   canvas.scrollLeft=canvas.scrollWidth;
   requestAnimationFrame(()=>{if(active===target&&canvas.isConnected)canvas.scrollLeft=canvas.scrollWidth;});
  }else if(canvas.scrollWidth>canvas.clientWidth)canvas.scrollLeft=Math.max(0,x*scale-canvas.clientWidth/2);
  if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,(atEdge?192:y)*scale-canvas.clientHeight/2);
 }
 function render(i,{stage,details}){
  if(!canvas.isConnected){stage.append(canvas);details.append(cue,readout);}
  const frame=frames()[i];packet.setAttribute('visibility','hidden');markerLayer.replaceChildren();
  const prevText=i>0?Object.assign({},spec.defaults,frames()[i-1].text):null,currText=Object.assign({},spec.defaults,frame.text),drawnRects=new Set();
  const frameBox=(px,py,color='#0284c7')=>{const hits=baseRects.filter(r=>{const x=+r.getAttribute('x'),y=+r.getAttribute('y'),w=+r.getAttribute('width'),h=+r.getAttribute('height');return px>=x-6&&px<=x+w+6&&py>=y-6&&py<=y+h+6;}).sort((a,b)=>(+a.getAttribute('width')*+a.getAttribute('height'))-(+b.getAttribute('width')*+b.getAttribute('height')));if(hits[0]&&!drawnRects.has(hits[0])){drawnRects.add(hits[0]);markerLayer.append(node('rect',{x:hits[0].getAttribute('x'),y:hits[0].getAttribute('y'),width:hits[0].getAttribute('width'),height:hits[0].getAttribute('height'),rx:hits[0].getAttribute('rx')||4,fill:'none',stroke:color,'stroke-width':2.5}));return true;}return false;};
  for(const [key,b]of Object.entries(bindings)){b.node.innerHTML=b.original;if(b.font)b.node.setAttribute('font-size',b.font);if(b.fill)b.node.setAttribute('fill',b.fill);else b.node.removeAttribute('fill');if(b.weight)b.node.setAttribute('font-weight',b.weight);else b.node.removeAttribute('font-weight');b.node.removeAttribute('opacity');const value=currText[key];if(value!==undefined)b.node.textContent=value;if(spec.slots[key].font)b.node.setAttribute('font-size',spec.slots[key].font);b.node.removeAttribute('textLength');if(spec.slots[key].width&&b.node.getComputedTextLength()>spec.slots[key].width)b.node.setAttribute('textLength',spec.slots[key].width);b.node.setAttribute('lengthAdjust','spacingAndGlyphs');if(prevText&&currText[key]!==prevText[key]){b.node.setAttribute('fill','#0369a1');b.node.setAttribute('font-weight','700');frameBox(spec.slots[key].x,spec.slots[key].y,'#0284c7');}}
  for(const key of ['admit','reserved','result']){
   const text=bindings[key].node,row=text.previousElementSibling;
   if(frame.fade.includes(key)){
    text.setAttribute('fill','#0f172a');
    row.style.fill='#e2e8f0';
   }else row.style.removeProperty('fill');
  }
  if(frame.facts?.folded>=1){markerLayer.append(node('rect',{x:40+(frame.facts.folded-1)*110,y:276,width:110,height:48,rx:3,fill:'none',stroke:'#0284c7','stroke-width':2.5}));}
  for(const c of circles)for(const k of ['fill','stroke','stroke-width']){if(c[k]!==null)c.n.setAttribute(k,c[k]);}
  for(const p of frame.circles||[]){const c=circles.find(c=>Number(c.n.getAttribute('cx'))===p.x&&Number(c.n.getAttribute('cy'))===p.y&&Number(c.n.getAttribute('r'))===(p.r||8));if(!c)throw Error('Original graph node changed');for(const k of ['fill','stroke','stroke-width'])if(p[k])c.n.setAttribute(k,p[k]);}
  for(const m of frame.marks||[]){frameBox(m.x,m.y,m.color||'#0284c7');}
  if(i>0&&drawnRects.size===0&&frame.motion){const end=frame.motion.route.at(-1);frameBox(end[0],end[1],'#0284c7');}
  values.forEach((v,j)=>v.textContent=frame.values[j]);root.dataset.originalStep=String(i);root.dataset.originalFacts=JSON.stringify(frame.facts);root.dataset.originalVariant=variant;
  follow(...frame.camera,i===0||i===frames().length-1);
  if(!details.querySelector('.v3-original-guard')){const p=document.createElement('p');p.className='v3-original-guard';p.textContent=spec.guard;details.append(p);}
 }
 function transition({from,to,onFrame,animate}){
  if(to!==from+1)return;const frame=frames()[to],motion=frame.motion;
  if(!motion){for(const key of frame.fade||[]){const row=bindings[key].node.previousElementSibling;animate(row,[{fill:row.getAttribute('fill')},{fill:'#e2e8f0'}],{});}return;}
  const route=motion.route,lengths=route.slice(1).map((p,i)=>Math.hypot(p[0]-route[i][0],p[1]-route[i][1])),total=lengths.reduce((a,b)=>a+b,0);
  const width=Math.max(28,Math.min(112,motion.label.length*6+12));packet.querySelector('rect').setAttribute('x',-width/2);packet.querySelector('rect').setAttribute('width',width);packet.querySelector('text').textContent=motion.label;packet.dataset.role=motion.role||'state';packet.setAttribute('visibility','visible');
  onFrame(p=>{let d=total*p,j=0;while(j<lengths.length-1&&d>lengths[j]){d-=lengths[j];j++;}const t=lengths[j]?d/lengths[j]:0,a=route[j],b=route[j+1],x=a[0]+(b[0]-a[0])*t,y=a[1]+(b[1]-a[1])*t;packet.setAttribute('transform',`translate(${x} ${y})`);follow(...(motion.lock_camera?frame.camera:[x,y]));if(p>=1)packet.setAttribute('visibility','hidden');});
 }
 player=window.MLSysOriginalPlayer.create({root,outer:context.outer,title:spec.question,intro:spec.intro,layout:'compact',viewControls:choice,scope:spec.scope,steps,render,transition});
 const resize=new ResizeObserver(()=>follow(...active));resize.observe(canvas);const destroy=player.destroy;player.destroy=()=>{resize.disconnect();destroy();};return player;
};
})();
