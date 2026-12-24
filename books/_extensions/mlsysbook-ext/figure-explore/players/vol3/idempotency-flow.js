/* Original chapter artwork with inspectable, endpoint-driven systems state. */
(() => {
'use strict';
const spec = {
  "viewBox": "0 0 760 370",
  "asset": "idempotency_nonce_execution_flow.svg",
  "question": "Why does a lost reply need a new attempt, but the same operation ID?",
  "scope": "Attempts a1 and a2 share operation ID op_A for caller C and resource R. A separate request (a3) incorrectly reuses op_A with payload P2. Within the retention window, the endpoint lookup has 4 possible outcomes (Completed, Still running, Payload differs, and Not found).",
  "purpose": "Follow one operation through a committed effect, lost response, safe retry, and rejected payload conflict while preserving identity.",
  "guard": "Deduplication requires the endpoint contract and retention scope. It does not make arbitrary external effects transactional. A timeout leaves the client uncertain; a new attempt is not a new intent. Pending/unresolved branches remain reference alternatives, not extra executed effects.",
  "slots": {
    "intent": {
      "x": 135,
      "y": 91,
      "width": 175,
      "font": 11
    },
    "attempt": {
      "x": 135,
      "y": 148,
      "width": 175,
      "font": 13
    },
    "request": {
      "x": 135,
      "y": 166,
      "width": 175,
      "font": 11
    },
    "timeout": {
      "x": 135,
      "y": 245,
      "width": 175,
      "font": 11
    },
    "unresolved": {
      "x": 135,
      "y": 325,
      "width": 175,
      "font": 11
    },
    "retained": {
      "x": 535,
      "y": 82,
      "width": 115,
      "font": 11
    },
    "effect": {
      "x": 675,
      "y": 285,
      "width": 80,
      "font": 11
    },
    "result": {
      "x": 675,
      "y": 323,
      "width": 80,
      "font": 10
    },
    "conflict": {
      "x": 535,
      "y": 222,
      "width": 115,
      "font": 11
    }
  },
  "defaults": {},
  "fields": [
    "Logical operation",
    "Current attempt / payload",
    "Effect",
    "Completion record",
    "Client knowledge"
  ],
  "states": [
    {
      "label": "Admit one operation identity",
      "description": "The runtime admits 1 logical operation identity (op_A) bound to caller C, resource R, and payload P. Transport attempts a1 and a2 carry this same intent. Attempt IDs identify individual network transmissions, whereas op_A identifies the single intended state transition.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "No attempt sent",
        "request": "op_A · payload P",
        "timeout": "not observed",
        "unresolved": "attempt budget not exhausted",
        "retained": "no retained completion",
        "effect": "not committed",
        "result": "not recorded",
        "conflict": "not selected"
      },
      "values": [
        "op_A",
        "Not sent · P",
        "Not committed",
        "No completion record",
        "No reply expected"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": null,
        "payload": "P",
        "effect_committed": false,
        "result_recorded": false,
        "duplicate_effect": false,
        "response": "not sent",
        "authorized": true
      },
      "camera": [
        135,
        180
      ]
    },
    {
      "label": "Send attempt a1",
      "description": "The runtime transmits op_A with first attempt ID a1 and payload P across the request boundary. The tool endpoint checks authorization and looks up (C, R, op_A) within its retention window.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "Attempt a1",
        "request": "op_A · payload P",
        "timeout": "not observed",
        "unresolved": "attempt budget not exhausted",
        "retained": "no retained completion",
        "effect": "not committed",
        "result": "not recorded",
        "conflict": "not selected"
      },
      "values": [
        "op_A",
        "a1 · P",
        "Not committed",
        "No completion record",
        "awaiting reply"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": "a1",
        "payload": "P",
        "effect_committed": false,
        "result_recorded": false,
        "duplicate_effect": false,
        "response": "awaiting reply",
        "authorized": true
      },
      "camera": [
        135,
        180
      ],
      "motion": {
        "label": "op_A / a1",
        "route": [
          [
            238,
            144
          ],
          [
            308,
            144
          ]
        ],
        "role": "tool",
        "lock_camera": false
      }
    },
    {
      "label": "Claim the ID before execution",
      "marks": [{"x": 535, "y": 286}],
      "description": "On the Not found branch, the endpoint atomically claims op_A before execution. A concurrent duplicate with payload P would find the operation still running and receive a pending status. The endpoint applies the effect and records the result in the same transaction.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "Attempt a1",
        "request": "op_A · payload P",
        "timeout": "not observed",
        "unresolved": "attempt budget not exhausted",
        "retained": "available on retry",
        "effect": "a1 effect committed",
        "result": "result retained",
        "conflict": "not selected"
      },
      "values": [
        "op_A",
        "a1 · P",
        "Committed once",
        "Result durably retained",
        "awaiting reply"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": "a1",
        "payload": "P",
        "effect_committed": true,
        "result_recorded": true,
        "duplicate_effect": false,
        "response": "awaiting reply",
        "authorized": true
      },
      "camera": [
        595,
        295
      ],
      "motion": {
        "label": "op_A",
        "route": [
          [
            370,
            154
          ],
          [
            450,
            154
          ],
          [
            450,
            290
          ],
          [
            600,
            290
          ],
          [
            618,
            290
          ],
          [
            675,
            285
          ],
          [
            675,
            323
          ]
        ],
        "role": "tool",
        "lock_camera": false
      }
    },
    {
      "label": "Lose the reply after commit",
      "description": "The endpoint has committed the effect and stored the result, but the response packet for attempt a1 is lost on the network. From the timeout alone, the client cannot tell whether the effect occurred.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "Attempt a1",
        "request": "op_A · payload P",
        "timeout": "a1: effect unknown to client",
        "unresolved": "attempt budget not exhausted",
        "retained": "available on retry",
        "effect": "a1 effect committed",
        "result": "result retained",
        "conflict": "not selected"
      },
      "values": [
        "op_A",
        "a1 · P",
        "Committed once",
        "Result durably retained",
        "unknown"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": "a1",
        "payload": "P",
        "effect_committed": true,
        "result_recorded": true,
        "duplicate_effect": false,
        "response": "unknown",
        "authorized": true
      },
      "camera": [
        135,
        180
      ],
      "motion": {
        "label": "reply lost",
        "route": [
          [
            310,
            160
          ],
          [
            275,
            160
          ]
        ],
        "role": "fault",
        "lock_camera": false
      }
    },
    {
      "label": "Retry with fresh attempt a2",
      "description": "The retry policy sends a 2nd transport attempt (a2) carrying the exact same operation ID op_A, scope C/R, and payload P. Generating a fresh operation ID on timeout would risk executing the mutation twice.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "Attempt a2",
        "request": "op_A · payload P",
        "timeout": "a1: effect unknown to client",
        "unresolved": "attempt budget not exhausted",
        "retained": "available on retry",
        "effect": "a1 effect committed",
        "result": "result retained",
        "conflict": "not selected"
      },
      "values": [
        "op_A",
        "a2 · P",
        "Committed once",
        "Result durably retained",
        "unknown"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": "a2",
        "payload": "P",
        "effect_committed": true,
        "result_recorded": true,
        "duplicate_effect": false,
        "response": "unknown",
        "authorized": true
      },
      "camera": [
        135,
        180
      ],
      "motion": {
        "label": "op_A / a2",
        "route": [
          [
            135,
            232
          ],
          [
            30,
            232
          ],
          [
            30,
            152
          ],
          [
            238,
            144
          ],
          [
            308,
            144
          ]
        ],
        "role": "tool",
        "lock_camera": false
      }
    },
    {
      "label": "Return the retained result",
      "highlight": ["retained"],
      "description": "Endpoint lookup matches (C, R, op_A) with identical payload P in the 1st branch (Completed: same payload) and returns the stored result directly to the runtime without re-executing the external effect.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "Attempt a2",
        "request": "op_A · payload P",
        "timeout": "a1 timed out",
        "unresolved": "path unused · a2 succeeded",
        "retained": "matched P → return result",
        "effect": "a1 effect committed",
        "result": "result retained",
        "conflict": "not selected"
      },
      "values": [
        "op_A",
        "a2 · P",
        "Committed once",
        "Result durably retained",
        "stored result"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": "a2",
        "payload": "P",
        "effect_committed": true,
        "result_recorded": true,
        "duplicate_effect": false,
        "response": "retained R",
        "authorized": true
      },
      "camera": [
        535,
        140
      ],
      "marks": [
        {
          "x": 535,
          "y": 70,
          "r": 22,
          "color": "#16a34a"
        }
      ],
      "motion": {
        "label": "result",
        "route": [
          [
            535,
            70
          ],
          [
            450,
            70
          ],
          [
            450,
            160
          ],
          [
            310,
            160
          ],
          [
            240,
            160
          ],
          [
            135,
            160
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Probe a mismatched payload",
      "highlight": ["attempt", "request"],
      "description": "To test conflict handling, a separate request (a3) incorrectly reuses operation ID op_A under caller C and resource R but substitutes a different payload P2.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "Attempt a3",
        "request": "op_A · payload P2",
        "timeout": "a1 timed out",
        "unresolved": "path unused · a2 succeeded",
        "retained": "available on retry",
        "effect": "a1 effect committed",
        "result": "result retained",
        "conflict": "not selected"
      },
      "values": [
        "op_A",
        "a3 · P2",
        "Committed once",
        "Result durably retained",
        "stored result"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": "a3",
        "payload": "P2",
        "effect_committed": true,
        "result_recorded": true,
        "duplicate_effect": false,
        "response": "retained R",
        "authorized": true
      },
      "camera": [
        135,
        180
      ],
      "motion": {
        "label": "P2 / a3",
        "route": [
          [
            238,
            144
          ],
          [
            308,
            144
          ]
        ],
        "role": "tool",
        "lock_camera": false
      }
    },
    {
      "label": "Reject the ID conflict",
      "description": "Endpoint lookup detects that op_A is already bound to payload P rather than P2 and routes attempt a3 to the 3rd branch (Payload differs), returning a deterministic conflict error while leaving the committed effect and stored result intact. The effect was applied once. This protection requires the endpoint to store the operation ID and result durably, and it lasts only for the retention window. An old ID resubmitted after that window risks being treated as a new request.",
      "text": {
        "intent": "op_A · C / R · payload P",
        "attempt": "Attempt a3",
        "request": "op_A · payload P2",
        "timeout": "a1 timed out",
        "unresolved": "path unused · a2 succeeded",
        "retained": "available on retry",
        "effect": "a1 effect committed",
        "result": "result retained",
        "conflict": "P2 differs: reject"
      },
      "values": [
        "op_A",
        "a3 · P2",
        "Committed once",
        "Result durably retained",
        "Original result received · a3 rejected"
      ],
      "facts": {
        "operation": "op_A",
        "attempt": "a3",
        "payload": "P2",
        "effect_committed": true,
        "result_recorded": true,
        "duplicate_effect": false,
        "response": "conflict",
        "authorized": true
      },
      "camera": [
        595,
        140
      ],
      "motion": {
        "label": "conflict",
        "route": [
          [
            370,
            154
          ],
          [
            450,
            154
          ],
          [
            450,
            210
          ],
          [
            535,
            210
          ]
        ],
        "role": "fault",
        "lock_camera": false
      }
    }
  ],
  "name": "original-v3-idempotency-flow"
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
 function follow(x,y){active=[x,y];const scale=svg.getBoundingClientRect().width/vb.width;if(canvas.scrollWidth>canvas.clientWidth)canvas.scrollLeft=Math.max(0,x*scale-canvas.clientWidth/2);if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,y*scale-canvas.clientHeight/2);}
 function render(i,{stage,details}){
  if(!canvas.isConnected){if(choice)stage.append(choice);stage.append(canvas);details.append(cue,readout);}
  const frame=frames()[i];packet.setAttribute('visibility','hidden');markerLayer.replaceChildren();
  const prevText=i>0?Object.assign({},spec.defaults,frames()[i-1].text):null,currText=Object.assign({},spec.defaults,frame.text),drawnRects=new Set();
  const frameBox=(px,py,color='#0284c7')=>{const hits=baseRects.filter(r=>{const x=+r.getAttribute('x'),y=+r.getAttribute('y'),w=+r.getAttribute('width'),h=+r.getAttribute('height');return px>=x-6&&px<=x+w+6&&py>=y-6&&py<=y+h+6;}).sort((a,b)=>(+a.getAttribute('width')*+a.getAttribute('height'))-(+b.getAttribute('width')*+b.getAttribute('height'))||baseRects.indexOf(b)-baseRects.indexOf(a));if(hits[0]&&!drawnRects.has(hits[0])){drawnRects.add(hits[0]);markerLayer.append(node('rect',{x:hits[0].getAttribute('x'),y:hits[0].getAttribute('y'),width:hits[0].getAttribute('width'),height:hits[0].getAttribute('height'),rx:hits[0].getAttribute('rx')||4,fill:'none',stroke:color,'stroke-width':2.5}));return true;}return false;};
  for(const [key,b]of Object.entries(bindings)){b.node.innerHTML=b.original;if(b.font)b.node.setAttribute('font-size',b.font);if(b.fill)b.node.setAttribute('fill',b.fill);else b.node.removeAttribute('fill');if(b.weight)b.node.setAttribute('font-weight',b.weight);else b.node.removeAttribute('font-weight');b.node.removeAttribute('opacity');const value=currText[key];if(value!==undefined)b.node.textContent=value;if(spec.slots[key].font)b.node.setAttribute('font-size',spec.slots[key].font);b.node.removeAttribute('textLength');if(spec.slots[key].width&&b.node.getComputedTextLength()>spec.slots[key].width)b.node.setAttribute('textLength',spec.slots[key].width);b.node.setAttribute('lengthAdjust','spacingAndGlyphs');if(frame.highlight ? frame.highlight.includes(key) : prevText&&currText[key]!==prevText[key]&&!(i===2&&key==='retained')){b.node.setAttribute('fill','#0369a1');b.node.setAttribute('font-weight','700');frameBox(spec.slots[key].x,spec.slots[key].y,'#0284c7');}}
  for(const c of circles)for(const k of ['fill','stroke','stroke-width']){if(c[k]!==null)c.n.setAttribute(k,c[k]);}
  for(const p of frame.circles||[]){const c=circles.find(c=>Number(c.n.getAttribute('cx'))===p.x&&Number(c.n.getAttribute('cy'))===p.y&&Number(c.n.getAttribute('r'))===(p.r||8));if(!c)throw Error('Original graph node changed');for(const k of ['fill','stroke','stroke-width'])if(p[k])c.n.setAttribute(k,p[k]);}
  for(const m of frame.marks||[]){frameBox(m.x,m.y,m.color||'#0284c7');}
  if(i>0&&drawnRects.size===0&&frame.motion){const end=frame.motion.route.at(-1);frameBox(end[0],end[1],'#0284c7');}
  values.forEach((v,j)=>v.textContent=frame.values[j]);root.dataset.originalStep=String(i);root.dataset.originalFacts=JSON.stringify(frame.facts);root.dataset.originalVariant=variant;
  follow(...frame.camera);
  if(!details.querySelector('.v3-original-guard')){const p=document.createElement('p');p.className='v3-original-guard';p.textContent=spec.guard;details.append(p);}
 }
 function transition({from,to,onFrame,animate}){
  if(to!==from+1)return;const frame=frames()[to],motion=frame.motion;
  if(!motion){for(const key of frame.fade||[]){const n=bindings[key]?.node;if(n)animate(n,[{opacity:1},{opacity:.15}],{});}return;}
  const route=motion.route,lengths=route.slice(1).map((p,i)=>Math.hypot(p[0]-route[i][0],p[1]-route[i][1])),total=lengths.reduce((a,b)=>a+b,0);
  const width=Math.max(28,Math.min(112,motion.label.length*6+12));packet.querySelector('rect').setAttribute('x',-width/2);packet.querySelector('rect').setAttribute('width',width);packet.querySelector('text').textContent=motion.label;packet.dataset.role=motion.role||'state';packet.setAttribute('visibility','visible');
  onFrame(p=>{let d=total*p,j=0;while(j<lengths.length-1&&d>lengths[j]){d-=lengths[j];j++;}const t=lengths[j]?d/lengths[j]:0,a=route[j],b=route[j+1],x=a[0]+(b[0]-a[0])*t,y=a[1]+(b[1]-a[1])*t;packet.setAttribute('transform',`translate(${x} ${y})`);follow(...(motion.lock_camera?frame.camera:[x,y]));if(p>=1)packet.setAttribute('visibility','hidden');});
 }
 player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:spec.question,intro:'Follow 1 logical operation across 2 transport attempts, then a conflicting request that reuses its operation ID. The endpoint atomically claims the operation ID before execution, commits the effect once, returns the stored result on retry, and rejects a mismatched payload.',scope:spec.scope,steps,render,transition});
 const resize=new ResizeObserver(()=>follow(...active));resize.observe(canvas);const destroy=player.destroy;player.destroy=()=>{resize.disconnect();destroy();};return player;
};
})();
