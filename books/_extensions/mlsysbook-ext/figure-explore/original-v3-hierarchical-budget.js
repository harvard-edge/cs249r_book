(()=>{'use strict';const NAME="original-v3-hierarchical-budget",NS='http://www.w3.org/2000/svg';const el=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n};window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons[NAME]=async(root,context)=>{if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified artwork and original player required');const art=context.verifiedArtwork.cloneNode(true);art.classList.add(NAME+'-art');const all=[...art.querySelectorAll('*')],rects=[...art.querySelectorAll('rect')],texts=[...art.querySelectorAll('text')];const layer=el('g');art.append(layer);let attached=false;const proof=document.createElement('p');proof.className=NAME+'-proof';function attach(stage,details){if(!attached){stage.classList.add(NAME+'-stage');stage.tabIndex=0;stage.append(art);details.append(proof);attached=true}layer.replaceChildren();root.dataset.animationProgress='0'}function state(value){root.dataset.originalState=JSON.stringify(value)}function marker(x,y,label){const g=el('g',{'data-motion-object':'true'});g.append(el('rect',{x:-25,y:-10,width:50,height:20,rx:3,fill:'#fff7ed',stroke:'#c2410c'}),el('text',{'text-anchor':'middle',y:4,'font-size':11,fill:'#7c2d12'},label));g.setAttribute('transform',`translate(${x},${y})`);layer.append(g);return g}const TITLE="Why does stopping a child release no root funds?",INTRO="Follow the $5.000 root budget across 5 account boundaries to see why stopping the fuzzing child locally releases $0 until its $0.70 late bill settles.",SCOPE="Root and child budget conservation across the 5 account boundaries of the chapter's late-bill worksheet: root budget C_max = E + R + F = $5.000 (5000 mills), initial planning charge $0.042 (42 mills), trace child allocation $1.20 (1200 mills, settling at $0.38), and fuzzing child allocation $2.50 (2500 mills, with $0.85 settled locally, a $1.00 pending remote reservation, and a $0.70 late remote bill).",steps=[
{"label": "Planning settled", "description": "At boundary 1 of 5 (first bar), the root account of $5.000 records the settled planning charge E = $0.042, reserved funds R = $0, and free balance F = $4.958."},
{"label": "Grant allocations", "description": "At boundary 2 (second bar), delegating $1.20 to the trace child and $2.50 to the fuzzing child moves $3.70 from free to reserved: settled E = $0.042, reserved R = $3.70 ($1.20 + $2.50), and free F = $1.258."},
{"label": "Close trace child", "description": "At boundary 3 (third bar), the trace child closes with a final charge of $0.38, adding $0.38 to settled (E = $0.042 + $0.380 = $0.422) and returning its unused $1.20 - $0.38 = $0.82 to free (F = $2.078), while the fuzzing child's $2.50 remains reserved."},
{"label": "Stop fuzzing locally", "description": "At boundary 4 (fourth bar and expanded Fuzzing child bar), local process termination releases $0 at the root (E = $0.422, R = $2.50, F = $2.078). The child's entire $2.50 allocation stays reserved until its account closes, and the account cannot close while $1.00 is reserved for a pending remote operation. The child also holds $0.85 settled and $0.65 free."},
{"label": "Settle and close", "description": "At boundary 5 (bottom bar), the remote operation settles its late bill of $0.70 out of the $1.00 pending reservation, closing the fuzzing child with $0.85 + $0.70 = $1.55 settled (root E = $0.422 + $1.550 = $1.972, R = $0) and returning $0.30 + $0.65 = $0.95 to free (root F = $3.028). The cost of this safety is that the root could not reassign any of the $2.50 while the bill was pending."}];

const budget=5000,planning=42,traceAllocation=1200,fuzzAllocation=2500,traceCharge=380,fuzzLocal=850,late=700;const balances=[[planning,0],[planning,traceAllocation+fuzzAllocation],[planning+traceCharge,fuzzAllocation],[planning+traceCharge,fuzzAllocation],[planning+traceCharge+fuzzLocal+late,0]].map(([e,r])=>({e,r,f:budget-e-r}));const ys=[61,117,187,243,422];const rows=ys.map(y=>rects.filter(n=>+n.getAttribute('y')===y&&+n.getAttribute('height')===26));
if(rows.some(a=>a.length<2))throw Error('Budget source rows changed');
const phone=window.matchMedia('(max-width: 540px)');
const fullView=art.getAttribute('viewBox');
// Keep the settled column at x=576 and the wider key above the first bar.
// Vertical cuts fall between row titles, bars, and the allocation labels.
const phoneViews=[
  [12,33,642,60],
  [12,93,612,72],
  [12,165,612,54],
  [12,219,612,164],
  [12,312,612,144]
];
const focus=el('path',{fill:'none',stroke:'none','data-mlsys-focus':''});
art.insertBefore(focus,layer);
let framedStep=0;
function frameStep(i){
  framedStep=i;
  const box=phone.matches?phoneViews[i]:null;
  art.setAttribute('viewBox',box?box.join(' '):fullView);
  const [x,y,w,h]=box||fullView.trim().split(/[\s,]+/).map(Number);
  const inset=box?18:h*0.08;
  focus.setAttribute('d',`M${x+w*0.08},${y+inset}h${w*0.84}v${h-2*inset}h${-w*0.84}z`);
}
function reframe(){frameStep(framedStep)}
function render(i,{stage,details}){attach(stage,details);frameStep(i);texts.forEach(n=>n.style.visibility='');for(let j=0;j<rows.length;j++)rows[j].forEach(n=>n.style.opacity=j<=i?'1':'.1');rects.filter(n=>+n.getAttribute('y')===325).forEach(n=>n.style.opacity=i>=3?'1':'.1');for(const n of all){
  if(n.tagName==='path'||(n.tagName==='line'&&+n.getAttribute('y1')>=260)){
    const settlement=n.matches('path[fill="none"],line[y1="353"]');
    n.style.opacity=i>=(settlement?4:3)?'1':'.1';
  }
}all.filter(n=>n.tagName==='line'&&+n.getAttribute('y1')<260).forEach(n=>n.style.opacity=i>=1?'1':'.1');for(const n of texts){const y=+n.getAttribute('y');if(y>=110)n.style.opacity=(y<170?i>=1:y<230?i>=2:y<375?i>=3:i>=4)?'1':'.15'}const b=balances[i];const usd=m=>'$'+(m/1000).toFixed(3);proof.textContent='Root conservation: settled E = '+usd(b.e)+' ('+b.e+' mills) + reserved R = '+usd(b.r)+' ('+b.r+' mills) + free F = '+usd(b.f)+' ('+b.f+' mills) = $5.000 (5000 mills). '+(i===3?'Fuzzing child at local stop: settled $0.850 + pending remote $1.000 + free $0.650 = $2.500; root keeps all $2.500 reserved until the remote bill settles.':i===4?'Late bill ($0.700) settles from the $1.000 remote bound, returning $0.300 + $0.650 = $0.950 to root free balance.':i===2?'Trace child settled $0.380 and returned $0.820 to root free; fuzzing allocation ($2.500) stays reserved.':'Each child allocation stays reserved at the root until all child liabilities settle and the child account closes.');state({mills:b,budget,childStopped:i>=3,remoteSettled:i===4});stage.scrollLeft=0}
function transition({from,to,onFrame}){frameStep(to);const a=balances[from],b=balances[to],y=ys[to];texts.filter(n=>+n.getAttribute('y')>=y&&+n.getAttribute('y')<=y+26).forEach(n=>n.style.visibility='hidden');const parts=[['e','#e2e8f0','#64748b'],['r','#fef3c7','#d97706'],['f','#dcfce7','#16a34a']].map(([k,fill,stroke])=>{const n=el('rect',{y,height:26,fill,stroke,'data-motion-object':'true'});layer.append(n);return{k,n}});proof.textContent='Committed before (mills): E='+a.e+', R='+a.r+', F='+a.f+'. Pending boundary: '+steps[to].label+'. Interpolating bar segments are not settled balances. '+(to===3?'Local stop leaves the reservation unchanged.':'Reuse follows completed settlement and closure.');onFrame(p=>{root.dataset.animationProgress=String(p);let x=20;for(const{k,n}of parts){const width=(a[k]+(b[k]-a[k])*p)/budget*540;n.setAttribute('x',x);n.setAttribute('width',width);x+=width}})}

const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,title:TITLE,intro:INTRO,layout:'compact',scope:SCOPE,steps,render,transition});
phone.addEventListener('change',reframe);
return{pause:()=>player.pause(),destroy:()=>{phone.removeEventListener('change',reframe);player.destroy()}};};})();