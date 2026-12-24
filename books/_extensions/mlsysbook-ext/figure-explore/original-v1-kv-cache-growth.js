(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons["original-v1-kv-cache-growth"]=async(root,{outer,verifiedArtwork})=>{
if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified canonical plot required');root.classList.add("original-v1-kv-cache-growth");const inputs={"bytes_per_token_per_request": 327680, "cache_budget_gb": 50.599345920000005, "decimal_gb_bytes": 1000000000.0};
// Keep the retained state unchanged during the rejected extension at step 3.
const states=[[32,4096],[32,4800],[32,4800],[16,4800],[16,8192],[8,8192],[8,16000]];
const gb=(b,t)=>b*t*inputs.bytes_per_token_per_request/inputs.decimal_gb_bytes;
const capacity=inputs.cache_budget_gb.toFixed(2);
const usedAt=i=>gb(...states[i]).toFixed(2);
// Subtract before rounding. Subtracting two displayed values can change the last digit.
const freeAt=i=>(inputs.cache_budget_gb-gb(...states[i])).toFixed(2);
const steps=[
  ["Admit 32 requests at 4,096 tokens", `The 32 requests each retain a private history of 4,096 tokens (${inputs.bytes_per_token_per_request.toLocaleString()} B/token). Together they use ${usedAt(0)} GB of the ${capacity} GB available after loading the weights, leaving ${freeAt(0)} GB free.`],
  ["Extend every request to 4,800 tokens", `Appending tokens preserves all earlier KV records. With 32 requests at 4,800 tokens each, the cache holds ${usedAt(1)} GB with ${freeAt(1)} GB free.`],
  ["Try extending to 5,000 tokens", `Extending all 32 requests to 5,000 tokens would require ${gb(32,5000).toFixed(2)} GB, exceeding the ${capacity} GB budget. The system rejects the extension and retains 4,800 tokens per request (${usedAt(2)} GB).`],
  ["Finish and release half the requests", `After their final decode step, 16 requests release their private histories. Occupancy falls from ${usedAt(2)} GB to ${usedAt(3)} GB. The 16 remaining requests still hold 4,800 tokens each.`],
  ["Extend remaining requests to 8,192 tokens", `With 16 requests active, each context can grow to 8,192 tokens. The cache uses ${usedAt(4)} GB and has ${freeAt(4)} GB free.`],
  ["Finish and release 8 more requests", `Eight more requests finish. The 8 remaining histories of 8,192 tokens each use ${usedAt(5)} GB and leave ${freeAt(5)} GB free.`],
  ["Extend the 8 survivors to 16,000 tokens", `Each remaining request can extend to 16,000 tokens. Together they use ${usedAt(6)} GB of the ${capacity} GB budget, leaving ${freeAt(6)} GB free. The budget holds contexts this long for 8 requests, whereas 32 requests could not all extend even to 5,000 tokens.`]
].map(([label,description])=>({label,description}));
const make=(tag,cl,text)=>{const n=document.createElement(tag);if(cl)n.className=cl;if(text!=null)n.textContent=text;return n;};const plot=verifiedArtwork.cloneNode(true),ns='http://www.w3.org/2000/svg',sv=(tag,attrs={},text)=>{const n=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;};const vb=plot.viewBox.baseVal,W=vb.width,H=vb.height;if(W!==3391||(H!==2221&&H!==2379))throw Error('KV plot pixel geometry changed');const layer=sv('g'),extra=sv('g',{'data-kv-extras':''}),halo=sv('circle',{r:48,fill:'#ffd669','fill-opacity':.35,stroke:'#7a5a00','stroke-width':6}),marker=sv('circle',{r:32,stroke:'#111','stroke-width':6,fill:'#ffd669'});layer.append(extra,halo,marker);plot.append(layer);
const box=make('div','vb-plot'),budget=make('div','vb-budget'),readout=make('p','vb-readout');box.append(plot);const histories=make('div','vb-histories');
// The legend above the axes shifts and shortens the plot. Map the original
// pixel anchors to the new axis centers, retaining the earlier reviewed PNG.
const plotY=y=>H===2221?y:2052-(1894-y)*(2052-297)/(1894-93);
const position=(b,t)=>[
  381+(3264-381)*t/32000,
  plotY(1894-(1894-93)*gb(b,t)/120)
];
// Both the legend and the growth annotation use 9 pt in the 600 dpi plot.
const chartFont={'font-family':'Arial, sans-serif','font-size':9*600/72};
function moveGrowthLabel() {
  // Cover only the raster text and arrow, restoring the 16k grid dashes.
  const [gx,gy]=position(4,22200);
  extra.append(
    sv('rect',{x:1360,y:plotY(1318),width:495,height:plotY(1410)-plotY(1318),fill:'white'}),
    sv('rect',{x:1620,y:plotY(1410),width:112,height:plotY(1584)-plotY(1410),fill:'white'}),
    sv('line',{x1:1823,x2:1823,y1:plotY(1325),y2:plotY(1410),stroke:'#eaeaea','stroke-width':7,'stroke-dasharray':'25 10'}),
    sv('text',{...chartFont,x:gx-120,y:gy-180,'text-anchor':'middle',fill:'#333'},'Linear Growth'),
    sv('path',{d:`M${gx-75} ${gy-145} l63 120 m-29 -20 l29 20 -1 -35`,fill:'none',stroke:'black','stroke-width':8,'stroke-linecap':'round','stroke-linejoin':'round'})
  );
}
const baseDescriptions=steps.map(s=>s.description);function pending(to){steps[to].description=baseDescriptions[to];const p=root.querySelector('.mlsys-original-narration p');if(p)p.textContent=steps[to].description;}
function plotState(i,b,t) {
  const [x,y]=position(b,t);
  halo.setAttribute('cx',x);
  halo.setAttribute('cy',y);
  marker.setAttribute('cx',x);
  marker.setAttribute('cy',y);
  extra.replaceChildren();
  if(b===8) {
    moveGrowthLabel();
    const [x0,y0]=position(8,0),[x1,y1]=position(8,32000);
    const xAt=y=>x0+(x1-x0)*(y-y0)/(y1-y0);
    // Only the printed budget label crosses the dashed line now.
    for(const [a,z] of [[y0,plotY(1140)],[plotY(1030),y1]]) {
      extra.append(sv('line',{x1:xAt(a),y1:a,x2:xAt(z),y2:z,stroke:'#005f8e','stroke-width':7,'stroke-dasharray':'18 12'}));
    }
    extra.append(sv('text',{...chartFont,x:x1-40,y:y1-50,'text-anchor':'end','font-weight':'700',fill:'#005f8e'},'Batch Size 8'));
  }
  if(i===2) {
    const [x2,y2]=position(b,5000);
    // The target lies inside the halo. Put the red arrow tip at its exact
    // coordinates, above the ring but outside the retained yellow disk.
    layer.append(extra);
    extra.append(
      sv('path',{d:`M${x2} ${y2} l-62 -44 24 -7 -148 -211 10 -7 148 211 14 -21 Z`,fill:'#cb202d',stroke:'white','stroke-width':3}),
      sv('text',{...chartFont,x:420,y:plotY(790),'font-weight':'700',fill:'#cb202d'},'5,000 rejected')
    );
  } else layer.prepend(extra);
}
function render(i,{stage,details}){
  steps.forEach((s,j)=>s.description=baseDescriptions[j]);
  // Keep the numbers outside the axes so the plotted curves stay readable on phones.
  if(!box.isConnected){stage.append(box,readout);(details||stage).append(budget,histories);}
  const [b,t]=states[i],used=gb(b,t);
  plotState(i,b,t);
  budget.replaceChildren();const fill=make('div','vb-budget-fill',`${used.toFixed(2)} GB retained`);fill.style.width=100*used/inputs.cache_budget_gb+'%';budget.append(fill);histories.replaceChildren();const groupCount=b/8;for(let g=0;g<4;g++){const row=make('div','vb-history-row'),label=make('span','',`Requests ${g*8+1}–${g*8+8}`),track=make('div','vb-history-track'),retained=make('div','vb-history-retained');const live=g>=4-groupCount;retained.dataset.group=String(g);retained.style.width=live?100*t/16000+'%':'0';retained.textContent='';if(live)track.append(make('span','vb-history-label',`${t.toLocaleString()} tokens each`));track.append(retained);if(!live)track.append(make('span','vb-freed','released after final reader'));if(i===2&&live){const rejected=make('div','vb-history-rejected','');rejected.style.width=100*5000/16000+'%';track.append(rejected);}row.append(label,track);histories.append(row);}histories.append(make('p','','Each row represents eight separate request histories, never shared payload storage. Bar length is retained context; byte budget above counts all requests.'));if(i===2)histories.append(make('p','',`Dashed red target: 5,000 tokens; rejected. The retained histories remain at ${t.toLocaleString()} tokens.`));const free=inputs.cache_budget_gb-used;readout.textContent=`${b} live requests × ${t.toLocaleString()} retained tokens · KV ${used.toFixed(2)} GB · free cache budget ${free.toFixed(2)} GB of ${inputs.cache_budget_gb.toFixed(2)} GB.${i===2?` Rejected target: ${gb(32,5000).toFixed(2)} GB; retained state unchanged.`:''}`;root.dataset.batch=String(b);root.dataset.tokens=String(t);root.dataset.kvGb=String(used);root.dataset.rejected=String(i===2);root.dataset.endpoint=String(i);}
const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};__syncFocusGuard(plot);return window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Trace how active batch size from 32 down to 8 requests and context length from 4,096 up to 16,000 tokens compete for the 50.60 GB KV cache budget.',title:'How do active requests compete with context length?',scope:"Canonical 70B-class GQA model, FP16 KV, INT4 weights and the original H100 budget. A uniform-context batch is used for clarity. Capacity excludes runtime workspace, as in the source. Markers use the original curves and axes; motion is illustrative, not latency.",steps,render,transition:({from,to,onFrame})=>{pending(to);const a=position(...states[from]),b=position(...states[to]);const [oldCount,oldTokens]=states[from],[newCount,newTokens]=states[to];const retained=histories.querySelectorAll('.vb-history-retained'),fill=budget.querySelector('.vb-budget-fill');onFrame(p=>{const cx=a[0]+(b[0]-a[0])*p,cy=a[1]+(b[1]-a[1])*p;halo.setAttribute('cx',cx);halo.setAttribute('cy',cy);marker.setAttribute('cx',cx);marker.setAttribute('cy',cy);fill.style.width=(100*(gb(oldCount,oldTokens)+(gb(newCount,newTokens)-gb(oldCount,oldTokens))*p)/inputs.cache_budget_gb)+'%';retained.forEach((n,g)=>{if(g<4-oldCount/8)return;if(g<4-newCount/8)n.style.opacity=String(1-p);else n.style.width=(100*(oldTokens+(newTokens-oldTokens)*p)/16000)+'%';});});}});
};})();
