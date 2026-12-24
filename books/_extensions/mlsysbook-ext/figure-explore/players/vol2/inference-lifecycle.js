/* Scoped stateful extension of the inspected original artwork. */
(()=>{'use strict';const L={"title": "When does a generated token enter the KV cache?", "intro": "Trace 2 prompt tokens p0, p1 and 2 generated tokens y0, y1 across the CPU-GPU serving pipeline and KV cache.", "scope": "The GPU consumes two prompt tokens (p0, p1) and samples two output tokens (y0, y1). A token enters the KV cache when the GPU consumes it as input. The timing strip shows when each output reaches the client. Segment widths are illustrative.", "lanes": ["CPU · route and tokenize", "GPU · consumed inputs / KV", "GPU · sampled token", "CPU · response stream"], "steps": [{"label": "Admit, tokenize, and batch", "description": "The load balancer routes and admits the request. The CPU tokenizes the prompt into IDs p0 and p1. The request waits in a queue until the scheduler includes it in a batch. Routing, tokenization, queueing, and batching all contribute to time to first token (TTFT).", "cards": [[0, "Prompt → p0 p1 · batched", "queue"], [1, "KV empty", "available"]]}, {"label": "Prefill consumes the prompt", "description": "Token IDs p0, p1 cross from CPU to prefill on the GPU, which processes the whole prompt in one parallel pass and writes K, V entries KV[p0,p1] into the HBM KV cache. The first output token y0 is sampled from the final logits, which completes the GPU work for TTFT. Sampling alone does not add KV(y0) to the cache.", "cards": [[0, "Prompt IDs delivered", "queue"], [1, "KV[p0,p1]", "available"], [2, "y0 sampled · not cached", "compute"]]}, {"label": "Send y0 to detokenization and decode", "description": "Prefill sends the first token ID y0 to both CPU detokenization and GPU decode. The CPU detokenizes y0 and streams it to the client. TTFT ends when the client receives y0. The cache holds only KV[p0,p1] until decode consumes y0.", "cards": [[1, "KV[p0,p1]", "available"], [2, "y0 ready for decode", "compute"], [3, "y0 delivered", "queue"]]}, {"label": "Decode consumes y0", "description": "In the single gap between this stream's two output tokens, decode reads KV[p0,p1], consumes y0 as model input, and appends KV(y0) to form KV[p0,p1,y0]. The second output token y1 is sampled from the logits of this step and remains outside the KV cache.", "cards": [[1, "KV[p0,p1,y0]", "available"], [2, "y1 sampled · not cached", "compute"], [3, "y0 delivered", "queue"]]}, {"label": "Deliver and release", "description": "The CPU detokenizes y1 and streams it to the client. The gap between the arrivals of y0 and y1 is this request's TPOT, so delivering both tokens takes TTFT + TPOT. The request then finishes and releases its paged KV cache. Generation ended before another decode step could consume y1, so the cache never held KV(y1).", "cards": [[1, "Request KV released", "available"], [2, "y1 never consumed · no KV(y1)", "compute"], [3, "y0 y1 delivered · complete", "queue"]]}], "guard": "Time to first token runs from the request to the first token at the client. Time per output token is the mean gap between subsequent token arrivals, including decode and delivery. A sampled token enters the KV cache when the next step consumes it as input."};window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v2-inference-lifecycle"]=async(root,context)=>{
if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified artwork/shared player required');
root.classList.add("original-v2-inference-lifecycle");const make=(tag,cls,text)=>{const n=document.createElement(tag);n.className=cls;if(text!=null)n.textContent=text;return n;};
const transfers=[[0, 1, "Consume p0 p1 \u2192 cache KV(p0,p1)"], [2, 3, "y0 \u2192 detokenize and decode"], [2, 1, "Consume y0 \u2192 append KV(y0)"], [2, 3, "y1 \u2192 text \u00b7 then release request KV"]];const board=make('div','v2b-board'),lanes=L.lanes.map((label,i)=>{const lane=make('section','v2b-lane');lane.dataset.lane=i;lane.append(make('h5','',label));const content=make('div','v2b-content');lane.append(content);board.append(lane);return content;});
const invariant=make('p','v2b-invariant',L.guard);const reference=make('details','v2b-reference');reference.append(make('summary','','Inspect original complete diagram'));const art=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';const source=make('div','v2b-source');source.tabIndex=0;source.setAttribute('aria-label','Original diagram with changing values; scroll to inspect on small screens');source.append(art);const overlay=document.createElementNS(NS,'g');art.append(overlay);reference.append(board);let mounted=false;
const positions=[[[130, 200], [370, 200]], null, [[575, 265], [575, 200]], [[575, 265], [130, 325]]];
// Trace both destinations of y0, or the return path of y1.
function tokenRoutes(index){
  const routes=index===4 ? ['M490,264 H217'] : ['M340,216 V235 H238 V253 H217','M340,216 V235 H465 V253 H488'];
  return routes.map(d=>{
    const path=document.createElementNS(NS,'path');
    path.setAttribute('d',d);
    path.setAttribute('fill','none');
    path.setAttribute('stroke','#b45309');
    path.setAttribute('stroke-width',2.5);
    overlay.append(path);
    return path;
  });
}
function liveArt(index){overlay.replaceChildren();art.dataset.liveState=String(index);if(index===2||index===4)tokenRoutes(index);const kv=art.querySelector('text[x="575.0"][y="208.45"]');kv.textContent=['empty','p0,p1','p0,p1','p0,p1,y0','released'][index];kv.dataset.kvTokens=['','p0,p1','p0,p1','p0,p1,y0',''][index];const response=art.querySelector('text[x="130.0"][y="324.5"]');response.textContent=['Response pending','Response pending','y0 streamed','y0 streamed','y0 y1 complete'][index];const decode=art.querySelector('text[x="575.0"][y="276.45"]');decode.textContent=['not started','awaiting first input','y0 next input','y0 consumed → y1','request complete'][index];const boxes=[[[45,112,170,40],[45,176,170,40],[20,396,216,28]],[[285,176,170,40],[490,176,170,40],[238,396,168,28]],[[45,244,170,40],[45,304,170,32],[238,396,168,28]],[[490,244,170,40],[490,176,170,40],[408,396,216,28]],[[45,244,170,40],[45,304,170,32],[408,396,216,28],[626,396,54,28]]][index]||[];for(const[x,y,w,h]of boxes){const r=document.createElementNS(NS,'rect');Object.entries({x:x-2,y:y-2,width:w+4,height:h+4,rx:4,fill:'none',stroke:'#b45309','stroke-width':2.5}).forEach(([k,v])=>r.setAttribute(k,v));overlay.append(r);}}

function endpoint(index){board.querySelectorAll('.v2b-packet').forEach(n=>n.remove());liveArt(index);root.dataset.state=String(index);lanes.forEach(l=>l.replaceChildren());for(const [lane,text,kind]of L.steps[index].cards){const card=make('div','v2b-card v2b-'+kind,text);card.dataset.motionObject='true';card.dataset.identity=text;lanes[lane].append(card);}board.style.opacity='1';board.style.transform='none';root.dataset.animationProgress='1';}
// Pan across the live SVG at its existing scale. Distant regions need
// separate windows on phones so the cache and the delivery stay visible.
const full=art.getAttribute('viewBox'), drawing=document.createElementNS(NS,'g');
const defs=art.querySelector('defs'), views=document.createElementNS(NS,'g');
for(const child of [...art.children])if(child!==defs)drawing.append(child);
art.append(drawing,views);
views.setAttribute('data-mlsys-focus','');
const kvBox=art.querySelector('text[x="575.0"][y="208.45"]');

// Windows in source coordinates, bounded by the gaps between adjacent boxes.
// Keep the two ends of each token path, and pan the timing label independently.
const cpu=[30,46,230,222], output=[30,238,230,345], prefill=[275,169,465,221];
const cache=[481,168,669,311], first=[215,215,490,256], later=[215,242,490,272];
const ttft=[110,365,316,385], tpot=[408,365,624,385];
const delivery=[232,391,412,431], gap=[402,391,630,431], finish=[620,391,686,431];
const gpu=[265,145,310,167], host=[25,20,69,45];
const frames=[
  [host, cpu, gpu, [481,168,669,222], ttft, [14,391,242,431]],
  [gpu, prefill, cache, ttft, delivery],
  [gpu, prefill, first, cache, host, output, ttft, delivery],
  [gpu, cache, tpot, gap],
  [gpu, cache, later, host, output, tpot, [402,391,686,431]]
];
function whole(){
  views.replaceChildren();
  overlay.setAttribute('data-mlsys-focus','');
  kvBox.setAttribute('data-mlsys-keep','');
  if(drawing.parentNode===defs)art.insertBefore(drawing,views);
  art.setAttribute('viewBox',full);
  art.style.removeProperty('min-width');
}
function frameStep(){
  if(!source.clientWidth||moving)return;
  whole();
  const size=art.getBoundingClientRect().width;
  const scale=size/art.viewBox.baseVal.width;
  if(size<=source.clientWidth+1)return;
  const index=Number(art.dataset.liveState);
  const width=source.clientWidth/scale;
  // Keep the complete pipeline together if only its outer margins overflow.
  if(width>=680){
    source.scrollLeft=(size-source.clientWidth)/2;
    return;
  }
  overlay.removeAttribute('data-mlsys-focus');
  kvBox.removeAttribute('data-mlsys-keep');
  const regions=frames[index].slice();
  if(index===4&&width<284)regions.splice(-1,1,gap,finish);
  // When space allows, include the full timing interval.
  if(width>=444){
    if(index<=2)regions.splice(-2,2,[10,361,415,436]);
    if(index===3||index===4)regions.splice(-2,2,[402,361,690,436]);
  }

  // Only include complete shapes. In particular, exclude neighboring timeline
  // boxes and connectors that would otherwise end at the edge of a window.
  const items=[...drawing.children,...overlay.children].filter(el=>el!==overlay)
    .map(el=>[el,el.localName==='text'
      ? {x:Number(el.getAttribute('x')),y:Number(el.getAttribute('y')),width:0,height:0}
      : el.getBBox()]);
  defs.append(drawing);
  let top=10;
  // The stacked return path crosses panes, left of the loop and CPU heading.
  const returnPaths=[], returnX=width/2-40;
  let decodeBottom;
  for(const region of regions){
    const [x,y,right,bottom]=region;
    const pane=document.createElementNS(NS,'svg');
    const center=(x+right)/2;
    pane.setAttribute('y',top);
    pane.setAttribute('width',width);
    pane.setAttribute('height',bottom-y+6);
    pane.setAttribute('viewBox',[center-width/2,y-3,width,bottom-y+6].join(' '));
    if(region===cache)decodeBottom=top+3+(284-y);
    if(region===output&&returnPaths.length){
      const detokenizeTop=top+3+(244-y);
      // Preserve the original arrowhead and its highlight in the shared view.
      for(const path of returnPaths){
        path.setAttribute('d',`M${returnX},${decodeBottom} V${detokenizeTop-4}`);
        views.append(path);
      }
    }
    for(const [el,b] of items){
      if(b.x<x||b.y<y||b.x+b.width>right||b.y+b.height>bottom)continue;
      const copy=el.cloneNode(true);
      if(region===later&&el.localName==='path'){
        returnPaths.push(copy);
        continue;
      }
      if(region===later&&el.localName==='text'){
        copy.setAttribute('x',center-width/2+returnX+8);
        copy.setAttribute('text-anchor','start');
      }
      // Shorten only horizontal spans of long token routes on small phones.
      if(el.localName==='path'&&region===first&&right-x+20>width){
        const ratio=(width-20)/(right-x);
        copy.setAttribute('transform',`translate(${center} 0) scale(${ratio} 1) translate(${-center} 0)`);
      }
      pane.append(copy);
    }
    views.append(pane);
    top+=bottom-y+6;
  }
  art.setAttribute('viewBox',[0,0,width,top+6].join(' '));
  art.style.minWidth=source.clientWidth+'px';
}
let moving=false, lastWidth=0;
const observer=new ResizeObserver(()=>{
  if(lastWidth===source.clientWidth)return;
  lastWidth=source.clientWidth;
  frameStep();
});
observer.observe(source);
const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:L.title,intro:L.intro,scope:L.scope,steps:L.steps,render(index,{stage,details}){if(!mounted){stage.append(source);details.append(board,invariant);mounted=true;}moving=false;endpoint(index);frameStep();},transition({from,to,onFrame}){if(to!==from+1)return;moving=true;whole();root.dataset.pending=String(to);const transfer=transfers[Math.max(0,to-1)],pos=positions[Math.max(0,to-1)];overlay.replaceChildren();
if(to===2){
  const routes=tokenRoutes(to);
  const length=Math.max(...routes.map(path=>path.getTotalLength()));
  for(const path of routes){
    path.dataset.motionObject='true';
    path.dataset.identity=transfer[2];
    path.setAttribute('stroke-dasharray',length);
  }
  source.scrollLeft=Math.max(0,340*art.getBoundingClientRect().width/700-source.clientWidth/2);
  onFrame(p=>{
    root.dataset.animationProgress=String(p);
    for(const path of routes)path.setAttribute('stroke-dashoffset',length*(1-p));
  });
  return;
}
const packet=document.createElementNS(NS,'g');packet.dataset.motionObject='true';const rect=document.createElementNS(NS,'rect');Object.entries({x:-77,y:-20,width:154,height:40,rx:3,fill:'#fff7ed',stroke:'#d97706','stroke-width':2}).forEach(([k,v])=>rect.setAttribute(k,v));const label=document.createElementNS(NS,'text');Object.entries({x:0,y:-3,'text-anchor':'middle','font-size':10,fill:'#7c2d12'}).forEach(([k,v])=>label.setAttribute(k,v));label.textContent=transfer[2].slice(0,27);const pending=document.createElementNS(NS,'text');Object.entries({x:0,y:12,'text-anchor':'middle','font-size':10,fill:'#7c2d12'}).forEach(([k,v])=>pending.setAttribute(k,v));pending.textContent='in flight · not committed';packet.append(rect,label,pending);overlay.append(packet);onFrame(p=>{root.dataset.animationProgress=String(p);packet.setAttribute('transform',`translate(${pos[0][0]+(pos[1][0]-pos[0][0])*p},${pos[0][1]+(pos[1][1]-pos[0][1])*p})`);source.scrollLeft=Math.max(0,(pos[0][0]+(pos[1][0]-pos[0][0])*p)*art.getBoundingClientRect().width/(+art.getAttribute('viewBox').split(' ')[2])-source.clientWidth/2);});}});
return{pause:()=>player.pause(),destroy:()=>{observer.disconnect();player.destroy();}};};})();
