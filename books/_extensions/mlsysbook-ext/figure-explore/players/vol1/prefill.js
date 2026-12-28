/* The chapter's verified TikZ artwork, with token identity and cache lifetime. */
(() => {
  'use strict';
  const NS='http://www.w3.org/2000/svg';
  const make=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));if(text!==undefined)el.textContent=text;return el;};
  const lesson=[
    ['Start with the prompt','The 4 blue prompt tokens (“The,” “cat,” “sat,” “on”) are known at the start. The KV cache has 0 entries, and the 3 future decoded words have not appeared yet.','ready',0],
    ['Process the whole prompt','All 4 prompt tokens enter the wide prefill pass together. Each layer reuses its projection weights across all 4 prompt positions.','prefill',0],
    ['Save the prompt keys and values','Prefill writes 4 key/value entries (“The · cat · sat · on”) into the KV cache so later decode passes can attend to the prompt without recomputing it.','write-prompt',4],
    ['Predict the first token: “the”','The final prompt position (“on”) predicts the first output token, “the.” That prediction will become the input to decode pass 1; the KV cache still holds 4 entries.','first',4],
    ['Decode “the”: read earlier entries','Input token “the” enters decode pass 1 (1 token wide). Its query attends to the 4 stored prompt entries and to the keys and values just computed for “the.”','read',4,0],
    ['Append the consumed token: “the”','Decode pass 1 appends the keys and values of its consumed input “the” to the KV cache, which now retains 5 entries (“The · cat · sat · on · the”).','append',5,0],
    ['Predict the next token: “mat”','Decode pass 1 emits the next prediction, “mat.” The KV cache still has 5 entries ending at “the” because “mat” has not been consumed by a pass yet.','emit',5,0],
    ['Feed “mat” into the next pass','Predicted token “mat” follows the dashed autoregressive handoff arrow to become the single input token for decode pass 2. The KV cache remains at 5 entries.','handoff',5,1],
    ['Decode “mat”: read earlier entries','Input token “mat” enters decode pass 2 and reads all 5 earlier KV cache entries (“The · cat · sat · on · the”) while processing only 1 new token.','read',5,1],
    ['Append the consumed token: “mat”','Decode pass 2 saves the keys and values of “mat,” growing the KV cache to 6 entries (“The · cat · sat · on · the · mat”).','append',6,1],
    ['Predict the next token: “today”','Decode pass 2 predicts “today.” It remains an unconsumed output prediction while the KV cache holds 6 entries.','emit',6,1],
    ['Feed “today” into the next pass','Predicted token “today” is fed back along the dashed arrow as the input to decode pass 3. The KV cache still holds 6 entries ending at “mat.”','handoff',6,2],
    ['Decode “today”: read earlier entries','Input token “today” enters decode pass 3 and reads all 6 earlier KV cache entries. Every decode step reads a longer cached history for just 1 new token.','read',6,2],
    ['Append the consumed token: “today”','Decode pass 3 appends the keys and values of “today,” bringing the KV cache to 7 retained entries (4 prompt tokens plus 3 consumed decode tokens).','append',7,2],
    ['Predict the end token','Decode pass 3 emits “[end],” stopping generation. Because no further pass consumes “[end],” the KV cache stops at 7 entries.','emit',7,2],
    ['Compare the two phases','Prefill reuses projection weights across 4 prompt tokens. Each decode step reads the streamed weights and the earlier keys and values. The cache grows from 4 to 7 entries.','complete',7,2],
    ['Release the request cache','Once “[end]” stops generation, the runtime releases all 7 KV entries held for this request. Prefill can be compute-bound for a long prompt. At batch one, decode often waits for memory as it reads the streamed weights and the growing cache.','release',0,2]
  ];
  window.MLSysFigureLessons=window.MLSysFigureLessons||{};
  window.MLSysFigureLessons['original-prefill']=async(root,{outer,verifiedArtwork})=>{
    if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw new Error('Original prefill artwork and shared player are required.');
    root.classList.add('mlsys-original-prefill');
    const svg=verifiedArtwork.cloneNode(true);svg.removeAttribute('width');svg.removeAttribute('height');
    svg.setAttribute('role','img');svg.setAttribute('aria-label','Prefill and decode diagram with prompt tokens, model passes, and generated tokens. A gap separates solid orange prompt entries from light orange decode entries in the KV cache.');
 // The printed phase captions beneath the cache slots are groups of glyphs in this artwork.
 for (const firstGlyph of svg.querySelectorAll('g > use:first-child[y]')) {
   if (Number(firstGlyph.getAttribute('y')) > 172) firstGlyph.parentElement.setAttribute('data-mlsys-keep', '');
 }
    const originalBox=svg.getAttribute('viewBox');
    // Keep glyph and clip references private to this instance of the original SVG.
    const ids=new Map();svg.querySelectorAll('[id]').forEach((el,i)=>{const old=el.id,id=`${outer.id}-prefill-art-${i}`;ids.set(old,id);el.id=id;});
    svg.querySelectorAll('*').forEach(el=>{for(const attr of [...el.attributes]){let value=attr.value;ids.forEach((id,old)=>{if(value===`#${old}`)value=`#${id}`;else value=value.replaceAll(`url(#${old})`,`url(#${id})`);});if(value!==attr.value)el.setAttributeNS(attr.namespaceURI,attr.name,value);}});
    const paths=[...svg.querySelectorAll('path')];
    const rectangles=paths.filter(p=>p.getAttribute('d')?.includes(' Z M ')&&p.hasAttribute('stroke'));
    const green=paths.filter(p=>p.getAttribute('fill')==='rgb(90.116882%, 99.450684%, 75.567627%)');
    // TikZ draws the solid orange prompt cells first, then the light orange decode cells.
    const cache=rectangles.filter(p=>p.getAttribute('stroke')==='rgb(90.194702%, 47.059631%, 9.020996%)'&&!['none',p.getAttribute('stroke')].includes(p.getAttribute('fill')));
    const shades=cache.map(p=>p.getAttribute('fill'));
    const headers=rectangles.filter(p=>p.getAttribute('fill')==='rgb(39.99939%, 39.99939%, 39.99939%)');
    const passes=rectangles.filter(p=>p.getAttribute('fill')==='rgb(100%, 100%, 100%)');
    const prompt=rectangles.filter(p=>p.getAttribute('fill')==='rgb(87.371826%, 96.705627%, 100%)');
    const grouped=shades[0]!==shades[prompt.length]&&shades.every((shade,i)=>shade===shades[i<prompt.length?0:prompt.length]);
    if(green.length!==6||cache.length!==7||!grouped||headers.length!==3||passes.length!==4||prompt.length!==4)throw new Error('Prefill artwork changed: review the object mapping.');
    const bounds=path=>{const d=path.getAttribute('d').match(/-?\d*\.?\d+(?:e[+-]?\d+)?/gi).map(Number),m=new DOMMatrix(path.getAttribute('transform')||undefined);const pts=[0,2,4,6].map(i=>new DOMPoint(d[i],d[i+1]).matrixTransform(m));return{x:Math.min(...pts.map(p=>p.x)),y:Math.min(...pts.map(p=>p.y)),w:Math.max(...pts.map(p=>p.x))-Math.min(...pts.map(p=>p.x)),h:Math.max(...pts.map(p=>p.y))-Math.min(...pts.map(p=>p.y))};};
    const gb=green.map(bounds),cb=cache.map(bounds),body=passes.map(bounds),ib=prompt.map(bounds);
    // A decode pass is its white box together with the step number above it.
    const hb=headers.map(bounds),pb=body.map((b,i)=>i?{...b,y:hb[i-1].y,h:b.y+b.h-hb[i-1].y}:b);
    const center=b=>({x:b.x+b.w/2,y:b.y+b.h/2});
    // The cache annotations affect the artwork width. Include both panel borders in their respective views.
    const {width,height}=svg.viewBox.baseVal;
    const PREFILL_VIEW=`-1 -1 ${2*center(pb[0]).x+2} ${height+2}`,DECODE_VIEW=`${width+1-303} -1 303 ${height+2}`;
    const layer=make('g',{'data-prefill-overlay':''}),motion=make('g',{'aria-hidden':'true'});svg.append(layer,motion);
    const tokens=['the','mat','mat','today','today','[end]'],retained=['The','cat','sat','on','the','mat','today'];
    const tokenLabels=gb.map((b,i)=>{const g=make('g',{'data-token':tokens[i]});g.append(make('rect',{x:b.x+.5,y:b.y+.5,width:b.w-1,height:b.h-1,fill:'#dcfda6'}));const label=make('text',{x:center(b).x,y:center(b).y,'dominant-baseline':'middle','text-anchor':'middle',fill:'#151515','font-size':8.5,'font-family':'sans-serif'},tokens[i]);g.append(label);layer.append(g);return{g,label};});
    const cacheLabels=cb.map((b,i)=>{const label=make('text',{x:center(b).x,y:center(b).y,'dominant-baseline':'middle','text-anchor':'middle',fill:'#5c2b00','font-size':i===6?6.4:7,'font-weight':'600','font-family':'sans-serif','data-cache-token':retained[i]},retained[i]);layer.append(label);return label;});
    const focus=make('rect',{fill:'none',stroke:'#005f8e','stroke-width':1.9,rx:1,'data-active-pass':'','data-mlsys-focus':''});
    const dMinX=Math.min(...pb.slice(1).map(b=>b.x)),dMinY=Math.min(...pb.slice(1).map(b=>b.y)),dMaxX=Math.max(...pb.slice(1).map(b=>b.x+b.w)),dMaxY=Math.max(...pb.slice(1).map(b=>b.y+b.h));
    const compareDecodeFocus=make('rect',{x:dMinX-1,y:dMinY-1,width:dMaxX-dMinX+2,height:dMaxY-dMinY+2,fill:'none',stroke:'#b45100','stroke-width':2.1,'stroke-dasharray':'4.5 2.2',rx:1});
    layer.append(focus,compareDecodeFocus);
    const viewControl=document.createElement('label');viewControl.className='prefill-view-control';viewControl.textContent='Diagram view ';const view=document.createElement('select');view.setAttribute('aria-label','Diagram view');for(const [v,t]of [['follow','Follow the current phase'],['whole','Whole diagram']]){const o=document.createElement('option');o.value=v;o.textContent=t;view.append(o);}view.value=matchMedia('(max-width: 600px)').matches?'follow':'whole';viewControl.append(view);
    const inset=document.createElement('section');inset.className='prefill-cache-inset';
    const insetTitle=document.createElement('strong');
    const insetCells=document.createElement('div');insetCells.className='prefill-cache-cells';inset.setAttribute('data-mlsys-keep','');
    const insetNodes=retained.map((token,i)=>{const n=document.createElement('span');n.textContent=token;n.style.setProperty('--cache-fill',shades[i]);if(i===prompt.length)n.classList.add('decode-start');insetCells.append(n);return n;});
    const insetOperation=document.createElement('p');inset.append(insetTitle,insetCells,insetOperation);
    const cacheStatus=document.createElement('p');cacheStatus.className='prefill-cache-status';cacheStatus.setAttribute('aria-live','off');
    let current=0,stage;
    function syncFocus(){
      const active=current===15?(view.value==='follow'?pb[1]:pb[0]):current===3?(view.value==='follow'?gb[0]:pb[0]):current>0&&current<15?(current<4?pb[0]:pb[(lesson[current][4]||0)+1]):null;
      const fallback=current===0?{x:ib[0].x,y:ib[0].y,w:ib[3].x+ib[3].w-ib[0].x,h:ib[0].h}:pb[2];
      const box=active||fallback;
      focus.style.visibility='visible';
      focus.setAttribute('stroke',active?'#005f8e':'none');
      for(const [key,value]of Object.entries({x:box.x-1,y:box.y-1,width:box.w+2,height:box.h+2}))focus.setAttribute(key,value);
    }
    function updateView(){inset.hidden=!(view.value==='follow'&&current>=3);if(view.value==='whole')svg.setAttribute('viewBox',originalBox);else svg.setAttribute('viewBox',current<3?PREFILL_VIEW:DECODE_VIEW);syncFocus();}
    view.addEventListener('change',updateView);
    function render(index,context){
      current=index;stage=context.stage;
      if(!stage.contains(svg)){stage.append(svg,inset);}
      if(context.details&&!context.details.contains(cacheStatus)){context.details.append(cacheStatus);}
      const [,,kind,count,k=0]=lesson[index];
      tokenLabels.forEach(({g,label},i)=>{let visible=false;if(i===0)visible=index>=3;else if(i===1)visible=index>=6;else if(i===2)visible=index>=7;else if(i===3)visible=index>=10;else if(i===4)visible=index>=11;else if(i===5)visible=index>=14;label.style.visibility=visible?'visible':'hidden';g.firstChild.setAttribute('fill',visible?'#dcfda6':'#fff');});
      cache.forEach((cell,i)=>{cell.style.fill=i<count?shades[i]:'white';cacheLabels[i].style.visibility=i<count?'visible':'hidden';cacheLabels[i].style.opacity='1';cell.style.strokeWidth=(kind==='read'&&i<count)?'1.8':'.59776';});
      insetTitle.textContent=kind==='release'?'Cache detail: all entries released':'Cache detail: the same retained entries';
      inset.setAttribute('aria-label',kind==='release'?insetTitle.textContent:'Detail of the same retained KV cache');
      insetNodes.forEach((n,i)=>{n.dataset.retained=String(i<count);n.classList.toggle('is-read',kind==='read'&&i<count);n.textContent=i<count?retained[i]:'·';});
      insetOperation.textContent=kind==='release'?'The empty slots are available for another request.':kind==='read'?`Read all ${count} earlier entries into the highlighted pass. These entries remain stored.`:kind==='append'?`Append the consumed input “${retained[count-1]}.” Earlier entries stay unchanged.`:'The newly predicted output is not a cache entry until a later pass consumes it.';
      compareDecodeFocus.style.visibility=index===15?'visible':'hidden';
      cacheStatus.textContent=kind==='release'?'The request has released its cache and now holds zero KV entries.':count?`Retained KV entries (${count}): ${retained.slice(0,count).join(' · ')}. Each labeled cell stands for that token’s keys and values across the model.`:'Retained KV entries: none. Orange outlines mark empty slots. Prompt entries appear in solid orange on the left and decode entries in light orange on the right.';
      root.dataset.prefillState=String(index);root.dataset.cacheCount=String(count);updateView();motion.replaceChildren();
    }
    const trajectory=(from,to,bend=0)=>t=>({x:from.x+(to.x-from.x)*t,y:from.y+(to.y-from.y)*t-bend*4*t*(1-t)});
    function pathsFor(index){const [,,kind,count,k=0]=lesson[index],block=pb[k+1],followDecode=view.value==='follow'&&index>=3;
      if(kind==='prefill')return ib.map(b=>trajectory({x:center(b).x,y:b.y+b.h},{x:center(b).x,y:pb[0].y}));
      if(kind==='write-prompt')return cb.slice(0,4).map(b=>trajectory({x:center(b).x,y:pb[0].y+pb[0].h},{x:center(b).x,y:b.y}));
      if(kind==='first')return[trajectory({x:pb[0].x+pb[0].w,y:center(pb[0]).y},{x:gb[0].x,y:center(gb[0]).y},-3)];
      if(kind==='read')return cb.slice(0,count).map((b,i)=>followDecode?trajectory({x:block.x+block.w*(i+1)/(count+1),y:block.y+block.h+20},{x:block.x+block.w*(i+1)/(count+1),y:block.y+block.h},0):trajectory(center(b),{x:block.x+block.w*(i+1)/(count+1),y:block.y+block.h},12));
      if(kind==='append')return[followDecode?trajectory({x:center(block).x,y:block.y+block.h},{x:center(block).x,y:block.y+block.h+20},0):trajectory({x:center(block).x,y:block.y+block.h},center(cb[count-1]),-8)];
      if(kind==='emit'){const b=body[k+1],side={x:b.x+b.w,y:center(b).y},above=center(gb[k*2+1]),across=(above.x-side.x)/(above.x-side.x+side.y-above.y);return[t=>t<across?{x:side.x+(above.x-side.x)*t/across,y:side.y}:{x:above.x,y:side.y+(above.y-side.y)*(t-across)/(1-across)}];}
      if(kind==='handoff')return[trajectory({x:center(gb[k*2-1]).x,y:gb[k*2-1].y},{x:center(gb[k*2]).x,y:gb[k*2].y},8)];
      return[];
    }
    const controller=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Process 4 prompt tokens in one prefill pass, then decode 3 tokens one by one as the KV cache grows to 7 entries.',viewControls:viewControl,title:'How does a prompt become a growing KV cache?',scope:'One request at batch one in a dense transformer with full attention. Words stand for tokens. Each cache cell represents one token’s keys and values. Attention includes the current input’s newly computed keys and values; arrows emphasize earlier entries. Append marks retention for later passes. Motion is illustrative.',steps:lesson.map(([label,description])=>({label,description})),render,transition:async({to,onFrame,signal})=>{
      const tracks=pathsFor(to);
      if(lesson[to][2]==='release'){
        onFrame(t=>cacheLabels.forEach(el=>el.style.opacity=String(1-t)));
        return;
      }
      if(!tracks.length)return;
      // Show the destination phase while its logical contributions move.
      if(view.value==='follow'&&to>=3){svg.setAttribute('viewBox',DECODE_VIEW);inset.hidden=false;}
      const nextKind=lesson[to][2],targetBlock=to<4?pb[0]:pb[(lesson[to][4]||0)+1];
      focus.style.visibility='visible';for(const [key,value]of Object.entries({x:targetBlock.x-1,y:targetBlock.y-1,width:targetBlock.w+2,height:targetBlock.h+2}))focus.setAttribute(key,value);insetOperation.textContent=nextKind==='read'?'Reading the retained entries into the highlighted pass…':nextKind==='append'?'Saving the consumed input’s keys and values…':insetOperation.textContent;
      if(nextKind==='read')insetNodes.forEach((n,i)=>n.classList.toggle('is-read',i<lesson[to][3]));
      const kind=lesson[to][2],color=['read','append','write-prompt'].includes(kind)?'#d76c00':kind==='prefill'?'#005f8e':'#008f45';
      const circles=tracks.map(()=>{const c=make('circle',{r:2.6,fill:color,stroke:'white','stroke-width':.6});motion.append(c);return c;});
      await onFrame(t=>tracks.forEach((track,i)=>{const p=track(t);circles[i].setAttribute('cx',p.x);circles[i].setAttribute('cy',p.y);}));
      if(signal.aborted)motion.replaceChildren();
    }});
    return controller;
  };
})();
