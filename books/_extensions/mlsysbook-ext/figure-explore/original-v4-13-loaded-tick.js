(() => {
 'use strict';
 const NAME="original-v4-13-loaded-tick", CFG={"question": "Does fitting within a period establish the timing premise?", "intro": "Compare how FIFO memory backlogs stretch the 135 µs unloaded permission tick toward the 250 µs declared WCET and the 400 µs deadline.", "scope": "Canonical loaded-tick FIFO memory-service model inside a 1,000 µs (1 ms) period: isolated sub-costs (40 µs sense allowance + 70 µs constraint evaluation + 25 µs drive-frame write = 135 µs unloaded tick), declared WCET 250 µs, blocking and interference reserve B + I = 90 µs, and full-response deadline 400 µs (leaving 310 µs before B + I). Rows compare 21, 61, and 93 queued memory backlogs across 16 interleaved channels against 4 queued backlogs on 1 channel, stacking FIFO wait and DRAM snapshot read on top of the unloaded 135 µs tick.", "purpose": "Accumulate queued wait before the read and unchanged later computation, then compare the correct threshold.", "steps": [["Unloaded execution", "With no queue, sensing takes 40 µs. Constraint evaluation and drive-frame write take another 95 µs. Their sum is the 135 µs baseline for every comparison."], ["Loaded snapshot is queued", "On the interleaved interface the snapshot must wait for 21 queued backlogs. Constraint evaluation depends on that snapshot."], ["Drain the queue", "The queue has drained. The snapshot can now transfer over the shared interface."], ["Read and retain the snapshot", "The DRAM transfer takes 0.020 µs after the queue drains. The model keeps the original 40 µs of isolated sensing work as a separate cost."], ["Evaluate constraints and finish the frame", "Constraint evaluation and the drive-frame write add the same 95 µs. With 21 backlogs, the modeled tick still fits the declared execution bound."], ["Declared WCET", "With 61 interleaved backlogs, execution finishes just inside the declared 250 µs bound. One more backlog would break that premise."], ["Deadline allocation", "At 93 interleaved backlogs, execution exceeds the declared 250 µs. The response still fits its 400 µs deadline after blocking and interference."], ["One-channel mapping", "Confining traffic to one channel leaves room for only four backlogs under the declared execution bound. The next tick is still far away."]], "guard": "Period pass is not timing-premise pass. Keep FIFO queueing assumptions, sense read, WCET, full response deadline and channel mapping distinct.", "key": "vol4:fig-13-loaded-tick"}, NS='http://www.w3.org/2000/svg';
 const el=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;};
 window.MLSysFigureLessons=window.MLSysFigureLessons||{};
 window.MLSysFigureLessons[NAME]=async(root,context)=>{
  if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
  const art=context.verifiedArtwork.cloneNode(true),vb=art.viewBox.baseVal;
  if (vb.width !== 4017 || vb.height !== 2580) throw Error('Loaded-tick artwork dimensions changed');
  art.classList.add(NAME+'-art');art.setAttribute('role','img');art.setAttribute('aria-label',CFG.question+' Original artwork with synchronized mechanism overlay.');
  const layer=el('svg',{viewBox:'0 0 1000 1000',width:vb.width,height:vb.height,preserveAspectRatio:'none','aria-hidden':'true'});art.append(layer);art.append(el('path',{d:`M${(vb.x+vb.width*.08).toFixed(1)},${(vb.y+vb.height*.08).toFixed(1)}h${(vb.width*.84).toFixed(1)}v${(vb.height*.84).toFixed(1)}h-${(vb.width*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''}));
  const scene=el('svg',{viewBox:'0 0 680 235',role:'img','aria-label':'Synchronized mechanism assembly',class:NAME+'-scene'});const proof=document.createElement('p');proof.className=NAME+'-proof';
  let mounted=false,current=0,stageNode;
  // Repaint the exact paused frame after a width/context change, never on scroll.
  let lastFrame=null, resizeFrame=0, resizeGeometry='';
  const resizeObserver=new ResizeObserver(()=>{
   cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{
    if(!stageNode||!lastFrame||!root.isConnected)return;
    const geometry=[root.clientWidth,stageNode.clientWidth,art.getBoundingClientRect().width,!!root.closest('dialog')].join(':');
    if(geometry===resizeGeometry)return;resizeGeometry=geometry;draw(...lastFrame);
   });
  });resizeObserver.observe(root);
  const D={
  "rows": [
    {
      "label": "unloaded",
      "wait": 0,
      "read": 40.0,
      "compute": 95.0
    },
    {
      "label": "sense allowance",
      "wait": 39.46744117647059,
      "read": 40.020078431372546,
      "compute": 95.0
    },
    {
      "label": "declared WCET",
      "wait": 114.64351960784313,
      "read": 40.020078431372546,
      "compute": 95.0
    },
    {
      "label": "deadline allocation",
      "wait": 174.78438235294115,
      "read": 40.020078431372546,
      "compute": 95.0
    },
    {
      "label": "one channel",
      "wait": 113.53172549019607,
      "read": 40.321254901960785,
      "compute": 95.0
    }
  ],
  "wcet_us": 250.0,
  "deadline_us": 400.0,
  "reserve_us": 90.0,
  "period_us": 1000.0
};
  function draw(from,to,p){
   lastFrame=[from,to,p];
   layer.replaceChildren();root.dataset.animationProgress=String(p);
   const row=to===0?0:to<=4?1:to-3,r=D.rows[row],end=r.wait+r.read+r.compute;
   // Normalize the printed axis ticks and bar centers to the overlay viewBox.
   const x0 = 1000 * 530 / vb.width;
   const scale = 1000 * (3865 - 530) / (vb.width * D.period_us);
   const centers = [791, 1109, 1427, 1745, 2062].map(c => 1000 * c / vb.height);
   const y = centers[row];
   const isolatedSense=D.rows[0].read;
   const transfer=r.read-isolatedSense;
   const stops=[0,r.wait,r.wait+r.read,end],target=to>=1&&to<=4?stops[to-1]:end,start=from===to?target:from>=1&&from<=4&&to<=4?stops[from-1]:0,t=start+(target-start)*p;
   const cursorX=x0+scale*t, cursorTop=80, strokeWidth=2;
   const cursor=el('line',{x1:cursorX,x2:cursorX,y1:cursorTop,y2:1000*2253/vb.height,stroke:'#B87333','stroke-width':strokeWidth,'stroke-dasharray':'6 5','data-motion-object':'true'});
   layer.append(cursor);
   // Keep the cursor clear of the second row's end label beside the WCET line.
   const senseRow=D.rows[1], senseEnd=senseRow.wait+senseRow.read+senseRow.compute;
   if(t>senseEnd && cursorX<=x0+scale*D.wcet_us+strokeWidth){
    const halfGap=(centers[1]-centers[0])/4;
    const lower=cursor.cloneNode(false);
    cursor.setAttribute('y2',centers[1]-halfGap);
    lower.setAttribute('y1',centers[1]+halfGap);
    lower.setAttribute('stroke-dashoffset',centers[1]+halfGap-cursorTop);
    layer.append(lower);
   }
   layer.append(el('line',{x1:x0,x2:x0+scale*Math.min(t,r.wait),y1:y,y2:y,stroke:'#007A87','stroke-width':17,'stroke-opacity':.45,'data-motion-object':'true'}));if(t>r.wait)layer.append(el('line',{x1:x0+scale*r.wait,x2:x0+scale*Math.min(t,r.wait+r.read),y1:y,y2:y,stroke:'#007A87','stroke-width':17,'data-motion-object':'true'}));if(t>r.wait+r.read)layer.append(el('line',{x1:x0+scale*(r.wait+r.read),x2:x0+scale*t,y1:y,y2:y,stroke:'#B87333','stroke-width':17,'stroke-opacity':.65,'data-motion-object':'true'}));proof.textContent=`${r.label}: cursor ${t.toFixed(3)} µs into this row (${t<r.wait?'queued wait':t<r.wait+r.read?'sensing and transfer':t<end?'later computation':'complete'}). Full-row modeled summary: queue ${r.wait.toFixed(3)} µs + transfer ${transfer.toFixed(3)} µs + isolated sensing ${isolatedSense.toFixed(0)} µs + later work ${r.compute.toFixed(0)} µs = ${end.toFixed(3)} µs. Declared WCET ${end<=D.wcet_us?'holds':'is exceeded'}; deadline including B + I ${end+D.reserve_us<=D.deadline_us?'holds':'is exceeded'}; period ${end<D.period_us?'holds':'is exceeded'}. Period pass alone does not establish the timing premise.`;root.dataset.row=String(row);root.dataset.tickEndUs=String(end);root.dataset.wcetPass=String(end<=D.wcet_us);
   scene.replaceChildren();scene.append(el('text',{x:12,y:18,'font-size':13,fill:'#1A202C'},'One permission tick: memory service precedes the unchanged work'));const labels=['queued tile / camera / telemetry','transfer + isolated sensing','constraints → drive-frame write'];const boundaries=[0,r.wait,r.wait+r.read,end];for(let j=0;j<3;j++){const xx=12+j*222,done=t>=boundaries[j+1],active=t>=boundaries[j]&&t<boundaries[j+1];scene.append(el('rect',{x:xx,y:40,width:208,height:100,fill:done?'#E8F0EC':active?'#E3F3F5':'#F8FAFC',stroke:active?'#007A87':'#4A5568','stroke-width':active?2.5:1}),el('text',{x:xx+8,y:59,'font-size':12,fill:'#1A202C'},labels[j]),el('text',{x:xx+8,y:86,'font-size':12.5,fill:'#1A202C'},j===0?`FIFO wait ${r.wait.toFixed(3)} µs`:j===1?`${isolatedSense.toFixed(0)} µs sense + ${transfer.toFixed(3)} µs DRAM`:`later work ${r.compute.toFixed(0)} µs`),el('text',{x:xx+8,y:112,'font-size':13,'font-weight':active?'700':'400',fill:done?'#1A4D3E':active?'#007A87':'#4A5568'},done?'complete':active?'owns service now':'blocked by predecessor'));if(active)scene.append(el('rect',{x:xx+8,y:121,width:190*Math.min(1,(t-boundaries[j])/Math.max(.0001,boundaries[j+1]-boundaries[j])),height:6,fill:'#007A87','data-motion-object':'true'}));}scene.append(el('text',{x:12,y:163,'font-size':12.5,fill:'#1A202C'},`cursor ${t.toFixed(3)} µs / modeled row ${end.toFixed(3)} µs; all thresholds above retain their original meaning`));
   scene.append(el('line',{x1:20,x2:650,y1:205,y2:205,stroke:'#94A3B8','stroke-width':2}));for(let j=0;j<3;j++){if(r.wait>0&&t<r.wait*(j+1)/3)scene.append(el('rect',{x:20+j*45,y:190,width:38,height:28,fill:'#E3F3F5',stroke:'#007A87','data-queued-object':j}),el('text',{x:24+j*45,y:208,'font-size':11.5,fill:'#1A202C'},['tile','cam','log'][j]));}let sx=t<r.wait?185:t<r.wait+r.read?185+130*(t-r.wait)/r.read:315;scene.append(el('rect',{x:sx,y:190,width:78,height:28,fill:'#E3F3F5',stroke:'#007A87','stroke-width':t>=r.wait&&t<=r.wait+r.read+.001?2.5:1,'data-motion-object':'true'}),el('text',{x:sx+5,y:208,'font-size':11.5,fill:'#1A202C'},t<r.wait?'snapshot Q':'snapshot'));if(t>=r.wait+r.read)scene.append(el('rect',{x:535+60*Math.min(1,(t-r.wait-r.read)/r.compute),y:190,width:80,height:28,fill:'#F7EDE3',stroke:'#B87333','data-motion-object':'true'}),el('text',{x:539+60*Math.min(1,(t-r.wait-r.read)/r.compute),y:208,'font-size':11.5,fill:'#1A202C'},t<end?'frame pending':'drive frame'));
   if(root.clientWidth<500){scene.setAttribute('viewBox','0 0 320 335');scene.replaceChildren();scene.append(el('text',{x:8,y:18,'font-size':13,fill:'#1A202C'},'FIFO → snapshot → constraints / frame'));for(let j=0;j<3;j++){const yy=38+j*57,done=t>=boundaries[j+1],active=t>=boundaries[j]&&t<boundaries[j+1];scene.append(el('rect',{x:8,y:yy,width:304,height:49,fill:done?'#E8F0EC':active?'#E3F3F5':'#F8FAFC',stroke:'#4A5568'}),el('text',{x:16,y:yy+18,'font-size':12,fill:'#1A202C'},['queued tile / camera / telemetry','transfer + isolated sensing','constraints → drive-frame write'][j]),el('text',{x:16,y:yy+36,'font-size':12,fill:'#1A202C'},(done?'complete':active?'active':'blocked')+' · '+[r.wait.toFixed(3)+' µs',`${isolatedSense.toFixed(0)} µs sense + ${transfer.toFixed(3)} µs DRAM`,r.compute.toFixed(0)+' µs'][j]));}scene.append(el('text',{x:8,y:228,'font-size':12,fill:'#1A202C'},`cursor ${t.toFixed(3)} / ${end.toFixed(3)} µs`));scene.append(el('line',{x1:8,x2:208,y1:261,y2:261,stroke:'#94A3B8'}),el('line',{x1:175,x2:175,y1:261,y2:299,stroke:'#94A3B8'}),el('line',{x1:175,x2:307,y1:299,y2:299,stroke:'#94A3B8'}));for(let j=0;j<3;j++)if(r.wait>0&&t<r.wait*(j+1)/3)scene.append(el('rect',{x:8+j*41,y:247,width:37,height:28,fill:'#E3F3F5',stroke:'#007A87'}),el('text',{x:11+j*41,y:265,'font-size':10,fill:'#1A202C'},['tile','cam','log'][j]));const sy=t<r.wait?247:t<r.wait+r.read?247+38*(t-r.wait)/r.read:285;scene.append(el('rect',{x:140,y:sy,width:70,height:28,fill:'#E3F3F5',stroke:'#007A87','data-motion-object':'true'}),el('text',{x:144,y:sy+18,'font-size':11,fill:'#1A202C'},'snapshot'),el('text',{x:130,y:329,'font-size':10,fill:'#1A202C'},'permission core'));if(t>=r.wait+r.read)scene.append(el('rect',{x:237,y:285,width:75,height:28,fill:'#F7EDE3',stroke:'#B87333','data-motion-object':'true'}),el('text',{x:241,y:303,'font-size':10,fill:'#1A202C'},t<end?'frame pending':'drive frame'));}else scene.setAttribute('viewBox','0 0 680 235');
   if(stageNode)stageNode.scrollLeft=stageNode.clientWidth>=520?0:Math.max(0,art.getBoundingClientRect().width*((x0+scale*t)/1000)-stageNode.clientWidth/2);
  }
  const steps=CFG.steps.map(([label,description])=>({label,description}));
  const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:CFG.question,intro:CFG.intro,scope:CFG.scope,steps,
   render(index,{stage,details}){current=index;root.dataset.step=String(index);if(!mounted){const artScroll=document.createElement('div');artScroll.className=NAME+'-art-scroll';stageNode=artScroll;stage.tabIndex=0;stage.setAttribute('aria-label','Original diagram; scroll horizontally or use Expand for dense artwork');stage.classList.add(NAME+'-stage');artScroll.append(art);stage.append(artScroll,scene);details.append(proof);mounted=true;}draw(index,index,1);root.dataset.originalState=JSON.stringify({index,kind:CFG.key});},
   transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>draw(from,to,p));}
  });return{pause:()=>player.pause(),destroy:()=>{resizeObserver.disconnect();cancelAnimationFrame(resizeFrame);player.destroy();}};
 };
})();
