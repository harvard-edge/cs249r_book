(() => {
 'use strict';
 const NAME="original-v4-13-loaded-tick", CFG={"question": "Does fitting within a period establish the timing premise?", "intro": "Compare how FIFO memory backlogs stretch the 135 µs unloaded permission tick toward the 250 µs declared WCET and the 400 µs deadline.", "scope": "Canonical loaded-tick FIFO memory-service model inside a 1,000 µs (1 ms) period: isolated sub-costs (40 µs sense allowance + 70 µs constraint evaluation + 25 µs drive-frame write = 135 µs unloaded tick), declared WCET 250 µs, blocking and interference reserve B + I = 90 µs, and full-response deadline 400 µs (leaving 310 µs before B + I). Rows compare 21, 61, and 93 queued memory backlogs across 16 interleaved channels against 4 queued backlogs on 1 channel, stacking FIFO wait and DRAM snapshot read on top of the unloaded 135 µs tick.", "purpose": "Accumulate queued wait before the read and unchanged later computation, then compare the correct threshold.", "steps": [["Unloaded execution", "With no queue, sensing takes 40 µs. Constraint evaluation and drive-frame write take another 95 µs. Their sum is the 135 µs baseline for every comparison."], ["Loaded snapshot is queued", "On the interleaved interface the snapshot must wait for 21 queued backlogs. Constraint evaluation depends on that snapshot."], ["Drain the queue", "The queue has drained. The snapshot can now transfer over the shared interface."], ["Read and retain the snapshot", "The DRAM transfer takes 0.020 µs after the queue drains. The model keeps the original 40 µs of isolated sensing work as a separate cost."], ["Evaluate constraints and finish the frame", "Constraint evaluation and the drive-frame write add the same 95 µs. The count of 21 is the largest that keeps the added DRAM wait and transfer within the 40 µs sense allowance. The tick also fits the declared 250 µs bound."], ["Declared WCET", "With 61 interleaved backlogs, execution finishes just inside the declared 250 µs bound. One more backlog would break that premise."], ["Deadline allocation", "At 93 interleaved backlogs, execution exceeds the declared 250 µs. The response still fits its 400 µs deadline after blocking and interference."], ["One-channel mapping", "With all traffic on one channel, each backlog takes longer, so only four fit within the declared 250 µs bound. Every row still ends well inside the 1 ms period. The declared bound, not the period, is therefore the test the placement must pass."]], "guard": "Period pass is not timing-premise pass. Keep FIFO queueing assumptions, sense read, WCET, full response deadline and channel mapping distinct.", "key": "vol4:fig-13-loaded-tick"}, NS='http://www.w3.org/2000/svg';
 const el=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;};
 window.MLSysFigureLessons=window.MLSysFigureLessons||{};
 window.MLSysFigureLessons[NAME]=async(root,context)=>{
  if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
  const art=context.verifiedArtwork.cloneNode(true),vb=art.viewBox.baseVal;
  if (vb.width !== 4017 || vb.height !== 2580) throw Error('Loaded-tick artwork dimensions changed');
  art.classList.add(NAME+'-art');art.setAttribute('role','img');art.setAttribute('aria-label',CFG.question+' Original artwork with synchronized mechanism overlay.');
  const motionLayer=(width,height)=>el('svg',{viewBox:'0 0 1000 1000',width,height,preserveAspectRatio:'none','aria-hidden':'true'});
  const desktopLayer=motionLayer(vb.width,vb.height);
  art.append(desktopLayer);art.append(el('path',{d:`M${(vb.x+vb.width*.08).toFixed(1)},${(vb.y+vb.height*.08).toFixed(1)}h${(vb.width*.84).toFixed(1)}v${(vb.height*.84).toFixed(1)}h-${(vb.width*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''}));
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
  // The PNG has baked-in type. Reflow only the phone plot on the stage boxes' 320-unit grid.
  function phoneChart(){
   const width=320,height=340,left=86,right=302,top=62,bottom=226;
   const x=us=>left+(right-left)*us/D.period_us;
   const centers=D.rows.map((_,i)=>80+34*i);
   const svg=el('svg',{viewBox:`0 0 ${width} ${height}`,class:NAME+'-art',role:'img',
    'aria-label':art.getAttribute('aria-label'),'font-size':12,fill:'#1A202C','data-mlsys-keep':''});
   const blue='#006395',red='#CB202D',ink='#333333';
   const hatch=el('pattern',{id:root.id+'-wait',width:5,height:5,patternUnits:'userSpaceOnUse'});
   hatch.append(el('rect',{width:5,height:5,fill:'#D1E6F3'}),el('path',{d:'M0 5L5 0',stroke:blue}));
   const fills=[`url(#${hatch.id})`,blue,'#FCE4CC'],edges=[blue,blue,'#E67817'];
   const label=(x,y,text,anchor='start',fill=ink)=>svg.append(el('text',{x,y,'text-anchor':anchor,fill},text));
   const bar=(x,y,width,height,j)=>svg.append(el('rect',{x,y:y-height/2,width,height,fill:fills[j],stroke:edges[j]}));
   const guide=(pos,stroke,dash)=>svg.append(el('line',{x1:pos,x2:pos,y1:top,y2:bottom,stroke,'stroke-dasharray':dash}));
   svg.append(hatch,el('rect',{width,height,fill:'white'}));
   const ceiling=D.deadline_us-D.reserve_us,band=x(ceiling+D.reserve_us/2);
   svg.append(el('rect',{x:x(ceiling),y:top,width:x(D.deadline_us)-x(ceiling),height:bottom-top,fill:'#FAEAEC'}));
   for(let i=0;i<=5;i++){
    const us=i*D.period_us/5,pos=x(us);
    if(i>0&&i<5)guide(pos,'#EAEAEA','3 2');
    svg.append(el('line',{x1:pos,x2:pos,y1:bottom,y2:bottom+4,stroke:ink}));
    label(pos,bottom+17,String(us),'middle');
   }
   label((left+right)/2,bottom+35,'Time within one 1 ms tick (µs)','middle');
   guide(x(D.rows[0].read),blue,'2 2');
   guide(x(D.wcet_us),ink,'5 3');
   guide(x(D.deadline_us),red,'none');
   guide(right,'#999','4 3');
   svg.append(el('path',{d:`M${left} ${top}V${bottom}H${right}`,stroke:ink,fill:'none','data-mlsys-focus':''}));
   // Lead the reserve label through the gap between the WCET and deadline labels.
   label(band,16,'blocking + interference','middle',red);
   svg.append(el('path',{d:`M${band} 21V${top}`,stroke:red}));
   label(x(D.rows[0].read),39,'sense','end',blue);
   label(x(D.rows[0].read),54,'allowance','end',blue);
   label(band-7,39,'declared','end');
   label(band-7,54,'WCET','end');
   label(x(D.deadline_us)+3,54,'deadline','start',red);
   label(right,54,'next tick','end');
   const names=['unloaded','21 backlogs','61 backlogs','93 backlogs','4 backlogs,'];
   D.rows.forEach(({wait,read,compute},i)=>{
    const y=centers[i],end=wait+read+compute;
    label(left-7,y+(i===4?-3:4),names[i],'end');
    if(i===4)label(left-7,y+11,'one channel','end');
    if(wait)bar(left,y,x(wait)-left,18,0);
    bar(x(wait),y,x(wait+read)-x(wait),18,1);
    bar(x(wait+read),y,x(end)-x(wait+read),18,2);
    // All bars and the moving cursor end before the deadline. Keep values clear of both.
    const valueX=x(D.deadline_us)+5;
    svg.append(el('rect',{x:valueX,y:y-8,width:48,height:16,fill:'white'}));
    label(valueX,y+4,`${end.toFixed(0)} µs`);
   });
   ['wait for queued backlogs','unloaded sense + snapshot read','constraints + drive-frame write'].forEach((text,i)=>{
    const y=280+22*i;
    bar(12,y,24,10,i);
    label(44,y+4,text);
   });
   const layer=motionLayer(width,height);
   svg.append(layer);
   return {svg,layer,left,right,top:centers[0]-9,bottom,centers,width,height};
  }
  const desktop={svg:art,layer:desktopLayer,left:530,right:3865,top:699,bottom:2253,
   centers:[791,1109,1427,1745,2062],width:vb.width,height:vb.height};
  let mobile;
  function drawQueue(phone,wait,t,row){
   if(t>=wait)return;
   const boxes=phone?[[8,24],[35,44],[82,54]]:[[20,32],[56,54],[114,65]];
   const top=phone?247:190;
   if(row===1)scene.append(el('text',{x:(boxes[0][0]+boxes[2][0]+boxes[2][1])/2,y:top-(phone?4:7),'text-anchor':'middle','font-size':phone?10:11.5,fill:'#1A202C'},'21 backlogs'));
   boxes.forEach(([x,width],j)=>{
    if(t>=wait*(j+1)/3)return;
    scene.append(el('rect',{x,y:top,width,height:28,fill:'#E3F3F5',stroke:'#007A87','data-queued-object':j}),
     el('text',{x:x+width/2,y:top+18,'text-anchor':'middle','font-size':phone?10:11.5,fill:'#1A202C'},['tile','camera','telemetry'][j]));
   });
  }
  function draw(from,to,p){
   lastFrame=[from,to,p];
   const phone=root.clientWidth<500;
   if(phone&&!mobile)mobile=phoneChart();
   const plot=phone?mobile:desktop,{svg,layer}=plot;
   if(stageNode.firstChild!==svg)stageNode.replaceChildren(svg);
   layer.replaceChildren();root.dataset.animationProgress=String(p);
   const row=to===0?0:to<=4?1:to-3,r=D.rows[row],end=r.wait+r.read+r.compute;
   // Normalize each plot's axis and bar centers to the same motion overlay.
   const x0 = 1000 * plot.left / plot.width;
   const scale = 1000 * (plot.right - plot.left) / (plot.width * D.period_us);
   const centers = plot.centers.map(c => 1000 * c / plot.height);
   const y = centers[row];
   const isolatedSense=D.rows[0].read;
   const transfer=r.read-isolatedSense;
   const stops=[0,r.wait,r.wait+r.read,end],target=to>=1&&to<=4?stops[to-1]:end,start=from===to?target:from>=1&&from<=4&&to<=4?stops[from-1]:0,t=start+(target-start)*p;
   const cursorX=x0+scale*t, cursorTop=1000*plot.top/plot.height, strokeWidth=phone?4:2;
   const cursor=el('line',{x1:cursorX,x2:cursorX,y1:cursorTop,y2:1000*plot.bottom/plot.height,stroke:'#B87333','stroke-width':strokeWidth,'stroke-dasharray':'6 5','data-motion-object':'true'});
   layer.append(cursor);
   // Skip the printed end labels where the cursor crosses them (source pixel spans).
   const labelSpans=phone?[]:[[1008,1223],[1140,1364],[1394,1613],[1594,1813],[1394,1613]];
   const halfGap=(centers[1]-centers[0])/4;
   let segment=cursor;
   labelSpans.forEach(([left,right],i)=>{
    if(cursorX<1000*left/vb.width-strokeWidth || cursorX>1000*right/vb.width+strokeWidth)return;
    const lower=segment.cloneNode(false);
    segment.setAttribute('y2',centers[i]-halfGap);
    lower.setAttribute('y1',centers[i]+halfGap);
    lower.setAttribute('stroke-dashoffset',centers[i]+halfGap-cursorTop);
    layer.append(lower);
    segment=lower;
   });
   layer.append(el('line',{x1:x0,x2:x0+scale*Math.min(t,r.wait),y1:y,y2:y,stroke:'#007A87','stroke-width':17,'stroke-opacity':.45,'data-motion-object':'true'}));if(t>r.wait)layer.append(el('line',{x1:x0+scale*r.wait,x2:x0+scale*Math.min(t,r.wait+r.read),y1:y,y2:y,stroke:'#007A87','stroke-width':17,'data-motion-object':'true'}));if(t>r.wait+r.read)layer.append(el('line',{x1:x0+scale*(r.wait+r.read),x2:x0+scale*t,y1:y,y2:y,stroke:'#B87333','stroke-width':17,'stroke-opacity':.65,'data-motion-object':'true'}));proof.textContent=`${r.label}. Elapsed: ${t.toFixed(3)} µs of a ${end.toFixed(3)} µs tick (${t<r.wait?'queued wait':t<r.wait+r.read?'sensing and transfer':t<end?'later computation':'complete'}). Full-row modeled summary: queue ${r.wait.toFixed(3)} µs + transfer ${transfer.toFixed(3)} µs + isolated sensing ${isolatedSense.toFixed(0)} µs + later work ${r.compute.toFixed(0)} µs = ${end.toFixed(3)} µs. Declared WCET ${end<=D.wcet_us?'holds':'is exceeded'}; deadline including B + I ${end+D.reserve_us<=D.deadline_us?'holds':'is exceeded'}; period ${end<D.period_us?'holds':'is exceeded'}. Period pass alone does not establish the timing premise.`;root.dataset.row=String(row);root.dataset.tickEndUs=String(end);root.dataset.wcetPass=String(end<=D.wcet_us);
   scene.replaceChildren();scene.append(el('text',{x:12,y:18,'font-size':13,fill:'#1A202C'},'One permission tick: memory service precedes the unchanged work'));const labels=['queued tile / camera / telemetry','transfer + isolated sensing','constraints → drive-frame write'];const boundaries=[0,r.wait,r.wait+r.read,end];for(let j=0;j<3;j++){const xx=12+j*222,done=t>=boundaries[j+1],active=t>=boundaries[j]&&t<boundaries[j+1];scene.append(el('rect',{x:xx,y:40,width:208,height:100,fill:done?'#E8F0EC':active?'#E3F3F5':'#F8FAFC',stroke:active?'#007A87':'#4A5568','stroke-width':active?2.5:1}),el('text',{x:xx+8,y:59,'font-size':12,fill:'#1A202C'},labels[j]),el('text',{x:xx+8,y:86,'font-size':12.5,fill:'#1A202C'},j===0?`FIFO wait ${r.wait.toFixed(3)} µs`:j===1?`${isolatedSense.toFixed(0)} µs sense + ${transfer.toFixed(3)} µs DRAM`:`later work ${r.compute.toFixed(0)} µs`),el('text',{x:xx+8,y:112,'font-size':13,'font-weight':active?'700':'400',fill:done?'#1A4D3E':active?'#007A87':'#4A5568'},done?'complete':active?'in progress':'blocked by predecessor'));if(active)scene.append(el('rect',{x:xx+8,y:121,width:190*Math.min(1,(t-boundaries[j])/Math.max(.0001,boundaries[j+1]-boundaries[j])),height:6,fill:'#007A87','data-motion-object':'true'}));}scene.append(el('text',{x:12,y:163,'font-size':12.5,fill:'#1A202C'},`Elapsed: ${t.toFixed(3)} µs of a ${end.toFixed(3)} µs tick`));
   scene.append(el('line',{x1:20,x2:650,y1:205,y2:205,stroke:'#94A3B8','stroke-width':2}));
   drawQueue(false,r.wait,t,row);
   let sx=t<r.wait?185:t<r.wait+r.read?185+130*(t-r.wait)/r.read:315;scene.append(el('rect',{x:sx,y:190,width:t<r.wait?120:78,height:28,fill:'#E3F3F5',stroke:'#007A87','stroke-width':t>=r.wait&&t<=r.wait+r.read+.001?2.5:1,'data-motion-object':'true'}),el('text',{x:sx+5,y:208,'font-size':11.5,fill:'#1A202C'},t<r.wait?'queued snapshot':'snapshot'));if(t>=r.wait+r.read)scene.append(el('rect',{x:535+60*Math.min(1,(t-r.wait-r.read)/r.compute),y:190,width:80,height:28,fill:'#F7EDE3',stroke:'#B87333','data-motion-object':'true'}),el('text',{x:539+60*Math.min(1,(t-r.wait-r.read)/r.compute),y:208,'font-size':11.5,fill:'#1A202C'},t<end?'frame pending':'drive frame'));
   if(phone){scene.setAttribute('viewBox','0 0 320 335');scene.replaceChildren();scene.append(el('text',{x:8,y:18,'font-size':13,fill:'#1A202C'},'FIFO → snapshot → constraints / frame'));for(let j=0;j<3;j++){const yy=38+j*57,done=t>=boundaries[j+1],active=t>=boundaries[j]&&t<boundaries[j+1];scene.append(el('rect',{x:8,y:yy,width:304,height:49,fill:done?'#E8F0EC':active?'#E3F3F5':'#F8FAFC',stroke:'#4A5568'}),el('text',{x:16,y:yy+18,'font-size':12,fill:'#1A202C'},['queued tile / camera / telemetry','transfer + isolated sensing','constraints → drive-frame write'][j]),el('text',{x:16,y:yy+36,'font-size':12,fill:'#1A202C'},(done?'complete':active?'active':'blocked')+' · '+[r.wait.toFixed(3)+' µs',`${isolatedSense.toFixed(0)} µs sense + ${transfer.toFixed(3)} µs DRAM`,r.compute.toFixed(0)+' µs'][j]));}scene.append(el('text',{x:8,y:228,'font-size':12,fill:'#1A202C'},`Elapsed: ${t.toFixed(3)} of ${end.toFixed(3)} µs`));scene.append(el('line',{x1:8,x2:208,y1:261,y2:261,stroke:'#94A3B8'}),el('line',{x1:175,x2:175,y1:261,y2:299,stroke:'#94A3B8'}),el('line',{x1:175,x2:307,y1:299,y2:299,stroke:'#94A3B8'}));
    drawQueue(true,r.wait,t,row);
    const sy=t<r.wait?247:t<r.wait+r.read?247+38*(t-r.wait)/r.read:285;scene.append(el('rect',{x:140,y:sy,width:t<r.wait?108:70,height:28,fill:'#E3F3F5',stroke:'#007A87','data-motion-object':'true'}),el('text',{x:144,y:sy+18,'font-size':11,fill:'#1A202C'},t<r.wait?'queued snapshot':'snapshot'),el('text',{x:130,y:329,'font-size':10,fill:'#1A202C'},'permission core'));if(t>=r.wait+r.read)scene.append(el('rect',{x:237,y:285,width:75,height:28,fill:'#F7EDE3',stroke:'#B87333','data-motion-object':'true'}),el('text',{x:241,y:303,'font-size':10,fill:'#1A202C'},t<end?'frame pending':'drive frame'));}else scene.setAttribute('viewBox','0 0 680 235');
  }
  const steps=CFG.steps.map(([label,description])=>({label,description}));
  const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:CFG.question,intro:CFG.intro,scope:CFG.scope,steps,
   render(index,{stage,details}){current=index;root.dataset.step=String(index);if(!mounted){const artScroll=document.createElement('div');artScroll.className=NAME+'-art-scroll';stageNode=artScroll;stage.tabIndex=0;stage.setAttribute('aria-label','Original diagram. Use Expand for dense artwork.');stage.classList.add(NAME+'-stage');artScroll.append(art);stage.append(artScroll,scene);details.append(proof);mounted=true;}draw(index,index,1);root.dataset.originalState=JSON.stringify({index,kind:CFG.key});},
   transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>draw(from,to,p));}
  });return{pause:()=>player.pause(),destroy:()=>{resizeObserver.disconnect();cancelAnimationFrame(resizeFrame);player.destroy();}};
 };
})();
