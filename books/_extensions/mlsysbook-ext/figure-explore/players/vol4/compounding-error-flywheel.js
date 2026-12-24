(() => {
 'use strict';
 const NAME="original-v4-05-compounding-error-flywheel", CFG={"question": "Which takeover data can become expert labels?", "intro": "Trace how one takeover divides into relabel-eligible drift states, excluded transitions, and stabilized expert recovery labels. A 5 s lookback preserves the states before takeover.", "scope": "Closed-loop covariate shift and human-gated intervention curation. Panel (a) contrasts the quadratic behavioral-cloning bound O(S²ε) with the recoverable aggregation bound O(uSε_N) (illustrated in the text over a 5 s, 500-step horizon at 100 Hz). Panel (b) shows four intervals (drift, blend, re-orient, stabilized). The 5 s lookback ends at takeover.", "purpose": "Separate observations useful for relabeling from commands that must remain masked around takeover.", "steps": [["Learner controls plant", "Follow the state arrow back to the policy. An error can put the next decision outside the demonstrated states. The cost bounds inside the loop show why expert labels on those states can help when recovery cost stays bounded."], ["Drift before takeover", "In panel (b), a 5 s lookback buffer ending at t_takeover reaches back past t_div to capture off-nominal drift states for expert relabeling, while the learner's commands during that interval are masked."], ["Blend and reorientation", "Between takeover and stabilization, the enforcer's blend and the operator's reorientation produce transient states and commands. Both are retained for diagnosis but excluded from expert imitation targets."], ["Stabilized expert recovery", "From t_stabilize to t_rec, the supervisor smoothly reduces tracking error to zero; after review, the paired states and expert commands in this interval can enter the training set."]], "guard": "Mask commands from drift through blend and reorientation. Relabel-eligible states are not expert actions. Curve shape does not quantify a learning guarantee.", "key": "vol4:fig-05-compounding-error-flywheel"}, NS='http://www.w3.org/2000/svg';
 const el=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;};
 const takeaway='Only this interval supplies expert labels directly. Drift states still require expert relabeling, and the blend and reorientation intervals supply no imitation targets.';
 CFG.steps[3][1]+=' '+takeaway;
 const timeSymbol=/\bt_(takeover|div|stabilize|rec)\b/g;
 const spokenTime={takeover:'takeover',div:'divergence',stabilize:'stabilization',rec:'recovery'};
 function showTimes(node,text){
  const parts=text.split(timeSymbol);
  node.replaceChildren(parts[0]);
  for(let i=1;i<parts.length;i+=2){
   const sub=document.createElement('sub');
   sub.textContent=parts[i];
   node.append('t',sub,parts[i+1]);
  }
 }
 window.MLSysFigureLessons=window.MLSysFigureLessons||{};
 window.MLSysFigureLessons[NAME]=async(root,context)=>{
  if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
  const art=context.verifiedArtwork.cloneNode(true),vb=art.viewBox.baseVal;
  if(!vb.width||!vb.height)throw Error('Original geometry missing');
  art.classList.add(NAME+'-art');art.setAttribute('role','img');art.setAttribute('aria-label',CFG.question+' Original artwork with synchronized mechanism overlay.');
  const layer=el('svg',{viewBox:'0 0 680 262',width:vb.width,height:vb.height,preserveAspectRatio:'none','aria-hidden':'true'});
  const focus=el('path',{fill:'none',stroke:'none','data-mlsys-focus':''});
  art.append(layer,focus);
  const fullWidth=vb.width;
  function framePanel(step){
   // Split at x = 270, between the action label and the tracking-error axis.
   const phone=root.clientWidth<500;
   const left=phone&&step!==0?270:0;
   const width=phone&&step===0?270:fullWidth-left;
   vb.x=left;
   vb.width=width;
   art.setAttribute('width',width);
   focus.setAttribute('d',`M${(left+width*.08).toFixed(1)},${(vb.y+vb.height*.08).toFixed(1)}h${(width*.84).toFixed(1)}v${(vb.height*.84).toFixed(1)}h-${(width*.84).toFixed(1)}z`);
  }
  const scene=el('svg',{viewBox:'0 0 680 185',role:'img','aria-label':'Synchronized mechanism assembly',class:NAME+'-scene'});const proof=document.createElement('p');proof.className=NAME+'-proof';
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
  
  function draw(from,to,p){
   lastFrame=[from,to,p];
   layer.replaceChildren();root.dataset.animationProgress=String(p);
   const phase=p<1?from:to;const hasRecord=j=>phase>=1&&(j===0||(phase>=2&&j<3)||phase===3);const times=[296,430,550,630],x=times[from]+(times[to]-times[from])*p;
   if(phase===0)layer.append(el('rect',{x:6,y:28,width:254,height:218,rx:4,fill:'#007A87','fill-opacity':.06,stroke:'#007A87','stroke-width':2,'stroke-dasharray':'6 4'}));
   // Leave the event labels below the axis clear before the interval row.
   if(phase>0)layer.append(el('path',{d:`M${x} 58V150 M${x} 176V240`,stroke:'#007A87','stroke-width':2,'stroke-dasharray':'5 4','data-motion-object':'true'}));
   const maskedWidth=Math.min(x,550)-350;
   if(maskedWidth>0)layer.append(el('rect',{x:350,y:222,width:maskedWidth,height:18,fill:'#A51C30','fill-opacity':.14,stroke:'#A51C30','stroke-width':2,'data-command-mask':'true'}));
   if(x>550)layer.append(el('rect',{x:550,y:222,width:x-550,height:18,fill:'#1A4D3E','fill-opacity':.18,stroke:'#1A4D3E','stroke-width':2}));
   if(proof.dataset.phase!==String(phase)){
    proof.dataset.phase=String(phase);
    showTimes(proof,[
     'Closed-loop feedback (t < t_div): policy actions shift the visited state distribution; nominal tracking error is flat before divergence.',
     'Interval 1 (drift, t_div to t_takeover, inside 5 s lookback): visited states s are relabel-eligible, while the learner’s commands during that interval are masked.',
     'Intervals 2–3 (blend and re-orient, t_takeover to t_stabilize): transient states and commands are retained for diagnosis but excluded from expert imitation targets.',
     'Interval 4 (stabilized, t_stabilize to t_rec): clean expert recovery pairs (s, a*) are admitted to the aggregation dataset. '+takeaway
    ][phase]);
   }
   root.dataset.commandMask=phase>=2?'drift-blend-reorient':phase===1?'drift':'none';
   scene.replaceChildren();scene.append(el('text',{x:16,y:20,'font-size':13,fill:'#1A202C'},'Curation records from the same takeover (schematic)'));const kinds=['drift','blend','re-orient','stabilized'];for(let j=0;j<4;j++){const xx=16+j*166,active=hasRecord(j);scene.append(el('rect',{x:xx,y:34,width:156,height:126,fill:active?'#F8FAFC':'#fff',stroke:active?'#007A87':'#CBD5E1'}),el('text',{x:xx+8,y:52,'font-size':12,fill:'#1A202C'},kinds[j]));if(active){scene.append(el('text',{x:xx+8,y:75,'font-size':11,fill:'#1A202C'},j===0?'state s: relabel eligible':j<3?'state s: excluded':'state s: retained'),el('text',{x:xx+8,y:95,'font-size':11,fill:j<3?'#A51C30':'#1A4D3E'},j<3?'command a: MASKED':'expert action a*: retained'));if(j<3)scene.append(el('path',{d:`M${xx+8} 101H${xx+145}`,stroke:'#A51C30','stroke-width':2,'data-motion-object':'true'}));else scene.append(el('text',{x:xx+8,y:119,'font-size':11,fill:'#1A4D3E'},'(s, a*) → expert dataset'));if(j===0)scene.append(el('text',{x:xx+8,y:138,'font-size':10,fill:'#4A5568'},'expert relabel still required'));}}
   if(root.clientWidth<500){scene.setAttribute('viewBox','0 0 320 190');scene.replaceChildren();for(let j=0;j<4;j++){scene.append(el('rect',{x:5+j*79,y:8,width:75,height:26,fill:hasRecord(j)?'#E3F3F5':'#F8FAFC',stroke:'#007A87'}),el('text',{x:10+j*79,y:26,'font-size':10,fill:'#1A202C'},['drift','blend','reorient','stabilized'][j]));}scene.append(el('text',{x:12,y:60,'font-size':14,fill:'#1A202C'},'Current curation record'),el('text',{x:12,y:86,'font-size':13,fill:'#1A202C'},phase===1?'state s: eligible for expert relabel':phase===2?'state s: excluded':phase===3?'state s: expert recovery':'learner action changes next state'),el('text',{x:12,y:112,'font-size':13,fill:phase===3?'#1A4D3E':'#A51C30'},phase===3?'expert action a*: retained':phase>0?'command a: MASKED':'no expert pair retained'),el('text',{x:12,y:142,'font-size':13,fill:'#1A202C'},phase===3?'(s, a*) → expert dataset':'takeover alone is not an expert label'));}else scene.setAttribute('viewBox','0 0 680 185');
   framePanel(to);
  }
  // The shared player uses plain text for its live announcement, then builds
  // the visible narration immediately after render returns.
  const steps=CFG.steps.map(([label,description])=>({
   label,description:description.replace(timeSymbol,(_,name)=>spokenTime[name])
  }));
  const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:CFG.intro,title:CFG.question,scope:CFG.scope,steps,
   render(index,{stage,details}){
    queueMicrotask(()=>{
     const paragraph=root.querySelector('.mlsys-original-narration p');
     if(paragraph&&current===index&&steps[index].description!==CFG.steps[index][1])
      showTimes(paragraph,CFG.steps[index][1]);
    });
    current=index;root.dataset.step=String(index);if(!mounted){const artScroll=document.createElement('div');artScroll.className=NAME+'-art-scroll';stageNode=artScroll;stage.tabIndex=0;stage.setAttribute('aria-label','Original diagram; scroll horizontally or use Expand for dense artwork');stage.classList.add(NAME+'-stage');artScroll.append(art);stage.append(artScroll,scene);details.append(proof);mounted=true;}draw(index,index,1);root.dataset.originalState=JSON.stringify({index,kind:CFG.key});},
   transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>draw(from,to,p));}
  });return{pause:()=>player.pause(),destroy:()=>{resizeObserver.disconnect();cancelAnimationFrame(resizeFrame);player.destroy();}};
 };
})();
