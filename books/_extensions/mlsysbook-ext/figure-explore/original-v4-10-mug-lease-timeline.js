(() => {
 'use strict';
 const NAME="original-v4-10-mug-lease-timeline", CFG={"question": "Can evidence expire while the host still computes?", "intro": "Compare tracked and untracked error bounds as both leases count down from the last capture without further tracker renewals.", "scope": "Canonical mug error curves and IntentLeaseArchetypes LEGO values: initial target error e0 = 3.0 mm, grasp tolerance r_tol = 15.0 mm, conveyor belt speed v_belt = 200 mm/s (0.2 mm/ms), tracked residual slip acceleration a_res = 0.5 m/s² (0.0005 mm/ms²), a 336 ms intent inference with the next inference starting at 500 ms, and local stop-onset delay 22 ms (1 ms permission tick + 1 ms bus delivery + 20 ms brake rise). Error growth is stipulated model arithmetic, not measured tracking performance.", "purpose": "Show independent evidence expiry and stop-onset windows during an unfinished intent inference.", "steps": [["Capture evidence", "At t = 0 ms, both the dashed bronze untracked curve and the solid teal tracked curve start at the initial 3.0 mm target-to-handle error inside the 15 mm grasp tolerance while the 336 ms host intent inference begins computing."], ["Untracked expiry", "At 60 ms, belt motion of 0.2 mm/ms has raised the untracked bound from 3.0 mm to the 15 mm tolerance, so the lease expires. Braking begins 22 ms later, at 82 ms, without waiting for host inference."], ["Evidence at 200 ms", "If a host stall leaves the evidence 200 ms old, the untracked target-error bound is 43 mm. Braking began at 82 ms; stopping still requires clearance. The tracked bound is 13 mm, inside the 15 mm grasp tolerance."], ["Tracked expiry", "With no fresh tracking frame, residual slip carries the tracked bound to the 15 mm tolerance at 219.1 ms. Braking begins 22 ms later, at 241.1 ms, while host inference continues."], ["Inference completes", "At t = 335.6 ms (336 ms), the amber host inference bar finally completes after both the 60 ms untracked and 219 ms tracked horizons have expired (with the tracked error bound at 31.2 mm); late completion cannot renew stale evidence and requires a fresh capture."]], "guard": "Evidence lifetime is independent of host progress. Stop onset follows expiry by the canonical permission-tick/bus/brake interval; tracking does not certify task success.", "key": "vol4:fig-10-mug-lease-timeline"}, NS='http://www.w3.org/2000/svg';
 const el=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;};
 window.MLSysFigureLessons=window.MLSysFigureLessons||{};
 window.MLSysFigureLessons[NAME]=async(root,context)=>{
  if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
  const art=context.verifiedArtwork.cloneNode(true),vb=art.viewBox.baseVal;
  if(!vb.width||!vb.height)throw Error('Original geometry missing');
  art.classList.add(NAME+'-art');art.setAttribute('role','img');art.setAttribute('aria-label',CFG.question+' Original artwork with synchronized mechanism overlay.');
  // Replace the raster label only on the Explore clone. Coordinates use a 1000-unit plot width.
  const nextInference=el('g',{transform:`scale(${vb.width/1000})`,fill:'#B87333','font-family':'Arial, sans-serif','font-size':19,'text-anchor':'end'});
  nextInference.append(el('rect',{x:695,y:406,width:190,height:31,fill:'#fff'}),
   el('text',{x:883,y:416},'next inference starts'),el('text',{x:883,y:439},'500 ms'));
  art.append(nextInference);
  // The raster duration spans x=340–485 inside the bar at y=400–442.
  const duration=el('g',{transform:`scale(${vb.width/1000})`,display:'none'});
  duration.append(el('rect',{x:335,y:407,width:155,height:26,fill:'#EFE0D2'}),
   el('text',{x:645,y:426,'text-anchor':'end','font-family':'Arial, sans-serif','font-size':19,fill:'#1A202C'},'inference 336 ms'));
  art.append(duration);
  const layer=el('svg',{viewBox:'0 0 1000 1000',width:vb.width,height:vb.height,preserveAspectRatio:'none','aria-hidden':'true'});art.append(layer);art.append(el('path',{d:`M${(vb.x+vb.width*.08).toFixed(1)},${(vb.y+vb.height*.08).toFixed(1)}h${(vb.width*.84).toFixed(1)}v${(vb.height*.84).toFixed(1)}h-${(vb.width*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''}));
  const scene=el('svg',{viewBox:'0 0 680 185',role:'img','aria-label':'Synchronized mechanism assembly',class:NAME+'-scene'});const proof=document.createElement('p');proof.className=NAME+'-proof';
  const sceneObserver=new IntersectionObserver(([entry])=>{
   root.classList.toggle(NAME+'-scene-visible',entry.isIntersecting);
  });
  sceneObserver.observe(scene);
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
  "untracked_ms": 60.0,
  "tracked_ms": 219.08902300206645,
  "stall_ms": 200.0,
  "inference_ms": 335.60502222410946,
  "e0_mm": 3.0,
  "belt_mm_ms": 0.2,
  "slip_mm_ms2": 0.0005,
  "tolerance_mm": 15.0,
  "stop_after_ms": 22.0
}
;const times=[0,D.untracked_ms,D.stall_ms,D.tracked_ms,D.inference_ms];
  function draw(from,to,p){
   lastFrame=[from,to,p];
   layer.replaceChildren();root.dataset.animationProgress=String(p);
   const t=times[from]+(times[to]-times[from])*p,x=167+t*1.462,eu=D.e0_mm+D.belt_mm_ms*t,et=D.e0_mm+.5*D.slip_mm_ms2*t*t;layer.append(el('line',{x1:x,x2:x,y1:22,y2:900,stroke:'#4A5568','stroke-width':2,'stroke-dasharray':'7 5','data-motion-object':'true'}));for(const [e,c]of[[eu,'#B87333'],[et,'#007A87']])if(e<=50)layer.append(el('circle',{cx:x,cy:501.45-e*(501.45-21.4)/50,r:7,fill:c,stroke:'#fff','stroke-width':2,'data-motion-object':'true'}));for(const [expiry,y]of[[D.untracked_ms,707.5],[D.tracked_ms,826.8]]){if(t>=expiry)layer.append(el('line',{x1:167+expiry*1.462,x2:167+Math.min(t,expiry+D.stop_after_ms)*1.462,y1:y,y2:y,stroke:'#A51C30','stroke-width':12,'data-motion-object':'true'}));}proof.textContent=`Evidence age t = ${t.toFixed(1)} ms · untracked bound e_u = 3.0 + 0.2·t = ${eu.toFixed(1)} mm (${t<D.untracked_ms?'valid (< 15.0 mm)':t<D.untracked_ms+D.stop_after_ms?'expired at 60.0 ms; local stop pending':'expired at 60.0 ms; stop onset reached at 82.0 ms'}) · tracked bound e_t = 3.0 + 0.5(0.0005)t² = ${et.toFixed(1)} mm (${t<D.tracked_ms?'valid (< 15.0 mm)':t<D.tracked_ms+D.stop_after_ms?'expired at 219.1 ms; local stop pending':'expired at 219.1 ms; stop onset reached at 241.1 ms'}) · tolerance r_tol = ${D.tolerance_mm.toFixed(1)} mm · host inference (${D.inference_ms.toFixed(1)} ms): ${t<D.inference_ms?'running':'complete (stale proposal rejected)'}.`;root.dataset.evidenceAgeMs=String(t);root.dataset.untrackedExpired=String(t>=D.untracked_ms);root.dataset.trackedExpired=String(t>=D.tracked_ms);
   scene.replaceChildren();scene.append(el('text',{x:12,y:18,'font-size':13,fill:'#1A202C'},'Same capture: moving mug, stale goal, local expiry (schematic)'));for(const [j,error,expiry,label]of[[0,eu,D.untracked_ms,'untracked'],[1,et,D.tracked_ms,'tracked']]){const yy=55+j*65,mugX=190+D.belt_mm_ms*t*2,goalX=mugX+17-error*2;scene.append(el('text',{x:12,y:yy,'font-size':12.5,fill:'#1A202C'},label),el('line',{x1:145,x2:400,y1:yy+25,y2:yy+25,stroke:'#4A5568','stroke-width':3}),el('rect',{x:mugX-12,y:yy-9,width:24,height:26,fill:'#E3F3F5',stroke:'#007A87','data-motion-object':'true'}),el('circle',{cx:mugX+17,cy:yy+2,r:6,fill:'none',stroke:'#007A87'}),el('ellipse',{cx:goalX,cy:yy+2,rx:D.tolerance_mm*2,ry:20,fill:'none',stroke:'#A51C30','stroke-dasharray':'3 3'}),el('path',{d:`M${goalX-8} ${yy-19}v20h5m6 0h5v-20`,fill:'none',stroke:t>=expiry?'#A51C30':'#1A4D3E','stroke-width':3,'data-motion-object':'true'}),el('text',{x:425,y:yy,'font-size':12.5,fill:t>=expiry?'#A51C30':'#1A4D3E'},t<expiry?'evidence valid':t<expiry+D.stop_after_ms?'expired → local stop pending':'expired → stop onset reached'),el('text',{x:425,y:yy+17,'font-size':12.5,fill:'#1A202C'},`goal-to-handle bound ${error.toFixed(1)} mm`));}scene.append(el('rect',{x:145,y:164,width:255*Math.min(1,t/D.inference_ms),height:7,fill:'#B87333','data-motion-object':'true'}),el('text',{x:425,y:172,'font-size':12.5,fill:'#1A202C'},t<D.inference_ms?'host inference still running':'host inference complete'));
   if(root.clientWidth<500){scene.setAttribute('viewBox','0 0 320 245');scene.replaceChildren();scene.append(el('text',{x:8,y:20,'font-size':13,fill:'#1A202C'},'Moving mug / stale goal (schematic)'));for(const[j,error,expiry,label]of[[0,eu,D.untracked_ms,'untracked'],[1,et,D.tracked_ms,'tracked']]){const yy=62+j*85,mx=110+D.belt_mm_ms*t,gx=mx+12-error;scene.append(el('text',{x:8,y:yy-18,'font-size':12,fill:'#1A202C'},label),el('line',{x1:80,x2:300,y1:yy+20,y2:yy+20,stroke:'#4A5568'}),el('rect',{x:mx-9,y:yy-8,width:18,height:22,fill:'#E3F3F5',stroke:'#007A87'}),el('circle',{cx:mx+12,cy:yy,r:5,fill:'none',stroke:'#007A87'}),el('ellipse',{cx:gx,cy:yy,rx:D.tolerance_mm,ry:17,fill:'none',stroke:'#A51C30','stroke-dasharray':'3 3'}),el('path',{d:`M${gx-6} ${yy-15}v16h4m4 0h4v-16`,fill:'none',stroke:t>=expiry?'#A51C30':'#1A4D3E','stroke-width':2}),el('text',{x:8,y:yy+41,'font-size':12,fill:'#1A202C'},`${error.toFixed(1)} mm bound; ${t<expiry?'valid':t<expiry+D.stop_after_ms?'expired, stop pending':'stop onset reached'}`));}scene.append(el('rect',{x:8,y:215,width:300*Math.min(1,t/D.inference_ms),height:7,fill:'#B87333'}),el('text',{x:8,y:240,'font-size':12,fill:'#1A202C'},t<D.inference_ms?'host inference continues':'host completes; old evidence expired'));}else scene.setAttribute('viewBox','0 0 680 185');
   if(stageNode){
    const width=art.getBoundingClientRect().width,windowWidth=stageNode.clientWidth;
    const left=windowWidth>=520?0:Math.max(0,width*(x/1000)-windowWidth/2);
    const moveLabel=t>=D.inference_ms&&Math.min(left,width-windowWidth)>width*.335;
    duration.setAttribute('display',moveLabel?'inline':'none');
    // Leave room for the right-aligned label even in a very narrow scrollport.
    stageNode.scrollLeft=moveLabel?Math.min(left,width*.48):left;
   }
  }
  const steps=CFG.steps.map(([label,description])=>({label,description}));
  const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:CFG.question,intro:CFG.intro,scope:CFG.scope,steps,
   render(index,{stage,details}){current=index;root.dataset.step=String(index);if(!mounted){const artScroll=document.createElement('div');artScroll.className=NAME+'-art-scroll';stageNode=artScroll;stage.tabIndex=0;stage.setAttribute('aria-label','Original diagram; scroll horizontally or use Expand for dense artwork');stage.classList.add(NAME+'-stage');artScroll.append(art);stage.append(artScroll,scene);details.append(proof);mounted=true;}draw(index,index,1);root.dataset.originalState=JSON.stringify({index,kind:CFG.key});},
   transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>draw(from,to,p));}
  });return{pause:()=>player.pause(),destroy:()=>{sceneObserver.disconnect();root.classList.remove(NAME+'-scene-visible');resizeObserver.disconnect();cancelAnimationFrame(resizeFrame);player.destroy();}};
 };
})();
