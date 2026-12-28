(() => {
 'use strict';
 const NAME="original-v4-15-hardware-fault-injection", CFG={"question": "Can travel pass while reaction timing fails?", "intro": "Measure time from the last valid renewal and check whether braking at 112 ms meets the 82 ms deadline and the independent travel limit.", "scope": "Fault F1 (halt requested after the last valid renewal at t = 0 ms) witness timeline and jerk-limited S-curve stopping model (not empirical trials): initial speed v = 1.3 m/s (1.3 mm/ms), deceleration bound a = 2.0 m/s², jerk bound j = 7.111 m/s³, S-curve deceleration duration 931.25 ms, lease expiry 60 ms, stop command 61 ms, drive frame 62 ms, refused stale probe 65 ms, physical onset bound 82 ms (green trace stops at 1,013.25 ms / 711.9 mm), late onset 112 ms (dashed red trace stops at 1,043.25 ms / 750.9 mm, onset margin -30 ms FAIL, travel margin +1.0 mm PASS against the 751.9 mm independent travel oracle).", "purpose": "Trace lease expiry through physical onset, then evaluate onset and distance with independent oracles.", "steps": [["Last valid renewal", "The admission tap records the last valid renewal at t = 0.0 ms. The injection tap records the halt request just afterward. The lease timer tap records expiry. A separate instruction trace must confirm that the task halted. The base continues coasting at v = 1.3 m/s while the 60 ms chunk lease counts down independently."], ["Lease expires", "The lease expires at 60 ms. The next tick issues a stop at 61 ms. The fieldbus delivers the drive frame at 62 ms, with both bases still coasting. The stale proposal probe comes next, at 65 ms."], ["Onset bound", "The admission tap records the refused probe at 65 ms. The shaded onset allowance spans 20 ms from frame delivery to the 82 ms onset bound. After coasting 106.6 mm, the solid green trace on the powered deceleration channel begins its 931.25 ms jerk-limited S-curve deceleration on time. The dashed red trace continues coasting at 1.3 m/s."], ["Late physical onset", "The late trace begins braking after the onset deadline."], ["Evaluate both predicates", "By t = 1,043.3 ms both traces reach rest: the green on-time trace stops at 711.9 mm and the late dashed red trace stops at 750.9 mm (1.0 mm inside the 751.9 mm travel oracle, whose 40 mm tracking allowance covers the late trace's extra travel), yet the combined F1 test fails because the -30 ms onset margin violates the 82 ms reaction bound."]], "guard": "Independent onset and travel oracles use one renewal reference. Tracking inset belongs in the travel allowance, not extra motion. No claim of measured hardware safety.", "key": "vol4:fig-15-hardware-fault-injection"}, NS='http://www.w3.org/2000/svg';
 const el=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;};
 window.MLSysFigureLessons=window.MLSysFigureLessons||{};
 window.MLSysFigureLessons[NAME]=async(root,context)=>{
  if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
  const art=context.verifiedArtwork.cloneNode(true),vb=art.viewBox.baseVal;
  if (vb.width !== 3966 || vb.height !== 3323) throw Error('Expected the reviewed F1 plot geometry');
  // The onset bound and time labels extend beyond the highlighted traces.
  art.setAttribute('data-mlsys-keep', 'witness-and-speed-labels');
  art.classList.add(NAME+'-art');art.setAttribute('role','img');art.setAttribute('aria-label',CFG.question+' Original artwork with synchronized mechanism overlay.');
  const layer=el('svg',{viewBox:'0 0 1000 1000',width:vb.width,height:vb.height,preserveAspectRatio:'none','aria-hidden':'true'});art.append(layer);art.append(el('path',{d:`M${(vb.x+vb.width*.08).toFixed(1)},${(vb.y+vb.height*.08).toFixed(1)}h${(vb.width*.84).toFixed(1)}v${(vb.height*.84).toFixed(1)}h-${(vb.width*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''}));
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
  const D={
  "v": 1.3,
  "a": 2.0,
  "j": 7.111111111111111,
  "stop_s": 0.93125,
  "lease_ms": 60.0,
  "command_ms": 61.0,
  "frame_ms": 62.0,
  "onset_ms": 82.0,
  "late_ms": 112.0,
  "rest_late_ms": 1043.25,
  "onset_margin_ms": -30.0,
  "travel_margin_mm": 1.0,
  "travel_late_mm": 750.9125,
  "travel_bound_mm": 751.9125
}
;const times=[0,D.frame_ms,D.onset_ms,D.late_ms,D.rest_late_ms];
  function speed(t,onset){
   const s=Math.max(0,(t-onset)/1000), ramp=D.a/D.j, plateau=D.stop_s-2*ramp;
   if(s<=ramp)return D.v-.5*D.j*s*s;
   if(s<=ramp+plateau)return D.v-.5*D.j*ramp*ramp-D.a*(s-ramp);
   if(s>=D.stop_s)return 0;
   const tail=s-ramp-plateau;
   return Math.max(0,D.v-.5*D.j*ramp*ramp-D.a*plateau-D.a*tail+.5*D.j*tail*tail);
  }
  function distance(ms,onset){
   const slices=1000,dt=ms/slices;
   let total=0;
   for(let k=0;k<slices;k++)total+=(speed(k*dt,onset)+speed((k+1)*dt,onset))*.5*dt;
   return total;
  }
  // Restore the two baked-in result blocks above the cursor in source PNG coordinates.
  const rest = D.onset_ms + D.stop_s * 1000;
  const nominal = distance(rest,D.onset_ms);
  const allowance = (D.travel_bound_mm - nominal).toFixed(0);
  const results = el('g',{'aria-hidden':'true','font-family':'Helvetica, Arial, sans-serif','font-size':75,'text-anchor':'end'});
  for (const [x,y,fill,ms,travel,margin] of [
   [2931,2280,'#008F45',rest,nominal,`${allowance} mm allowance remains`],
   [3261,2580,'#CB202D',D.rest_late_ms,D.travel_late_mm,`ρ = +${D.travel_margin_mm.toFixed(0)} mm`]
  ]) {
   results.append(el('rect',{x,y,width:3843-x,height:305,fill:'#fff'}));
   const lines = [`rest at ${Math.round(ms).toLocaleString('en-US')} ms`,`travel ${travel.toFixed(1)} mm`,margin];
   lines.forEach((line,i)=>results.append(el('text',{x:3831,y:y+80+i*90,fill},line)));
  }
  art.append(results);
  // Both panels start at -3 ms and share the same horizontal pixel bounds
  // in the source PNG. Map their distinct time ranges into the overlay viewBox.
  const witnessEnd = 130, speedEnd = 1250;
  function timeX(ms, end) {
   const fraction = (ms + 3) / (end + 3);
   return (1007 + (3843 - 1007) * fraction) * 1000 / vb.width;
  }
  function speedY(velocity) {
   // The source speed axis runs from zero to 1.18 times the aisle speed.
   const fraction = velocity / (1.18 * D.v);
   return (3021 - (3021 - 2021) * fraction) * 1000 / vb.height;
  }
  function draw(from,to,p){
   lastFrame=[from,to,p];
   layer.replaceChildren();root.dataset.animationProgress=String(p);
   const t = times[from] + (times[to] - times[from]) * p;
   const topx = timeX(t, witnessEnd), bottomx = timeX(t, speedEnd);
   const cursor = {stroke:'#B87333','stroke-width':2,'stroke-dasharray':'6 4','data-motion-object':'true'};
   if (t <= witnessEnd) {
    layer.append(el('line', {...cursor, x1:topx, x2:topx, y1:75, y2:397}));
   }
   layer.append(el('line', {...cursor, x1:bottomx, x2:bottomx, y1:speedY(D.v * 1.18), y2:speedY(0)}));
   for (const [onset, color] of [[D.onset_ms,'#009E73'], [D.late_ms,'#A51C30']]) {
    layer.append(el('circle', {cx:bottomx, cy:speedY(speed(t,onset)), r:6, fill:color,
     stroke:'#fff','stroke-width':2,'data-motion-object':'true'}));
   }
   const phase=p<1?from:to;
   proof.textContent=phase<4?`Time from renewal ${t.toFixed(1)} ms. Lease ${t>=D.lease_ms?'expired':'active'}; stop command ${t>=D.command_ms?'issued':'pending'}; drive frame ${t>=D.frame_ms?'delivered':'pending'}. Green physical onset ${t>=D.onset_ms?'modeled onset reached':'pending'}; dashed physical onset ${t>=D.late_ms?'modeled onset reached':'pending'}. Drive current and optical tracking witness physical onset.`:`Dashed trace: onset margin ${D.onset_margin_ms.toFixed(0)} ms (FAIL); travel margin +${D.travel_margin_mm.toFixed(1)} mm (PASS). Nominal travel ${D.travel_late_mm.toFixed(1)} mm; independent travel oracle ${D.travel_bound_mm.toFixed(1)} mm. Combined requirement FAILS. The ${allowance} mm tracking allowance covers the late trace's extra travel.`;root.dataset.timeMs=String(t);root.dataset.onsetMarginMs=String(D.onset_margin_ms);root.dataset.travelMarginMm=String(D.travel_margin_mm);
   scene.replaceChildren();scene.append(el('text',{x:12,y:18,'font-size':13,fill:'#1A202C'},'Base front marks modeled travel. Dashed line marks the travel limit.'));for(const [j,onset,color,textColor]of[[0,D.onset_ms,'#009E73','#047857'],[1,D.late_ms,'#A51C30','#A51C30']]){const yy=55+j*65,d=distance(t,onset),xx=150+d*.45;scene.append(el('line',{x1:150,x2:510,y1:yy+24,y2:yy+24,stroke:'#4A5568'}),el('line',{x1:150+D.travel_bound_mm*.45,x2:150+D.travel_bound_mm*.45,y1:yy-17,y2:yy+24,stroke:'#A51C30','stroke-dasharray':'4 3'}),el('rect',{x:xx-30,y:yy-4,width:30,height:19,fill:color,'fill-opacity':.2,stroke:color,'data-motion-object':'true'}),el('circle',{cx:xx-23,cy:yy+18,r:4,fill:'#4A5568'}),el('circle',{cx:xx-7,cy:yy+18,r:4,fill:'#4A5568'}),el('text',{x:12,y:yy,'font-size':12.5,fill:textColor},j?'late onset':'on-time onset'),el('text',{x:535,y:yy,'font-size':12.5,fill:'#1A202C'},`${d.toFixed(1)} mm traveled`),el('text',{x:535,y:yy+17,'font-size':12,fill:textColor},t<onset?'powered coast':speed(t,onset)>0?'powered deceleration':'rest'));}scene.append(el('text',{x:12,y:174,'font-size':12,fill:'#1A202C'},`lease ${t>=D.lease_ms?'expired':'active'} → command ${t>=D.command_ms?'issued':'pending'} → bus ${t>=D.frame_ms?'delivered':'pending'}; late onset fails independently of the travel limit`));
   scene.toggleAttribute('data-mlsys-keep',root.clientWidth>=500);
   if(root.clientWidth<500){scene.setAttribute('viewBox','0 0 320 220');scene.replaceChildren();scene.append(el('text',{x:8,y:18,'font-size':13,fill:'#1A202C'},'Base front marks travel · dashed line marks limit'));for(const[j,onset,color,textColor]of[[0,D.onset_ms,'#009E73','#047857'],[1,D.late_ms,'#A51C30','#A51C30']]){const yy=62+j*78,d=distance(t,onset),xx=32+d*.30;scene.append(el('text',{x:8,y:yy-20,'font-size':12,fill:textColor},j?'late onset':'on-time onset'),el('line',{x1:32,x2:280,y1:yy+15,y2:yy+15,stroke:'#4A5568'}),el('line',{x1:32+D.travel_bound_mm*.30,x2:32+D.travel_bound_mm*.30,y1:yy-14,y2:yy+15,stroke:'#A51C30','stroke-dasharray':'4 3'}),el('rect',{x:xx-20,y:yy-6,width:20,height:15,fill:color,'fill-opacity':.2,stroke:color}),el('text',{x:8,y:yy+35,'font-size':12,fill:'#1A202C'},`${d.toFixed(1)} mm · ${t<onset?'coast':speed(t,onset)>0?'deceleration':'rest'}`));}scene.append(el('text',{x:8,y:212,'font-size':12,fill:'#1A202C'},t>=D.late_ms?'late onset FAIL is independent of travel':'physical onset witness remains separate'));}else scene.setAttribute('viewBox','0 0 680 185');
   if(stageNode)stageNode.scrollLeft=stageNode.clientWidth>=520?0:Math.max(0,art.getBoundingClientRect().width*((t<=witnessEnd?topx:bottomx)/1000)-stageNode.clientWidth/2);
  }
  const steps=CFG.steps.map(([label,description])=>({label,description}));
  const earlyTravel=distance(D.late_ms,D.onset_ms).toFixed(1);
  steps[3].description+=` At ${D.late_ms} ms both traces still round to ${earlyTravel} mm of travel, because the on-time trace is only ${D.late_ms-D.onset_ms} ms into its gradual S-curve. The late onset already fails its ${D.onset_ms} ms deadline by ${D.late_ms-D.onset_ms} ms.`;
  const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:CFG.question,intro:CFG.intro,scope:CFG.scope,steps,
   render(index,{stage,details}){current=index;root.dataset.step=String(index);if(!mounted){const artScroll=document.createElement('div');artScroll.className=NAME+'-art-scroll';stageNode=artScroll;stage.tabIndex=0;stage.setAttribute('aria-label','Original diagram; scroll horizontally or use Expand for dense artwork');stage.classList.add(NAME+'-stage');artScroll.append(art);stage.append(artScroll,scene);details.append(proof);mounted=true;}draw(index,index,1);root.dataset.originalState=JSON.stringify({index,kind:CFG.key});},
   transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>draw(from,to,p));}
  });return{pause:()=>player.pause(),destroy:()=>{resizeObserver.disconnect();cancelAnimationFrame(resizeFrame);player.destroy();}};
 };
})();
