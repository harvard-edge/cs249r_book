(() => {
 'use strict';
 const NAME="original-v4-08-rolling-shutter-rows", CFG={"question": "How does skew between rows differ from camera travel during each exposure?", "intro": "At 1.5 m/s, the camera moves 24.89 mm between the exposure midpoints of the first and last of 3040 rows. It travels 24.0 mm during each row’s exposure.", "scope": "The navigation camera reads 3040 rows in 16.60 ms at the drive limit of 1.5 m/s (1.5 mm/ms). Successive exposure midpoints are 5.46 µs apart. The copper dot marks the camera position at each midpoint. The teal bar spans the 16.0 ms exposure (±8.0 ms about the midpoint). Like the arrow at row 500, it shows 24.0 mm of camera travel. At the right edge, exposure ends and row readout begins. The dashed vertical line marks the 50 mm localization allowance (δ_loc).", "purpose": "Track the camera position at each row’s exposure midpoint and the distance the camera travels during that exposure.", "steps": [["Top row", "Row 0 sets the reference for the exposure midpoint (t = 0.000 ms). The copper dot marks 0.00 mm of displacement. At 1.5 m/s, the camera travels 24.0 mm during the 16.0 ms exposure (±12.0 mm about the midpoint)."], ["Middle rows", "At row 1520 (midpoint offset t = 8.300 ms), the copper dot marks 12.45 mm of displacement from the top row’s midpoint position. The teal bar still spans 24.0 mm (±12.0 mm about the midpoint) because the speed and exposure time remain constant."], ["Bottom row", "At the exposure midpoint of row 3039 (t = 16.595 ms), the camera sees the rack upright from 24.89 mm farther down the aisle than at the top row’s midpoint. Uncorrected, this skew uses about half of the 50 mm localization allowance (δ_loc)."]], "guard": "Preserve the original axes, band and allowance. Skew between rows and camera travel during exposure are distinct. Do not add them as independent measured errors.", "key": "vol4:fig-08-rolling-shutter-rows"}, NS='http://www.w3.org/2000/svg';
 const el=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;};
 window.MLSysFigureLessons=window.MLSysFigureLessons||{};
 window.MLSysFigureLessons[NAME]=async(root,context)=>{
  if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
  const art=context.verifiedArtwork.cloneNode(true),vb=art.viewBox.baseVal;
  if(!vb.width||!vb.height)throw Error('Original geometry missing');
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
  "rows": 3040,
  "row_ms": 0.005460526315789474,
  "v_mm_ms": 1.5,
  "travel_mm": 24.0,
  "exposure_ms": 16.0
}
;
  const rowY=row=>153.2+(837.6-153.2)*(row+D.rows*.03)/(D.rows*1.06);
  const travelArrowY=rowY(500),dotRy=13.3;
  function draw(from,to,p){
   lastFrame=[from,to,p];
   layer.replaceChildren();root.dataset.animationProgress=String(p);
   const f=(from+(to-from)*p)/2,row=Math.round((D.rows-1)*f),t=row*D.row_ms,x=t*D.v_mm_ms,px=286+x*12.45,py=rowY(row),halfTravel=D.travel_mm*12.45/2;
   // Stop the dashed guide before the arrow and its label as the bar crosses row 500.
   const guideEnd=Math.abs(py-travelArrowY)<2*dotRy?px-halfTravel:980;
   layer.append(el('line',{x1:112,x2:guideEnd,y1:py,y2:py,stroke:'#B87333','stroke-width':2,'stroke-dasharray':'5 4','data-motion-object':'true'}),el('line',{x1:px-halfTravel,x2:px+halfTravel,y1:py,y2:py,stroke:'#007A87','stroke-width':10,'stroke-opacity':.5,'data-motion-object':'true'}),el('ellipse',{cx:px,cy:py,rx:7,ry:dotRy,fill:'#C75B12',stroke:'#fff','stroke-width':2,'data-motion-object':'true'}));proof.textContent=`Row ${row}: exposure midpoint offset = row × ${D.row_ms.toFixed(6)} ms = ${t.toFixed(3)} ms (exposure ends and row readout begins ${(D.exposure_ms/2).toFixed(1)} ms after the midpoint). Midpoint displacement = ${x.toFixed(2)} mm. The camera travels ${D.travel_mm.toFixed(1)} mm during the ${D.exposure_ms.toFixed(1)} ms exposure.`;root.dataset.row=String(row);root.dataset.readMs=String(t);root.dataset.displacementMm=String(x);
   scene.replaceChildren();const cameraX=35+f*180;scene.append(el('text',{x:12,y:18,'font-size':13,fill:'#1A202C'},'Camera travels while rows accumulate (schematic geometry)'));scene.append(el('line',{x1:25,x2:310,y1:110,y2:110,stroke:'#4A5568'}),el('rect',{x:cameraX,y:80,width:36,height:24,fill:'#E3F3F5',stroke:'#007A87','data-motion-object':'true'}),el('circle',{cx:cameraX+30,cy:92,r:6,fill:'#007A87'}),el('line',{x1:380,x2:380,y1:32,y2:125,stroke:'#1A4D3E','stroke-width':8}),el('line',{x1:cameraX+36,x2:380,y1:92,y2:35+85*f,stroke:'#B87333','stroke-width':2,'data-motion-object':'true'}),el('text',{x:340,y:148,'font-size':12,fill:'#1A202C'},'rack upright'),el('text',{x:20,y:148,'font-size':12,fill:'#1A202C'},`midpoint shift ${x.toFixed(2)} mm`),el('text',{x:490,y:35,'font-size':12,fill:'#1A202C'},'representative rows'));for(let j=0;j<16;j++){const ff=j/15;if(ff<=f)scene.append(el('line',{x1:510+ff*D.v_mm_ms*D.row_ms*(D.rows-1),x2:510+ff*D.v_mm_ms*D.row_ms*(D.rows-1),y1:45+j*6,y2:50+j*6,stroke:'#007A87','stroke-width':5,'data-assembled-row':j}));}scene.append(el('text',{x:470,y:161,'font-size':11,fill:'#4A5568'},'retained samples shear the post'));
   if(root.clientWidth<500){scene.setAttribute('viewBox','0 0 320 195');scene.replaceChildren();scene.append(el('text',{x:8,y:20,'font-size':13,fill:'#1A202C'},'Camera motion → retained row samples'));const cx=25+f*70;scene.append(el('rect',{x:cx,y:75,width:27,height:20,fill:'#E3F3F5',stroke:'#007A87','data-motion-object':'true'}),el('line',{x1:165,x2:165,y1:40,y2:130,stroke:'#1A4D3E','stroke-width':6}),el('line',{x1:cx+27,x2:165,y1:85,y2:40+90*f,stroke:'#B87333','data-motion-object':'true'}),el('text',{x:15,y:153,'font-size':12,fill:'#1A202C'},'camera'),el('text',{x:139,y:153,'font-size':12,fill:'#1A202C'},'upright'),el('text',{x:225,y:153,'font-size':12,fill:'#1A202C'},'rows'));for(let j=0;j<16;j++)if(j/15<=f)scene.append(el('line',{x1:240+j/15*25,x2:240+j/15*25,y1:40+j*6,y2:45+j*6,stroke:'#007A87','stroke-width':4}));scene.append(el('text',{x:8,y:179,'font-size':12,fill:'#1A202C'},`midpoint shift ${x.toFixed(2)} mm (representative rows)`));}else scene.setAttribute('viewBox','0 0 680 185');
   if(stageNode)stageNode.scrollLeft=stageNode.clientWidth>=520?0:Math.max(0,art.getBoundingClientRect().width*(px/1000)-stageNode.clientWidth/2);
  }
  const steps=CFG.steps.map(([label,description])=>({label,description}));
  const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:CFG.intro,title:CFG.question,scope:CFG.scope,steps,
   render(index,{stage,details}){current=index;root.dataset.step=String(index);if(!mounted){const artScroll=document.createElement('div');artScroll.className=NAME+'-art-scroll';stageNode=artScroll;stage.tabIndex=0;stage.setAttribute('aria-label','Original diagram; scroll horizontally or use Expand for dense artwork');stage.classList.add(NAME+'-stage');artScroll.append(art);stage.append(artScroll,scene);details.append(proof);mounted=true;}draw(index,index,1);root.dataset.originalState=JSON.stringify({index,kind:CFG.key});},
   transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>draw(from,to,p));}
  });return{pause:()=>player.pause(),destroy:()=>{resizeObserver.disconnect();cancelAnimationFrame(resizeFrame);player.destroy();}};
 };
})();
