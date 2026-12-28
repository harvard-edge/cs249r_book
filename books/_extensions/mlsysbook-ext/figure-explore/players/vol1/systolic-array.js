(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons["original-v1-systolic-array"]=async(root,{outer,verifiedArtwork})=>{if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified systolic drawing required');root.classList.add("original-v1-systolic-array");const svg=verifiedArtwork.cloneNode(true);svg.removeAttribute('width');svg.removeAttribute('height');const fullView=svg.getAttribute('viewBox');if(fullView!=='0 0 257.793 222.071')throw Error('Systolic source geometry changed');const ns='http://www.w3.org/2000/svg',add=(tag,attrs,text)=>{const n=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;},layer=add('g',{});svg.append(layer);const viewport=document.createElement('div');viewport.className='vb-diagram';viewport.append(svg);const readout=document.createElement('p');readout.className='vb-readout';const rowInputs=[2,3],weight=1,upper=rowInputs[0]*weight,lower=upper+rowInputs[1]*weight;const narrow=matchMedia('(max-width:600px)');
let whole=false;
const viewButton=document.createElement('button');
viewButton.type='button';
function updateView(){
  const cropped=narrow.matches&&!whole;
  viewButton.hidden=!narrow.matches;
  viewButton.textContent=cropped?'Whole original':'Return to active slice';
  svg.setAttribute('viewBox',cropped?'51 79 102 132':fullView);
  __syncFocusGuard(svg);
}
viewButton.onclick=()=>{whole=!whole;updateView();};
const steps=[{"label": "Stage skewed row inputs", "description": "Each PE in the slice holds weight 1. Dashes mark the accumulators awaiting column sums. The input FIFO buffer for the upper row of the slice sends 2 first. The buffer for the lower row delays input 3 by one cycle so it reaches the lower-left PE together with the partial sum from above."}, {"label": "Cycle 0: upper-left MAC", "description": "At cycle 0, the upper-left PE multiplies row input 2 by stationary weight 1 to form partial sum 2, passing input 2 rightward and partial sum 2 downward without writing back to SRAM."}, {"label": "Cycle 1: advance one wavefront", "description": "At cycle 1, the diagonal wavefront advances: the upper-right PE reuses horizontal input 2 (2 × 1 = 2), while the lower-left PE multiplies delayed row input 3 by weight 1 and adds upper-left partial sum 2 (2 + 3 × 1 = 5)."}, {"label": "Cycle 2: finish lower-right", "description": "At cycle 2, the lower-right PE multiplies forwarded row input 3 by weight 1 and adds upper-right partial sum 2 to reach 5, while column 1 sends its sum of 5 down through the adder to the accumulator."}, {"label": "Cycle 3: drain the remaining column", "description": "At cycle 3, column 2 sends its sum of 5 down through the adder to the accumulator. Both row contributions are now present in each output. The skewed schedule has a fixed cost: some PEs sit idle while the array fills and drains."}];
// Centers in the compiled TikZ drawing. The lower-left slice borders both the
// input FIFOs and the column adders, so the printed arrows carry every transfer.
const columns=[108.596,140.676], rows=[93.303,137.936];
const xy=rows.flatMap(y=>columns.map(x=>[x,y]));
const inputs=rows.map(y=>[71.076,y]), outputs=columns.map(x=>[x,190.047]);
const baseDescriptions=steps.map(s=>s.description);function pending(to){steps[to].description=baseDescriptions[to];const p=root.querySelector('.mlsys-original-narration p');if(p)p.textContent=steps[to].description;}
const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};function render(i,{stage,details}){steps.forEach((s,j)=>s.description=baseDescriptions[j]);if(!viewport.isConnected)stage.append(viewport);if(details&&!readout.isConnected)details.append(readout);updateView();layer.replaceChildren();const vals=[i>=1?upper:null,i>=2?upper:null,i>=2?lower:null,i>=3?lower:null];
  for(const [j,[x,y]] of xy.entries()){
    const activePE=(i===1&&j===0)||(i===2&&(j===1||j===2))||(i===3&&j===3);
    layer.append(
      add('rect',{x:x-8.34,y:y-8.34,width:16.68,height:16.68,fill:vals[j]==null?'#f7f7f7':'#d7f4ed',stroke:activePE?'#b45100':'#416657','stroke-width':activePE?1.3:.8}),
      add('text',{x,y:y-2,'text-anchor':'middle','font-size':4,fill:'#142832'},'weight 1'),
      add('text',{x,y:y+5,'text-anchor':'middle','font-size':vals[j]==null?4.2:5,'font-weight':activePE?'700':'400',fill:'#142832'},vals[j]==null?'waiting':`sum ${vals[j]}`));
  }
  for(const [j,[x,y]] of outputs.entries()){
    const ready=i>=3+j,activeOut=i===3+j;
    layer.append(
      add('rect',{x:x-7.65,y:y-6.5,width:15.3,height:13,fill:'#e7f9cb',stroke:activeOut?'#b45100':'#416657','stroke-width':activeOut?1.6:.7}),
      add('text',{x,y:y+2,'text-anchor':'middle','font-size':6.5,'font-weight':ready?'700':'400',fill:'#142832'},ready?String(lower):'–'));
  }
  for(const [j,[x,y]] of inputs.entries()){
    const active=i===0||i===j+1;
    layer.append(
      add('rect',{x:x-6,y:y-6,width:12,height:12,rx:2,fill:'#e7f9cb',stroke:active?'#b45100':'#416657','stroke-width':active?1.3:.8}),
      add('text',{x,y:y+.5,'text-anchor':'middle','dominant-baseline':'middle','font-size':6.4,'font-weight':'700',fill:'#142832'},String(rowInputs[j])));
  }
  root.dataset.endpoint=String(i);root.dataset.peSums=vals.map(v=>v==null?'_':v).join(' ');root.dataset.outputs=i>=4?`${lower} ${lower}`:i>=3?`${lower} _`:'_ _';readout.textContent=`${i===0?'Before cycle 0':'Cycle '+(i-1)} · PE sums [top: ${vals[0]??'–'}, ${vals[1]??'–'}; bottom: ${vals[2]??'–'}, ${vals[3]??'–'}] · accumulator entries: ${root.dataset.outputs}. Weights stay fixed; the lower row of the slice is delayed to align reduction terms.`;
}
const player=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Follow skewed row inputs 2 and 3 across the 2 × 2 weight-stationary PE slice as partial sums accumulate downward into the column outputs.',viewControls:viewButton,title:'How does a skewed wavefront reuse neighboring values?',scope:"Rows and columns are numbered within the lower-left 2 × 2 slice. Each PE holds weight 1. Inputs 2 and 3 move right from the FIFO buffers on successive cycles. The bottom PE emits each result one cycle before the accumulator receives it. The remaining PEs, buffers, and accumulators lie outside the example. No full-array utilization or DRAM-saving model.",steps,render,transition:({to,onFrame})=>{pending(to);
  const routes=to===1?[[inputs[0],xy[0],'2']]:
    to===2?[[xy[0],xy[1],'2'],[xy[0],xy[2],'sum 2'],[inputs[1],xy[2],'3']]:
    to===3?[[xy[1],xy[3],'sum 2'],[xy[2],xy[3],'3'],[xy[2],outputs[0],String(lower)]]:
    [[xy[3],outputs[1],String(lower)]];
  for(const [a,b,value] of routes){
    // Keep simultaneous row and column transfers clear of the PE labels.
    const vertical=a[0]===b[0],halfWidth=value.length>1?8:3.5;
    const start=vertical?a[1]+14:a[0]+(inputs.includes(a)?11:13.5);
    const end=vertical?(outputs.includes(b)?b[1]:b[1]-14):b[0]-13.5;
    const t=add('g',{});
    t.append(add('rect',{x:-halfWidth,y:-4,width:halfWidth*2,height:8,rx:2,fill:'#fff1be',stroke:'#875000','stroke-width':.6}),
      add('text',{'text-anchor':'middle','dominant-baseline':'middle','font-size':5,fill:'#142832'},value));
    layer.append(t);
    onFrame(p=>{
      const pos=start+(end-start)*p;
      t.setAttribute('transform',vertical?`translate(${a[0]} ${pos})`:`translate(${pos} ${a[1]})`);
    });
  }
}});
narrow.addEventListener('change',updateView);
const destroy=player.destroy;
player.destroy=()=>{narrow.removeEventListener('change',updateView);destroy();};
return player;
};})();
