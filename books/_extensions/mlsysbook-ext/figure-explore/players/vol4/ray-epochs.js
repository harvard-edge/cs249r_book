/* Qualified cell evidence, animated on the chapter's verified SVG geometry. */
(() => {
  'use strict';
  let serial = 0;
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-ray-epochs'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified ray artwork and shared player required');
    const ns = 'http://www.w3.org/2000/svg', svg = context.verifiedArtwork.cloneNode(true);
    // Localize paint servers so multiple enhanced figures cannot share a hatch or marker.
    const prefix = 'ore-' + (++serial) + '-';
    for (const identified of [...svg.querySelectorAll('[id]')]) {
      const oldId = identified.id, newId = prefix + oldId;
      identified.id = newId;
      for (const n of [svg,...svg.querySelectorAll('*')]) {
        for (const attribute of [...n.attributes]) {
          if (attribute.value.includes('url(#' + oldId + ')')) n.setAttribute(attribute.name,attribute.value.replaceAll('url(#' + oldId + ')','url(#' + newId + ')'));
          else if (attribute.value === '#' + oldId) n.setAttribute(attribute.name,'#' + newId);
        }
      }
    }
    const cells = [...svg.querySelectorAll('rect')].filter(n => n.getAttribute('width') === '34' && n.getAttribute('height') === '34');
    const row = cells.filter(n => n.getAttribute('y') === '102').sort((a,b) => +a.getAttribute('x') - +b.getAttribute('x'));
    const ray = [...svg.querySelectorAll('line')].find(n => n.getAttribute('x1') === '74' && n.getAttribute('y1') === '128.0');
    const phantom = [...svg.querySelectorAll('rect')].find(n => n.getAttribute('x') === '284' && n.getAttribute('width') === '26');
    const texts = [...svg.querySelectorAll('text')];
    const labels = row.map(c => texts.find(t => +t.getAttribute('x') === +c.getAttribute('x') + 17 && +t.getAttribute('y') === 117));
    const header = texts.find(t => t.textContent.startsWith('ray crosses:'));
    const phantomLeader = texts.find(t => t.textContent === 'phantom retired');
    const returnLeader = texts.find(t => t.textContent.startsWith('return: occupied'));
    if (cells.length !== 70 || row.length !== 14 || !ray || !phantom || labels.some(x => !x) || !header || !phantomLeader || !returnLeader) throw Error('Ray artwork geometry changed; retain Diagram until reviewed');
    // These are source geometry coordinates, not a new grid or timing model.
    const rayStart = +ray.getAttribute('x1'), hitEdge = +row[9].getAttribute('x');
    const original = row.map((c,i) => ({fill:c.getAttribute('fill'),stroke:c.getAttribute('stroke'),label:labels[i].cloneNode(true)}));
    const headerFinal = header.cloneNode(true), returnFinal = returnLeader.cloneNode(true);
    root.classList.add('mlsys-original-ray-epochs');
    svg.setAttribute('role','img');svg.setAttribute('aria-label','Original occupancy grid: a qualified return updates only crossed cells and the hit; occluded and off-ray cells retain their evidence epochs');
    const canvas = document.createElement('div');canvas.className = 'ore-canvas';canvas.tabIndex = 0;canvas.setAttribute('aria-label','Original ray diagram. Scroll horizontally on narrow screens; the current cell stays visible.');canvas.append(svg);
    const note = document.createElement('p');note.className = 'ore-state';note.setAttribute('aria-live','off');
    const details = document.createElement('p');details.className = 'ore-invariant';
    details.textContent = 'The map may be published again without renewing untouched cells. Hatched cells behind the return remain at t₀; blank off-ray cells retain their own prior evidence.';
    const steps = [
      {label:'Inspect the old map',description:'Before the new range return arrives, all 14 cells in the active row sit at prior epoch t₀, including cell 6 with a dashed phantom obstacle and 4 hatched cells on the right.'},
      {label:'Receive one qualified return',description:'The sensor captures a range return at epoch t₁ that terminates at cell 10 of the 14-cell row; Amanatides-Woo voxel traversal begins marching from the sensor toward the hit.'},
      {label:'Cross the first five cells',description:'The ray crosses cells 1 through 5. Each receives free-space evidence at the same sensor capture epoch t₁. The phantom in cell 6 still carries t₀.'},
      {label:'Retire the phantom',description:'Free-space evidence through cell 6 clears its old phantom obstacle. Its dashed outline marks the retired claim, and its evidence epoch changes to t₁.'},
      {label:'Reach the last free cell',description:'The ray crosses cells 7 through 9 before the return. All nine crossed cells now carry free-space evidence at t₁.'},
      {label:'Record the occupied return',description:'At cell 10, the range return deposits positive (occupied) evidence at epoch t₁ and halts ray marching; the 4 occluded cells behind the hit receive no line-of-sight evidence and remain at t₀.'},
      {label:'Publish without renewing untouched cells',description:'Publishing the map later, at t₂, leaves 9 crossed free cells and 1 occupied hit cell at t₁, while the 4 occluded cells behind the hit stay at t₀ and the 56 off-ray cells keep their own prior epochs. The publication time t₂ therefore dates none of the cells.'}
    ];
    const freeCounts=[0,0,5,6,9,9,9];
    function epoch(label,value,color) {
      const size=label.querySelector('tspan').getAttribute('font-size');
      label.replaceChildren(document.createTextNode('t'));
      const sub=document.createElementNS(ns,'tspan');sub.setAttribute('dy','2.5');sub.setAttribute('font-size',size);sub.textContent=String(value);label.append(sub);label.setAttribute('fill',color);
    }
    const stepOverlay=document.createElementNS(ns,'g');svg.append(stepOverlay);
    const sensorRect=[...svg.querySelectorAll('rect')].find(n=>+n.getAttribute('x')<74&&+n.getAttribute('y')>=95&&+n.getAttribute('y')<=140);
    function render(index,{stage,details:drawer}) {root.dataset.lessonCommittedIndex=String(index);
      if(!canvas.isConnected)stage.append(canvas);if(!note.isConnected)drawer.append(note,details);
      paint(index,freeCounts[index]);
      root.dataset.rayStep=String(index);
    }
    function paint(index,updated) {
      const hit=index>=5;
      cells.forEach(c=>{c.dataset.evidenceEpoch=c.getAttribute('y')==='102'?'0':'unchanged';c.dataset.occupancy='unchanged';c.classList.remove('ore-current');});
      row.forEach((c,i)=>{
        const renewed=i<updated || (i===9 && hit);
        c.dataset.evidenceEpoch=renewed?'1':'0';c.dataset.occupancy=i<updated?'free':i===9&&hit?'occupied':i===5&&updated<=5?'old-occupied':'unchanged';
        c.setAttribute('fill',renewed?original[i].fill:(i>=10?original[i].fill:i===5?'#EDF2F7':'#F8FAFC'));
        c.setAttribute('stroke',renewed?original[i].stroke:(i>=10?original[i].stroke:'#A0AEC0'));
        epoch(labels[i],renewed?1:0,renewed?(i===9?'#FFFFFF':'#007A87'):'#4A5568');
        if ((index>=2&&index<=4&&i===updated-1)||(index===5&&i===9)) c.classList.add('ore-current');
      });
      phantom.dataset.retired=String(updated>5);phantom.setAttribute('opacity',updated>5?'0.45':'1');phantomLeader.textContent=updated>5?'phantom retired':'old phantom';
      returnLeader.replaceChildren(...(hit?[...returnFinal.childNodes].map(n=>n.cloneNode(true)):[document.createTextNode('return not yet recorded')]));
      if(index===0) header.textContent='Old evidence: no cell renewed yet';
      else if(!hit) header.replaceChildren('One qualified return captured at t',headerFinal.querySelector('tspan').cloneNode(true));
      else header.replaceChildren(...[...headerFinal.childNodes].map(n=>n.cloneNode(true)));
      const end=index===0?rayStart:index===1?+row[0].getAttribute('x'):updated<9?+row[updated-1].getAttribute('x')+34:hitEdge-1;
      ray.setAttribute('x2',String(end));ray.setAttribute('visibility',index===0?'hidden':'visible');
      stepOverlay.replaceChildren();
      if(sensorRect){sensorRect.setAttribute('stroke',index===1?'#007A87':'#4A5568');sensorRect.setAttribute('stroke-width',index===1?'2.5':'1.2');}
      if(index===1){
        const r9=document.createElementNS(ns,'rect');r9.setAttribute('x',String(+row[9].getAttribute('x')-2));r9.setAttribute('y','100');r9.setAttribute('width','38');r9.setAttribute('height','38');r9.setAttribute('fill','none');r9.setAttribute('stroke','#B87333');r9.setAttribute('stroke-width','2.2');r9.setAttribute('stroke-dasharray','4 3');stepOverlay.append(r9);
      } else if(index===6){
        const ox=+row[10].getAttribute('x')-3,ow=+row[13].getAttribute('x')-+row[10].getAttribute('x')+40,oc=document.createElementNS(ns,'rect');oc.setAttribute('x',String(ox));oc.setAttribute('y','99');oc.setAttribute('width',String(ow));oc.setAttribute('height','40');oc.setAttribute('rx','3');oc.setAttribute('fill','none');oc.setAttribute('stroke','#B87333');oc.setAttribute('stroke-width','2.2');oc.setAttribute('stroke-dasharray','5 3');stepOverlay.append(oc);
      }
      root.dataset.updatedFree=String(updated);root.dataset.hitRecorded=String(hit);root.dataset.mapPublished=String(index===6);
      note.textContent=index===0?'Active row (14 cells): 0 free at t₁ · phantom active at t₀ · hit pending · 4 occluded cells behind hit at t₀.':`Active row (14 cells): ${updated} / 9 crossed cells free at t₁ · phantom ${updated>5?'retired at t₁':'still active at t₀'} · hit cell 10 ${hit?'occupied at t₁':'pending (t₀)'} · 4 occluded cells behind hit remain at t₀${index===6?' (map published at t₂)':''}.`;
      if(canvas.scrollWidth>canvas.clientWidth){const focus=index===0?297:index<=1?rayStart:index===6?501:index===5?433:+row[Math.max(0,updated-1)].getAttribute('x')+17;canvas.scrollLeft=Math.max(0,focus/680*svg.getBoundingClientRect().width-canvas.clientWidth/2);}
    }
    function transition({from,to,onFrame}) {
      if(to!==from+1 || to<2 || to>5)return;
      const source=+ray.getAttribute('x2'), target=to===5?hitEdge-1:+row[freeCounts[to]-1].getAttribute('x')+34;
      ray.setAttribute('visibility','visible');
      let crossed=freeCounts[from];
      onFrame(progress=>{
        const position=source+(target-source)*progress;
        if(to<=4){
          const before=crossed;
          while(crossed<freeCounts[to] && +row[crossed].getAttribute('x')+34<=position)crossed++;
          if(crossed!==before)paint(to,crossed);
        }
        ray.setAttribute('x2',String(position));
      });
    }
    const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};__syncFocusGuard(svg);
    return window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:'Trace one range ray across 14 row cells as it renews 9 free cells and 1 occupied hit to epoch t₁ while leaving 4 occluded cells at t₀.',title:'Which cells does one range return actually renew?',scope:'Single-ray occupancy and evidence-epoch update across a 14-cell row in a 70-cell grid under qualified beam coverage and geometric error bounds. Amanatides-Woo traversal applies negative (free) evidence to 9 crossed cells and positive (occupied) evidence to 1 hit cell at capture epoch t₁, leaving 4 occluded cells behind the hit at t₀.',steps,render,transition});
  };
})();
