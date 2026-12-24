/* Animate the source lifetime grid without treating phase columns as memory. */
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const rows = ['Parameter shard', 'Optimizer shard', 'Gathered parameters', 'Saved activations', 'Gradient buffer', 'Next-unit prefetch'];
  const live = [
    ['present', 'present', 'live', '', '', ''],
    ['present', 'present', 'live', 'live', '', 'optional'],
    ['present', 'present', '', 'live', '', ''],
    ['present', 'present', 'live', 'live', '', ''],
    ['present', 'present', 'live', 'live', 'full', 'optional'],
    ['present', 'present', '', '', 'shard', ''],
  ];
  const steps = [
    {label: 'Begin with persistent shards', description: 'Before forward begins, the rank holds its parameter shard and optimizer-state shard for this unit. These two rows stay live throughout the trace. The remaining rows represent temporary state.'},
    {label: 'Gather forward parameters', description: 'AllGather brings the other ranks’ parameter shards to this rank. The gathered-parameters row now holds a full copy of this unit’s weights for the forward pass.'},
    {label: 'Forward creates saved activations', description: 'Forward reads the gathered weights and saves activations for backward. Both rows are live in the highlighted column. The dashed cell marks an optional prefetch for another unit.'},
    {label: 'Release gathered parameters', description: 'The gathered-parameters row clears after forward. Each rank still owns its shard, so another AllGather can reconstruct the weights. The green activation row stays live because backward needs this forward pass’s values.'},
    {label: 'Gather backward parameters', description: 'The second AllGather restores the full weights on this rank. The saved activations have stayed live since forward compute, so backward now has both inputs.'},
    {label: 'Backward produces a full gradient', description: 'Backward reads the weights and saved activations and produces a local gradient for the whole unit. The full gradient overlaps both inputs in this column. Peak memory depends on their sizes and any shared storage.'},
    {label: 'Release consumed backward state', description: 'Backward has finished reading the weights and activations. Their rows clear as the outline moves into Reduce / update. The gradient still reads “full” because the collective has yet to reduce it.'},
    {label: 'Reduce the gradient to its owned shard', description: 'ReduceScatter sums corresponding gradient entries across ranks and leaves each rank the entries for its own parameter shard. The gradient cell changes from “full” to “shard.” The local optimizer can now update those parameters. Releasing the gathered weights after forward freed that memory until backward, at the cost of a second AllGather.'},
  ];
  const phaseFor = index => Math.min(5, Math.max(0, index - 1));
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-fsdp-lifetime'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw new Error('Verified lifetime artwork and shared player required');
    const art = context.verifiedArtwork.cloneNode(true);
    if (art.getAttribute('viewBox') !== '0 0 680 410') throw new Error('FSDP lifetime geometry requires review');
    art.classList.add('original-fsdp-art');
    art.setAttribute('role', 'img');
    art.setAttribute('aria-label', 'Lifetimes of six buffer categories on one rank across six execution phases.');
    const texts = [...art.querySelectorAll('text')];
    const sourceNote = art.querySelector('text[y="387"]');
    sourceNote.classList.add('original-fsdp-source-note');
    const phoneNote = document.createElement('span');
    phoneNote.className = 'original-fsdp-phone-note';
    phoneNote.setAttribute('data-mlsys-keep', '');
    phoneNote.textContent = sourceNote.textContent;
    const rectangles = [...art.querySelectorAll('rect')];
    const cells = Array.from({length: 6}, (_, column) => Array.from({length: 6}, (_, row) => {
      const x = 170 + column * 80, y = 111 + row * 42;
      const rects = rectangles.filter(node => +node.getAttribute('x') === x && +node.getAttribute('y') === y && +node.getAttribute('width') === 70);
      const value = texts.find(node => +node.getAttribute('x') === x + 35 && +node.getAttribute('y') === y + 19);
      if (rects.length !== (live[column][row] ? 2 : 1) || Boolean(value) !== Boolean(live[column][row])) throw new Error('FSDP source cell mapping changed');
      const group = document.createElementNS(NS, 'g');
      group.dataset.fsdpColumn = column; group.dataset.fsdpRow = row;
      // Retain the source cells and labels; moving them into groups changes no
      // positions and lets the original allocation appear as one coherent object.
      rects.forEach(node => group.append(node));
      if (value) group.append(value);
      art.append(group);
      return {group, rects, value};
    }));
    // Keep source row names readable while the same wide phase grid scrolls.
    // Only the labels and their white backing track the local scroll viewport.
    const labelLayer = document.createElementNS(NS, 'g');
    const backing = document.createElementNS(NS, 'rect');
    // Start below the rank title and above both header lines and the arrows.
    for (const [name, value] of Object.entries({x: 0, y: 40, width: 163, height: 315, fill: '#ffffff'})) backing.setAttribute(name, value);
    labelLayer.append(backing);
    for (const row of rows) {
      const label = texts.find(node => node.textContent === row);
      if (!label) throw new Error('FSDP row name missing');
      labelLayer.append(label);
    }
    const currentOutline = document.createElementNS(NS, 'rect');
    for (const [name, value] of Object.entries({x: 166, y: 104, width: 78, height: 210, rx: 3, fill: 'none', stroke: '#d97706', 'stroke-width': 2, 'pointer-events': 'none'})) currentOutline.setAttribute(name, value);
    art.append(currentOutline, labelLayer);
    const livePanel=document.createElement('section');livePanel.className='original-fsdp-live';livePanel.setAttribute('aria-label','Buffer categories currently live on this rank');
    const liveHeading=document.createElement('h5');liveHeading.textContent='Live now';livePanel.append(liveHeading);
    const liveSubheading=document.createElement('p');liveSubheading.className='original-fsdp-live-subtitle';liveSubheading.textContent='current state';livePanel.append(liveSubheading);
    const liveObjects=rows.map((label,row)=>{
      const line=document.createElement('div');line.className='original-fsdp-live-row';line.style.setProperty('--fsdp-row-y',String(111+42*row));
      const name=document.createElement('span');name.className='original-fsdp-live-label';name.textContent=label;
      const slot=document.createElement('div');slot.className='original-fsdp-live-slot';slot.dataset.liveRow=String(row);slot.setAttribute('role','img');
      const object=document.createElement('span');object.className='original-fsdp-live-object';object.dataset.kind=row===3?'activation':row===4?'gradient':'parameter';slot.append(object);line.append(name,slot);livePanel.append(line);
      return {slot,object};
    });
    const currentObjects=index=>[
      'Parameter shard','Optimizer shard',
      [1,2,4,5].includes(index)?'Full parameters':'',
      [2,3,4,5].includes(index)?'Saved activations':'',
      index===5||index===6?'Full gradient':index===7?'Reduced shard':'','',
    ];
    function updateLive(index){
      currentObjects(index).forEach((value,row)=>{const {slot,object}=liveObjects[row];slot.dataset.resident=String(Boolean(value));object.textContent=value;object.hidden=!value;object.style.opacity='1';slot.setAttribute('aria-label',`${rows[row]}: ${value|| (row===5?'optional prefetch not executed':'not resident')}`);});
      livePanel.dataset.fsdpStep=String(index);
    }
    const cue = document.createElement('p'); cue.className = 'original-fsdp-resident';
    const optional = document.createElement('p'); optional.className = 'original-fsdp-note';
    optional.textContent = 'Dashed “optional” cells show where another unit could be prefetched. This walkthrough does not execute prefetch. Past cells record the earlier phase; pale future cells are a preview.';
    let stageNode = null, mounted = false, currentIndex=0, resizeObserver=null, resizeFrame=0;
    function keepLabels() {
      if (!stageNode) return;
      const scale = art.getBoundingClientRect().width / 680;
      labelLayer.setAttribute('transform', `translate(${scale ? stageNode.scrollLeft / scale : 0},0)`);
    }
    function centerPhase(index) {
      if (!stageNode) return;
      const scale = art.getBoundingClientRect().width / 680;
      livePanel.style.setProperty('--fsdp-scale',String(scale));
      const labelWidth = 163 * scale;
      stageNode.scrollLeft = Math.max(0, (205 + 80 * phaseFor(index)) * scale - (stageNode.clientWidth + labelWidth) / 2);
      keepLabels();
    }
    // Resize delivery only schedules work: writing the sibling's scaled height
    // during ResizeObserver delivery can trigger WebKit's undelivered-loop error.
    function scheduleCenterPhase() {
      if (resizeFrame) return;
      resizeFrame = requestAnimationFrame(() => {
        resizeFrame = 0;
        centerPhase(currentIndex);
      });
    }
    function appearance(index, column, row) {
      if (row < 2) return {opacity: 1, state: 'present'};
      if (row === 5) return {opacity: .55, state: live[column][row] ? 'optional-not-executed' : 'empty'};
      const current = phaseFor(index), revealed = index > 0 && column <= current;
      const value = index === 6 && column === 5 && row === 4 ? 'full' : live[column][row];
      return {opacity: revealed ? (column === current ? 1 : .45) : .12, state: revealed ? (value || 'empty') : 'future'};
    }
    function applyCell(index, column, row) {
      const cell = cells[column][row], state = appearance(index, column, row);
      cell.group.style.opacity = String(state.opacity);
      cell.group.dataset.allocationState = state.state;
      cell.group.dataset.current = String(column === phaseFor(index));
      if(cell.value){cell.value.style.opacity='1';cell.value.textContent=index===6&&column===5&&row===4?'full':live[column][row];}
    }
    const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};__syncFocusGuard(art);
    const controller = window.MLSysOriginalPlayer.create({
      root, outer: context.outer, layout: 'compact',
      title: 'Why can gathered weights disappear while activations remain?',
      intro: 'Step through 6 execution phases on 1 FSDP rank to see why gathered parameters are released between forward and backward while saved activations remain live.',
      scope: 'One rank executing 1 FSDP sharding unit (ZeRO-3 with reshard-after-forward) across six execution phases and six logical buffer categories. Each unit performs 3 collectives per step (forward AllGather, backward AllGather, and gradient ReduceScatter). Rows identify buffer categories. Implementations may alias storage or reuse buffers, so a byte budget needs each buffer’s size and storage lifetime. Column widths are schematic.',
      steps: steps.map((step, index) => ({label: step.label, get description() { return currentIndex === index ? step.description : step.description; }})),
      render(index, {stage, details}) {
        currentIndex=index;
        if (!mounted) {
          stage.classList.add('original-fsdp-workspace');stageNode=document.createElement('div');stageNode.className='original-fsdp-stage';stageNode.tabIndex=0;
          stageNode.setAttribute('aria-label','Original FSDP phase history; scroll horizontally to inspect phases');
          stageNode.append(art);stage.append(stageNode,phoneNote);details.append(cue,livePanel,optional);
          stageNode.addEventListener('scroll',keepLabels,{passive:true});
          resizeObserver=new ResizeObserver(scheduleCenterPhase);resizeObserver.observe(stageNode);mounted=true;
        }
        for (let column = 0; column < 6; column++) for (let row = 0; row < 6; row++) applyCell(index, column, row);
        updateLive(index);
        const column = phaseFor(index);
        currentOutline.setAttribute('x', 166 + column * 80);
        const resident = index === 0 ? [] : [live[column][2] && 'full parameters', live[column][3] && 'saved activations', live[column][4] && (index===6||live[column][4] === 'full' ? 'full local gradient' : 'reduced gradient shard')].filter(Boolean);
        cue.textContent = `Resident now (${2 + resident.length} of 6 rows active): parameter shard and optimizer shard${resident.length ? '; ' + resident.join('; ') : ''}.`;
        cue.dataset.fsdpStep = index;
        centerPhase(index);
      },
      transition({from, to, onFrame}) {
        if (to !== from + 1) return;
        centerPhase(to);
        const column = phaseFor(to), previousColumn = phaseFor(from);
        const before=currentObjects(from),after=currentObjects(to);
        const liveChanges=after.map((value,row)=>({value,row,old:before[row]})).filter(change=>change.value!==change.old);
        for(const change of liveChanges){const object=liveObjects[change.row].object;object.hidden=false;if(!change.old)object.textContent=change.value;}
        const changed = [];
        for(let c=0;c<6;c++)for(const row of [2,3,4])if(appearance(from,c,row).opacity!==appearance(to,c,row).opacity)changed.push({column:c,row});
        // Allocation fields in the arriving phase appear together. Their row
        // identities stay fixed: nothing is physically copied between columns.
        onFrame(progress => {
          for(const change of liveChanges){const object=liveObjects[change.row].object;if(change.old&&change.value)object.style.opacity=String(1-progress*.85);else object.style.opacity=String(change.value?progress:1-progress);}
          for (const {column:c,row} of changed) {
            const start = appearance(from, c, row).opacity;
            const end = appearance(to, c, row).opacity;
            cells[c][row].group.style.opacity = String(start + (end - start) * progress);
          }
          currentOutline.setAttribute('x', 166 + 80 * (previousColumn + (column - previousColumn) * progress));
          if(to===7)cells[5][4].value.style.opacity=String(1-progress*.85);
        });
      },
    });
    return {pause: () => controller.pause(), destroy: () => {stageNode?.removeEventListener('scroll', keepLabels); resizeObserver?.disconnect(); cancelAnimationFrame(resizeFrame); controller.destroy();}};
  };
})();
