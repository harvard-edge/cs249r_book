/* The original four-lane staging timeline, with immutable generation identity. */
(() => {
  'use strict';
  const NS='http://www.w3.org/2000/svg';
  const svg=(tag,attrs={},text)=>{const element=document.createElementNS(NS,tag);for(const [key,value] of Object.entries(attrs))element.setAttribute(key,value);if(text!==undefined)element.textContent=text;return element;};
  const steps=[
    {label:'Pause at a consistent step',description:'At trigger time t₀ on the Training lane, both representative ranks (Rank A and Rank B) pause at the end of completed step i. Previous generation g0 remains the only committed restore point across the 4 timeline lanes while new generation g1 begins its local write pause.'},
    {label:'Complete every local NVMe write',description:'Between t₀ and t₁ on the Local NVMe lane, both Rank A and Rank B write and acknowledge their immutable step-i shards (Rank A · i and Rank B · i) to node-local flash. Once both local shards finish at t₁, the synchronous write barrier clears.'},
    {label:'Resume on separate live state',description:'At time t₁ on the Training lane, accelerators resume computing step i+1 on separate live-state buffers (Live: i+1). The 2 staged g1 shards on Local NVMe stay frozen at step i, entering the Staged, not restorable bracket (t₁ to t₃) where crashes still roll back to g0.'},
    {label:'Copy the immutable snapshot',description:'After t₁, background daemons stream the 2 immutable g1 shards from the Local NVMe lane into the dashed Async copy to PFS block on the Parallel FS lane while training continues. An in-flight background copy is not yet durable on shared storage.'},
    {label:'Finish rank A’s durable write',description:'On the Parallel FS lane, Rank A finishes streaming its shard (A: durable) while Rank B is still copying (B: pending). Because a distributed checkpoint requires both shards to form a consistent cut, one durable shard alone cannot make g1 restorable; g0 remains the restore point.'},
    {label:'Finish rank B’s durable write',description:'At t₂, Rank B joins Rank A in the green PFS copies block. Both step-i shards are now durable. A restart still uses g0 because the coordinator has yet to verify the shards and publish the g1 manifest.'},
    {label:'Verify every required shard',description:'Between t₂ and t₃ on the Coordinator lane, the violet verify block checks shard completeness and checksums for both Rank A and Rank B (A ✓ · B ✓). Verification authorizes commit, but until the manifest is published atomically at t₃, any restart still restores g0.'},
    {label:'Publish the manifest last',description:'At time t₃ on the Coordinator lane, the coordinator atomically publishes the g1 manifest for both verified shards (A@i · B@i). Crossing t₃ into the green Restorable bracket switches the active restore point from g0 to g1 (step i).'},
    {label:'Release local staging',description:'After t₃ on the Local NVMe lane, nodes reclaim their local staging capacity for future checkpoints. The manifest still identifies the durable step-i shards on the parallel file system, so a restart can restore g1. Training paused only from t₀ to t₁; the cost is that a failure before t₃ would have rolled back to g0.'},
  ];
  const phaseX=[230,350,350,334,334,527,525,615,570];
  const state=index=>({local:index>=1&&index<8,live:index>=2?'i+1':'i',running:index>=2,copiedA:index>=4,copiedB:index>=5,verified:index>=6,committed:index>=7});
  window.MLSysFigureLessons=window.MLSysFigureLessons||{};
  window.MLSysFigureLessons['original-checkpoint-staging']=async(root,context)=>{
    if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw new Error('Verified staging artwork and shared player required');
    const art=context.verifiedArtwork.cloneNode(true);
    if(art.getAttribute('viewBox')!=='0 0 680 386')throw new Error('Checkpoint staging geometry requires review');
    art.classList.add('original-checkpoint-art');art.setAttribute('role','img');art.setAttribute('aria-label','Original four concurrent lanes: training, local NVMe, parallel file system, and coordinator. Captured snapshot i stays fixed while live training advances.');
    const rectangles=[...art.querySelectorAll('rect')],texts=[...art.querySelectorAll('text')];
    const specification={
      previous:[130,20,60,44,[160]],pause:[190,20,80,44,[230]],live:[270,20,390,44,[465]],
      write:[190,82,80,44,[230]],local:[270,82,300,44,[420]],clear:[570,82,90,44,[615]],
      copy:[270,144,210,44,[375]],durable:[480,144,180,44,[570]],
      wait:[270,206,210,44,[375]],verify:[480,206,90,44,[525]],publish:[570,206,90,44,[615]],
    };
    const groups={};
    for(const [key,[x,y,width,height,centers]]of Object.entries(specification)){
      const rect=rectangles.find(node=>+node.getAttribute('x')===x&&+node.getAttribute('y')===y&&+node.getAttribute('width')===width&&+node.getAttribute('height')===height);
      if(!rect)throw new Error('Source staging block missing: '+key);
      const labels=texts.filter(node=>centers.includes(+node.getAttribute('x'))&&+node.getAttribute('y')>y&&+node.getAttribute('y')<y+height);
      const group=svg('g',{'data-staging-group':key});group.append(rect,...labels);art.append(group);groups[key]={group,rect,labels};
    }
    const liveTitle=groups.live.labels[0];
    liveTitle.classList.add('original-checkpoint-live-title');
    // Keep the arrow and its marker on the same opacity curve as the copy.
    groups.copy.group.prepend(art.querySelector('line[x1="294"][y1="126"][y2="143"]'));
    const liveBadge=svg('g',{'data-live-badge':'true'});liveBadge.append(svg('rect',{x:282,y:31,width:100,height:22,rx:2,fill:'#EAF1F8',stroke:'#1F407A'}),svg('text',{x:332,y:46,'text-anchor':'middle','font-size':11,'font-weight':700,fill:'#14294E'},'Live: i+1'));groups.live.group.append(liveBadge);
    const localTitle=groups.local.labels[0],localWarning=groups.local.labels[1];
    localTitle.setAttribute('y','96');localTitle.setAttribute('font-size','11');
    localTitle.textContent='Snapshot i · immutable local shards';
    localWarning.setAttribute('y','112');localWarning.setAttribute('font-size','11.5');
    const clearLabel=groups.clear.labels[0];
    function showRelease(released){
      if(released){
        clearLabel.replaceChildren(svg('tspan',{x:615,y:101},'Staging '),svg('tspan',{x:615,y:117},'released'));
      }else clearLabel.textContent='can be cleared';
      clearLabel.setAttribute('font-weight',released?'700':'400');
      clearLabel.setAttribute('fill',released?'#475569':'#64748b');
    }
    const copyTitle=groups.copy.labels[0],copySub=groups.copy.labels[1];
    const durableTitle=groups.durable.labels[0];durableTitle.setAttribute('y','156');durableTitle.setAttribute('font-size','10');durableTitle.textContent='PFS copies · snapshot i';
    const localShards=[],receipts=[],durableShards=[];
    function shard(parent,x,y,width,height,label,rank,kind){
      const group=svg('g',{'data-staging-shard':rank,'data-staging-kind':kind,'data-generation':'g1','data-snapshot':'i'});
      const rect=svg('rect',{x,y,width,height,rx:2,fill:'#dcfce7',stroke:'#16a34a','stroke-width':1});
      const text=svg('text',{x:x+width/2,y:y+height/2+3.5,'text-anchor':'middle','font-size':10,fill:'#15803d','font-weight':700},label);
      group.append(rect,text);parent.append(group);return{group,rect,text};
    }
    for(const [index,rank]of ['A','B'].entries()){
      localShards.push(shard(groups.local.group,278+index*224,100,60,15,`Rank ${rank} · i`,rank,'local'));
      receipts.push(shard(groups.copy.group,280+index*98,162,92,19,`${rank}: pending`,rank,'receipt'));
      durableShards.push(shard(groups.durable.group,486+index*86,163,82,19,`Rank ${rank} · i`,rank,'durable'));
    }
    const stagedInterval=svg('g'),restorableInterval=svg('g');
    const paths=[...art.querySelectorAll('path')];
    const stagedPath=paths.find(node=>node.getAttribute('d')?.startsWith('M270,322'));
    const restorablePath=paths.find(node=>node.getAttribute('d')?.startsWith('M573,322'));
    if(!stagedPath||!restorablePath)throw new Error('Checkpoint interval brackets require review');
    stagedInterval.append(stagedPath,...texts.filter(node=>+node.getAttribute('x')===420&&+node.getAttribute('y')>=346));
    restorableInterval.append(restorablePath,...texts.filter(node=>+node.getAttribute('x')===615&&+node.getAttribute('y')===346));
    art.append(stagedInterval,restorableInterval);
    for(const item of receipts){const x=+item.rect.getAttribute('x'),y=+item.rect.getAttribute('y');item.progress=svg('rect',{x,y,width:0,height:19,rx:2,fill:'#fef3c7','pointer-events':'none'});item.group.insertBefore(item.progress,item.text);}
    const markers=svg('g',{'aria-hidden':'true','data-copy-packets':'true'});art.append(markers);
    // Source lane names remain source objects, pinned only to the local viewport.
    // Cover the scrolled stage padding without moving the column's right edge.
    const labelLayer=svg('g'),backing=svg('rect',{x:-125,y:8,width:250,height:246,fill:'#fff'});labelLayer.append(backing);
    for(const label of texts.filter(node=>+node.getAttribute('x')===116))labelLayer.append(label);
    art.append(labelLayer);
    const restore=document.createElement('p');restore.className='original-checkpoint-restore';restore.setAttribute('aria-live','polite');
    const current=document.createElement('p');current.className='original-checkpoint-current';
    const statusBoard=document.createElement('div');statusBoard.className='original-checkpoint-ranks';statusBoard.setAttribute('aria-label','Both required snapshot shards');
    const rankStatus=['A','B'].map(rank=>{
      const card=document.createElement('section');card.className='original-checkpoint-rank';card.dataset.rankStatus=rank;
      const title=document.createElement('strong');title.textContent=`Rank ${rank} · step i`;
      const local=document.createElement('div');local.className='original-checkpoint-rank-local';
      const receipt=document.createElement('div');receipt.className='original-checkpoint-rank-receipt';
      const label=document.createElement('span');label.className='original-checkpoint-receipt-label';receipt.append(label);
      const fill=document.createElement('span');fill.className='original-checkpoint-receipt-progress';fill.setAttribute('aria-hidden','true');receipt.append(fill);
      const checks=document.createElement('div');checks.className='original-checkpoint-rank-checks';
      card.append(title,local,receipt,checks);statusBoard.append(card);return{card,local,receipt,label,fill,checks};
    });
    const note=document.createElement('p');note.className='original-checkpoint-note';note.textContent='The lanes share a schematic time axis. Pale regions are later phases. A and B represent the required shard set; receipt completion is distinct from manifest publication.';
    let stageNode=null,mounted=false,currentIndex=0,observer=null;
    function keepLabels(){if(!stageNode)return;const scale=art.getBoundingClientRect().width/680;const offset=scale?stageNode.scrollLeft/scale:0;labelLayer.setAttribute('transform',`translate(${offset},0)`);}
    function center(index){
      if(!stageNode)return;
      // At release, fit the pinned labels and the full t₂-to-manifest span.
      const release=index===8;
      art.classList.toggle('original-checkpoint-release',release);
      const scale=art.getBoundingClientRect().width/680;
      if(stageNode.scrollWidth>stageNode.clientWidth){
        // Keep the first live step at t₁ and fit the label over the later phases.
        const x=index>=5?Math.min(phaseX[index],590):590;
        liveTitle.replaceChildren(svg('tspan',{x,y:39},'Training continues '),svg('tspan',{x,y:55},'on live state'));
      }else{
        liveTitle.setAttribute('x',index>=2?'521':'465');
        liveTitle.textContent='Training continues on live state';
      }
      const inset=release?parseFloat(getComputedStyle(stageNode).paddingLeft):0;
      stageNode.scrollLeft=Math.max(0,phaseX[index]*scale-(stageNode.clientWidth+125*scale)/2+inset);
      keepLabels();
    }
    function opacity(index,key){
      const visible={previous:true,pause:index<2,live:index>=2,write:index>=1,local:index>=1,clear:index>=8,copy:index>=3,durable:index>=5,wait:index>=3,verify:index>=6,publish:index>=7};
      if(!visible[key])return .1;
      if(key==='pause'||key==='write')return index>=2?.4:1;
      if(key==='copy'||key==='wait')return index>=5?.4:1;
      if(key==='local')return index>=8?.3:1;
      return 1;
    }
    function apply(index){
      const s=state(index);
      stagedInterval.style.opacity=String(index<1?.1:index>=7?.4:1);restorableInterval.style.opacity=String(s.committed?1:.1);
      for(const [key,{group}]of Object.entries(groups))group.style.opacity=String(opacity(index,key));
      rankStatus.forEach((item,i)=>{const durable=i===0?s.copiedA:s.copiedB;item.card.dataset.snapshot='i';item.local.textContent=`Local: ${s.local?'snapshot i retained':index>=8?'released':'not yet written'}`;item.receipt.dataset.durable=String(durable);item.receipt.dataset.inflight='false';item.label.textContent=`PFS: ${durable?'durable':index>=3?'pending':'not started'}`;item.fill.style.width='0%';item.checks.textContent=s.verified?'Checks: verified':'Checks: not verified';item.checks.dataset.verified=String(s.verified);item.checks.style.opacity='1';});
      groups.verify.labels[0].textContent=s.verified?'verified':'verify';groups.verify.labels[1].textContent=s.verified?'A ✓ · B ✓':'checksums';
      groups.publish.labels[0].textContent=s.committed?'g1 published':'g1 manifest';
      groups.publish.labels[0].setAttribute('font-size','11');
      groups.publish.labels[1].textContent=s.committed?'A@i · B@i':'pending';
      groups.publish.labels[1].setAttribute('font-size',s.committed?'10':'11.5');
      groups.publish.group.dataset.manifestShards=s.committed?'A,B':'';
      // The source still shows its full reference timeline; actual resident
      // shards have their own explicit state and never become durable in flight.
      liveBadge.style.visibility=s.running?'visible':'hidden';
      groups.live.group.dataset.liveStep=s.live;groups.live.group.dataset.running=String(s.running);
      showRelease(index>=8);
      localWarning.textContent=s.copiedB?'Both shards durable on PFS'
        :s.copiedA?'Only B lacks a PFS copy'
        :'Local copies only';
      localShards.forEach(item=>{item.group.hidden=false;item.group.style.visibility=s.local?'visible':'hidden';item.group.dataset.resident=String(s.local);item.group.style.opacity='1';});
      const progress=index>=3&&index<5;
      copyTitle.style.visibility='visible';copyTitle.setAttribute('y',progress?'155':'163');copyTitle.setAttribute('font-size',progress?'10':'12.5');copyTitle.textContent='Async copy to PFS';
      copySub.style.visibility=progress?'hidden':'visible';
      receipts.forEach((item,i)=>{const durable=i===0?s.copiedA:s.copiedB;item.group.style.visibility=progress?'visible':'hidden';item.group.dataset.durable=String(durable);item.progress.setAttribute('width','0');item.text.textContent=`${i===0?'A':'B'}: ${durable?'durable':'pending'}`;item.rect.setAttribute('fill',durable?'#dcfce7':'#fff');item.rect.setAttribute('stroke-dasharray',durable?'none':'3,2');});
      durableShards.forEach((item,i)=>{const durable=i===0?s.copiedA:s.copiedB;item.group.style.visibility=s.copiedB?'visible':'hidden';item.group.dataset.resident=String(s.copiedB);item.group.dataset.durable=String(durable);item.group.style.opacity='1';});
      groups.verify.group.dataset.verified=String(s.verified);groups.publish.group.dataset.committed=String(s.committed);
      restore.textContent=s.committed?'Restore point: g1 · snapshot at step i':'Restore point: g0 · previous committed generation';
      restore.dataset.restoreGeneration=s.committed?'g1':'g0';
      current.textContent=`Live training: ${s.running?'running from step i+1':'paused at step i'} · Captured g1: step i${s.local?' · local snapshot retained':index>=8?' · local staging released':''}`;
      current.dataset.liveStep=s.live;current.dataset.snapshotStep='i';
    }
    const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};__syncFocusGuard(art);
    const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:'Why can training resume before a checkpoint is restorable?',intro:'Follow 2 representative ranks across 4 timeline lanes from trigger (t₀) to manifest commit (t₃) to see why training resumes at t₁ while the new checkpoint is restorable only from t₃.',scope:'A 4-lane checkpoint staging timeline (Training, Local NVMe, Parallel FS, Coordinator) across time markers t₀ through t₃. Generation g1 captures step i across 2 representative ranks (Rank A and Rank B) while previous generation g0 is already committed. Training pauses only from t₀ to t₁ for synchronous local NVMe writes, whereas g1 becomes restorable only after atomic manifest publication at t₃.',steps:steps.map((step,index)=>({label:step.label,get description(){return currentIndex===index?step.description:step.description;}})),
      render(index,{stage,details}){
        currentIndex=index;
        if(!mounted){stageNode=stage;stage.classList.add('original-checkpoint-stage');stage.tabIndex=0;stage.setAttribute('aria-label','Original checkpoint timeline; scroll horizontally to inspect stages');stage.append(art);details.append(restore,current,statusBoard,note);stage.addEventListener('scroll',keepLabels,{passive:true});observer=new ResizeObserver(()=>center(currentIndex));observer.observe(stage);mounted=true;}
        markers.replaceChildren();apply(index);center(index);
      },
      transition({from,to,onFrame}){
        if(to!==from+1)return;
        if(to===8)currentIndex=to;
        center(to);
        if(to===8)showRelease(true);
        const entering=Object.keys(groups).filter(key=>opacity(to,key)>opacity(from,key));
        const packets=[];
        if(to===4||to===5)rankStatus[to===4?0:1].receipt.dataset.inflight='true';
        if(to===3){copyTitle.style.visibility='hidden';copySub.style.visibility='hidden';const packet=svg('g');packet.append(svg('rect',{x:-30,y:-9,width:60,height:18,rx:2,fill:'#dcfce7',stroke:'#16a34a'}),svg('text',{'text-anchor':'middle',y:4,'font-size':11,'font-weight':700,fill:'#15803d'},'g1 @ i'));markers.append(packet);packets.push({packet});}
        if(to===6){groups.verify.labels[0].textContent='verify A/B';rankStatus.forEach(item=>item.checks.textContent='Checks: checking…');}
        if(to===7){groups.publish.labels[0].textContent='g1 pending';groups.publish.labels[0].setAttribute('font-size','11');groups.publish.labels[1].textContent='A@i · B@i';groups.publish.labels[1].setAttribute('font-size','10');}
        if(to===1)for(const item of localShards){item.group.style.visibility='visible';item.group.style.opacity='0';}
        onFrame(progress=>{
          for(const key of entering)groups[key].group.style.opacity=String(opacity(from,key)+(opacity(to,key)-opacity(from,key))*progress);
          if(to===6){groups.verify.labels[0].textContent='verify A/B';rankStatus.forEach(item=>item.checks.textContent='Checks: checking…');}
        if(to===7){groups.publish.labels[0].textContent='g1 pending';groups.publish.labels[0].setAttribute('font-size','11');groups.publish.labels[1].textContent='A@i · B@i';groups.publish.labels[1].setAttribute('font-size','10');}
        if(to===1)for(const item of localShards)item.group.style.opacity=String(progress);
          if(to===8)for(const item of localShards)item.group.style.opacity=String(1-progress);
          if(to===4||to===5){const rank=to===4?0:1;receipts[rank].progress.setAttribute('width',String(92*progress));rankStatus[rank].fill.style.width=`${100*progress}%`;}
          if(to===6)rankStatus.forEach(item=>item.checks.style.opacity=String(.4+.6*progress));
          for(const {packet}of packets){const q=Math.max(0,(progress-.4)/.6),x=progress<.4?294:294+81*q,y=progress<.4?126+17*progress/.4:143+28*q;packet.setAttribute('transform',`translate(${x},${y})`);}
        });
      },
    });
    return{pause:()=>player.pause(),destroy:()=>{stageNode?.removeEventListener('scroll',keepLabels);observer?.disconnect();player.destroy();}};
  };
})();
