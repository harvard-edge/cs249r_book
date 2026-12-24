/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v2-attestation-key-release"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v2-attestation-key-release");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"What gates checkpoint-key delivery before a restarted node rejoins training?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 add('path',{d:`M${(vb.x+W*.08).toFixed(1)},${(vb.y+H*.08).toFixed(1)}h${(W*.84).toFixed(1)}v${(H*.84).toFixed(1)}h-${(W*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''});
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const evidenceLabel=document.createElement('label');
 evidenceLabel.append(document.createTextNode('Evidence signed for '));
 const evidence=document.createElement('select');
 evidence.dataset.attestationEvidence='';
 for(const [value,label] of [['fresh','Current challenge'],['stale','Earlier challenge']]){
  const option=document.createElement('option');
  option.value=value;
  option.textContent=label;
  evidence.append(option);
 }
 evidenceLabel.append(evidence);
 const stages=[
  ['Challenge the restarted node','The verifier issues a fresh nonce. The restarted node is still outside the active collective.'],
  ['Return signed measurements','The node returns authenticated measurements bound to the current challenge.','The node returns authenticated measurements bound to an earlier challenge. The signature can be valid even though the nonce is stale.'],
  ['Appraise the evidence','The verifier checks the signature, challenge binding, and approved image digests. All checks pass, so it authorizes the key service.','The nonce does not match the current challenge. The verifier rejects the evidence and sends no authorization to the key service.'],
  ['Check key delivery','The authorized key service delivers the wrapped checkpoint key to the node over a protected channel.','The key service has no authorization and withholds the wrapped key.'],
  ['Check local restoration','The node uses the key to decrypt and load its shard of the 2.45 TB training checkpoint. Collective admission waits for restoration.','The node cannot decrypt its checkpoint shard. Restoration remains blocked.'],
  ['Check collective admission','Restoration is complete. The node rejoins the collective and can resume synchronized training. Re-admission adds delay on top of the restart time and lost work.','The node remains outside the collective. Recovery requires a new successful appraisal before the key can be released.']
 ];
 const steps=stages.map(([label,valid,rejected])=>({
  label,get description(){return evidence.value==='stale'&&rejected?rejected:valid;}
 }));
 const approvalPath=svg.querySelector('path[d="M250,230 H420"]');
 const keyPath=svg.querySelector('path[d="M420,290 H80"]');
 const rejoinPath=svg.querySelector('path[d="M80,410 H590"]');
 const approvalText=svg.querySelector('text[x="335"][y="216"]');
 const keyText=svg.querySelector('text[x="250"][y="276"]');
 const restoreBox=svg.querySelector('rect[x="20"][y="325"]');
 const restoreText=svg.querySelector('text[x="80"][y="350"]');
 const rejoinText=svg.querySelector('text[x="335"][y="396"]');
 const memberText=svg.querySelector('text[x="590"][y="365"]');
 const memberDetail=svg.querySelector('text[x="590"][y="383"]');
 const actions=[
  [svg.querySelector('path[d="M250,110 H80"]'),svg.querySelector('text[x="165"][y="96"]')],
  [svg.querySelector('path[d="M80,170 H250"]'),svg.querySelector('text[x="165"][y="156"]')],
  [approvalPath,approvalText],[keyPath,keyText],[restoreBox,restoreText],[rejoinPath,rejoinText]
 ];
 for(const [shape,label] of actions){
  if(shape===restoreBox)continue;
  label.classList.add('message-label');
  label.previousElementSibling.classList.add('message-background');
 }
 const cols=[15,185,355,525].map(x=>add('rect',{x:x-2,y:18,width:134,height:39,rx:5,fill:'#7C3AED','fill-opacity':'.10',stroke:'#7C3AED','stroke-width':2,visibility:'hidden'}));
 const restoreHi=add('rect',{x:18,y:323,width:124,height:44,rx:5,fill:'#16A34A','fill-opacity':'.14',stroke:'#16A34A','stroke-width':2.2,visibility:'hidden'});
 // Reserve a separate status row below the lifelines, which end at y=425.
 svg.setAttribute('viewBox',`${vb.x} ${vb.y} ${W} 485`);
 svg.querySelector('rect[width="680"][height="450"]').setAttribute('height',485);
 const gateBadge=add('text',{x:340,y:461,'text-anchor':'middle','font-size':11,'font-weight':'700',fill:'#7C3AED','data-mlsys-keep':''},'');
 const msg=add('circle',{r:6.5,fill:'#7C3AED',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const segs=[
  [[250,110],[80,110]],
  [[80,170],[250,170]],
  [[250,230],[420,230]],
  [[420,290],[80,290]],
  [[80,290],[80,345]],
  [[80,410],[590,410]]
 ];
 const activeCols=[[1,0],[0,1],[1,2],[2,0],[0],[0,3]];
 const validBadges=[
  'Nonce issued · awaiting evidence','Signed evidence returned','Appraisal passed · release authorized',
  'Protected key delivered','Restoring checkpoint shard','Node admitted'
 ];
 const deniedBadges=[
  'Nonce issued · awaiting evidence','Signed evidence from earlier challenge','Appraisal rejected · stale nonce',
  'Key withheld','Restore blocked','Node remains outside collective'
 ];
 let currentStep=0;
 function paint(from,to,p){
  const idx=p<1?from:to;
  const stale=evidence.value==='stale';
  const denied=stale&&idx>=2;
  const released=!stale&&idx>=3;
  const admitted=!stale&&idx===5;
  const moving=from!==to&&p<1&&!(stale&&to>=2);
  const active=denied?[idx===2?1:idx===3?2:idx===4?0:3]:activeCols[idx];
  cols.forEach((c,k)=>{
   c.setAttribute('visibility',active.includes(k)?'visible':'hidden');
   c.setAttribute('stroke',denied?'#b91c1c':'#7C3AED');
  });
  actions.forEach(([shape,label],i)=>{
   const blocked=denied&&i>=2;
   const current=i===idx&&!blocked;
   const muted=i>idx&&!blocked;
   if(shape===restoreBox){
    // Keep the fill opaque so the lifeline never crosses the label.
    shape.style.strokeOpacity=muted?'0.25':'1';
    shape.setAttribute('fill',blocked?'#fef2f2':muted?'#f6fef9':'#dcfce7');
   }else{
    shape.style.opacity=blocked?'0.18':muted?'0.25':'1';
    shape.style.strokeWidth=current?'2.8':'';
   }
   label.style.opacity=muted?'0.35':'1';
   label.classList.toggle('current-action',current);
  });
  restoreBox.classList.toggle('restore-blocked',denied);
  restoreText.classList.toggle('restore-blocked',denied);
  restoreBox.setAttribute('stroke',denied?'#b91c1c':'#16a34a');
  for(const label of [approvalText,keyText,restoreText,rejoinText]){
   label.style.setProperty('fill',denied?'#991b1b':label.getAttribute('fill'),'important');
  }
  approvalText.textContent=denied?'Approval withheld':'Policy approval';
  keyText.textContent=denied?'Key withheld':'Checkpoint key';
  restoreText.textContent=denied?'Restore blocked':'Restore';
  rejoinText.textContent=denied?'Rejoin blocked':'Rejoin';
  memberText.textContent=admitted?'Admitted':'Not admitted';
  memberDetail.textContent=admitted?'after restore':denied?'appraisal failed':'until restore';
  restoreHi.setAttribute('visibility',idx===4&&!denied?'visible':'hidden');
  const s=from!==to?segs[to]:segs[idx],q=from!==to?p:1,[x,y]=routePt(s,q);
  msg.setAttribute('visibility',moving?'visible':'hidden');
  msg.setAttribute('cx',x);msg.setAttribute('cy',y);
  msg.setAttribute('fill',idx>=4?'#16A34A':idx===3?'#1F407A':'#7C3AED');
  gateBadge.style.setProperty('fill',denied?'#b91c1c':idx>=4?'#166534':'#7C3AED','important');
  gateBadge.textContent=(stale?deniedBadges:validBadges)[idx];
  readout.textContent = 'Key ' + (released ? 'released' : 'withheld') +
    ' · node ' + (admitted ? 'admitted' : 'outside collective');
  invariant.textContent='A fresh successful appraisal authorizes protected key delivery. The node must restore its state before it rejoins.';
  root.dataset.values=JSON.stringify({step:idx,evidence:evidence.value,ckpt_tb:2.45,key_released:released,admitted});
 }

 const player=window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',viewControls:evidenceLabel,
  title:"What gates checkpoint-key delivery before a restarted node rejoins training?",
  intro:"Choose which challenge the evidence was signed for and predict whether the node will receive the key and rejoin the collective.",
  scope:"The verifier checks a signed challenge response against its admission policy. The reference checkpoint totals 2.45 TB across the model (175 billion parameters × 14 bytes per parameter). Each node restores a shard. Vertical position gives causal order.",
  steps,
  render(i,{stage,details}){currentStep=i;if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
 root.querySelector('.mlsys-original-details-summary').textContent='Inspect the admission rule';
 evidence.addEventListener('change',()=>player.go(currentStep));
 return player;
};})();
