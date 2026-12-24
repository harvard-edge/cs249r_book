/* Original-artwork mechanism. Shared player owns the pausable clock. */
(() => {'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-05-action-taps"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),ns='http://www.w3.org/2000/svg';
 const originalView=svg.getAttribute('viewBox');if(originalView!=="0 0 680 340")throw Error('Original geometry changed; retain Diagram for review');
 root.classList.add("mlsys-original-v4-05-action-taps");
 const canvas=document.createElement('div');canvas.className='v4b-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original artwork. Scroll to inspect; Expand opens a larger view.');canvas.append(svg);
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"Why keep Asked, Mapped, Allowed, and Done?");
 const overlay=document.createElementNS(ns,'g');svg.append(overlay);{const vb=svg.viewBox.baseVal,_fg=document.createElementNS(ns,'path');_fg.setAttribute('d',`M${(vb.x+vb.width*.08).toFixed(1)},${(vb.y+vb.height*.08).toFixed(1)}h${(vb.width*.84).toFixed(1)}v${(vb.height*.84).toFixed(1)}h-${(vb.width*.84).toFixed(1)}z`);_fg.setAttribute('fill','none');_fg.setAttribute('stroke','none');_fg.setAttribute('data-mlsys-focus','');overlay.append(_fg);}
 const add=(tag,attrs={},text)=>{const el=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;overlay.append(el);return el;};
 const readout=document.createElement('p');readout.className='v4b-readout';readout.setAttribute('aria-live','off');
 const equation=document.createElement('p');equation.className='v4b-equation';
 const note=document.createElement('p');note.className='v4b-note';note.textContent='Scroll the original artwork to inspect labels, or use Expand. Playback duration is illustrative.';
 const width=+originalView.split(' ')[2],height=+originalView.split(' ')[3];
 // Keep the endpoint in view when Expand or rotation changes the artwork scale.
 // Scrolling alone does not trigger this observer, so manual inspection persists.
 let focus=null,resizeFrame=0,disposed=false;
 function recenter(){if(!focus||disposed)return;const scale=svg.getBoundingClientRect().width/width;canvas.scrollLeft=canvas.scrollWidth>canvas.clientWidth+2?Math.max(0,focus[0]*scale-canvas.clientWidth/2):0;canvas.scrollTop=canvas.scrollHeight>canvas.clientHeight+2?Math.max(0,focus[1]*scale-canvas.clientHeight/2):0;}
 function follow(x,y){focus=[x,y];recenter();}
 const cameraResize=typeof ResizeObserver==='function'?new ResizeObserver(()=>{if(!disposed&&!resizeFrame)resizeFrame=requestAnimationFrame(()=>{resizeFrame=0;recenter();});}):null;
 cameraResize?.observe(canvas);cameraResize?.observe(svg);
 function mount(stage,details){if(!canvas.isConnected)stage.append(canvas,note);if(!readout.isConnected)details.append(readout,equation);}
 function dot(x,y,color='#007A87',r=5){return add('circle',{cx:x,cy:y,r,fill:color,stroke:'#fff','stroke-width':r/3,'data-motion-object':'true'});}
 function route(token,points,p){const lens=points.slice(1).map((b,i)=>Math.hypot(b[0]-points[i][0],b[1]-points[i][1]));let rem=p*lens.reduce((a,b)=>a+b,0),j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1,a=points[j],b=points[j+1];token.setAttribute('cx',a[0]+(b[0]-a[0])*q);token.setAttribute('cy',a[1]+(b[1]-a[1])*q);}
 
 const boxes=[...svg.querySelectorAll('rect')];const by=(x,y)=>boxes.find(e=>+e.getAttribute('x')===x&&+e.getAttribute('y')===y);
 const blocks=[by(28,72),by(152,72),by(364,72),by(528,160),by(528,222)],drivesBox=by(528,72),logBox=by(16,300);
 if(blocks.some(x=>!x))throw Error('Action-tap objects changed');
 logBox?.setAttribute('data-mlsys-keep','');
 const taps=[[131,95],[272,95],[499,95],[594,262]];
 const values=['request +1.0','mapped +0.8','allowed +0.4','0.0 motion, current flows'];
 const log=svg.querySelector('text[x="338"][y="318"]');if(!log)throw Error('Log geometry changed');log.setAttribute('y','310');log.setAttribute('font-size','8.2');
 const cells=[131,272,499,594].map(x=>add('text',{x,y:323,'text-anchor':'middle','font-size':9.2,'font-weight':'700',fill:'#1A202C'},'–'));
 const moving=dot(131,95,'#B87333',5),copy=dot(131,95,'#007A87',4);
 const steps=[
 ['One admitted command, four distinct taps','On the application processor, the policy or operator block prepares a command before any of the 4 taps are written to the hardware-synchronized telemetry log.'],
 ['Record the request','Tap 1 logs the raw request a_req = +1.0 in native operator coordinates before kinematic mapping; this unvalidated proposal carries no actuation permission.'],
 ['Map the command','Kinematic mapping transforms the request into the joint command interface and logs Tap 2 as a_cmd = +0.8 before the command crosses the proposal boundary over the black-channel link.'],
 ['Enforce a clamp','On the discrete safety MCU, the 1 kHz permission path applies velocity and barrier limits, clamps +0.8 to +0.4, and logs the result at Tap 3 (a_enf = +0.4) along with the intervention.'],
 ['Apply the admitted command','The admitted command a_enf = +0.4 drives the motor current loops and applies effort to the physical plant, where the latch strike plate resists motion.'],
 ['Measure the stalled plant','Tap 4 (a_meas) records motion from joint encoders and motor current from current shunts over Δt. Contact stalls the joint, so motion is 0.0 while the motor draws current to maintain holding torque.'],
 ['Keep the full tuple','The log retains all 4 taps. The choice of training label determines what the model learns to imitate. Using the raw request (+1.0) as the label teaches the model to repeat a demand the safety MCU clamped. Using motion alone (0.0) treats a stall as a stop command.']
 ].map(([label,description])=>({label,description}));
 // Center the marker on the shaft between the Drives box and the Plant arrowhead.
 const endpoints=[[131,95],[131,95],[272,95],[499,95],[594,133],[594,262],[594,262]];
 const routes={2:[[131,95],[272,95]],3:[[272,95],[499,95]],4:[endpoints[3],[594,95],endpoints[4]],5:[endpoints[4],endpoints[5]]};
 const stepReadouts=[
  'Log tuple [a_req, a_cmd, a_enf, a_meas] = [–, –, –, –] · Active block: Policy or operator (Application processor).',
  'Log tuple [a_req, a_cmd, a_enf, a_meas] = [+1.0, –, –, –] · Tap 1 (Asked) recorded in user space; no actuation authority.',
  'Log tuple [a_req, a_cmd, a_enf, a_meas] = [+1.0, +0.8, –, –] · Tap 2 (Mapped) recorded after inverse-kinematics retargeting.',
  'Log tuple [a_req, a_cmd, a_enf, a_meas] = [+1.0, +0.8, +0.4, –] · Tap 3 (Allowed) recorded on 1 kHz safety MCU after clamping +0.8 → +0.4.',
  'Log tuple [a_req, a_cmd, a_enf, a_meas] = [+1.0, +0.8, +0.4, –] · Admitted +0.4 delivered to drives and plant against latch contact.',
  'Log tuple [a_req, a_cmd, a_enf, a_meas] = [+1.0, +0.8, +0.4, (0.0 motion, holding current)] · At Tap 4 (Done), the encoders detect no motion while the shunts detect motor current.',
  'Log tuple [a_req, a_cmd, a_enf, a_meas] = [+1.0, +0.8, +0.4, (0.0 motion, holding current)] · Complete PTP-synchronized record preserves intervention and stall attribution.'
 ];
 function frame(i,p=1){
  const known=[i>=1,i>=2,i>=3,i>=5];cells.forEach((el,j)=>{el.textContent=known[j]?values[j]:'–';el.setAttribute('fill',i===6?'#007A87':'#1A202C');});
  blocks.forEach(el=>el.classList.remove('v4b-active'));if(drivesBox)drivesBox.classList.toggle('v4b-active',i===4);const b=[0,0,1,2,3,4,4][i];blocks[b].classList.add('v4b-active');
  if(logBox){logBox.classList.toggle('v4b-active',i===6);logBox.setAttribute('stroke',i===6?'#007A87':'#4A5568');}
  moving.setAttribute('cx',endpoints[i][0]);moving.setAttribute('cy',endpoints[i][1]);copy.style.display='none';
  root.dataset.tapStep=String(i);root.dataset.logged=known.map((v,j)=>v?j+1:null).filter(Boolean).join(',');root.dataset.request='1';root.dataset.mapped='0.8';root.dataset.enforced='0.4';root.dataset.measured=i>=5?'0':'pending';root.dataset.current=i>=5?'holding':'pending';
  readout.textContent=stepReadouts[i];
  equation.textContent='Normalized example: request +1.0 → mapping +0.8 → clamp +0.4 → motion 0.0 with holding current. The arrows show the sequence of events and do not represent unit conversions.';
 }
 // The shared player writes plain-text narration immediately after render returns.
 function formatTapSymbol(){
  const paragraph=root.querySelector('.mlsys-original-narration p');
  const match=paragraph?.textContent.match(/\ba_(req|cmd|enf|meas)\b/);
  if(!match)return;
  const sub=document.createElement('sub');sub.textContent=match[1];
  paragraph.replaceChildren(match.input.slice(0,match.index+1),sub,match.input.slice(match.index+match[0].length));
 }
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);mount(stage,details);frame(i);follow(...endpoints[i]);queueMicrotask(formatTapSymbol);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const r=routes[to];const tap=to===1?0:to===2?1:to===3?2:to===5?3:null;
  onFrame(p=>{if(r)route(moving,r,p);if(tap!==null){copy.style.display='';route(copy,[taps[tap],[taps[tap][0],298]],p);}
   root.dataset.animationProgress=String(p);});
 }

 const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:'Follow one command across 4 telemetry taps as mapping scales +1.0 to +0.8, the 1 kHz permission path clamps the command to +0.4, and contact stalls the joint while motor current continues to flow.',title:"Why keep Asked, Mapped, Allowed, and Done?",scope:"Four-stream action tap tuple (a_req, a_cmd, a_enf, a_meas) across the unprivileged Linux application processor and the 1 kHz discrete safety MCU over a black-channel link. The example uses normalized values for the request (+1.0), mapped command (+0.8), clamped command (+0.4), and measured velocity (0.0). Tap 4 also records motor current, which persists as the joint stalls against the latch.",steps,render,transition});
 const destroy=player.destroy;player.destroy=()=>{disposed=true;cameraResize?.disconnect();cancelAnimationFrame(resizeFrame);destroy();};return player;
};})();
