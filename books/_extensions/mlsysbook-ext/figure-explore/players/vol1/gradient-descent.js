/* Exact original loss plot; pointers follow its authored optimizer iterates. */
(()=>{'use strict';
const NAME='original-v1-gradient-descent',NS='http://www.w3.org/2000/svg';
// BEGIN calc.py output
const D={"minimum":2.0,"curvature":1.0,"rates":[0.3,0.97],"rows":[[{"weight":-1.2,"loss":10.240000000000002,"gradient":-6.4,"delta":1.92},{"weight":0.72,"loss":1.6384,"gradient":-2.56,"delta":0.768},{"weight":1.488,"loss":0.262144,"gradient":-1.024,"delta":0.3072},{"weight":1.7952,"loss":0.041943040000000036,"gradient":-0.4096000000000002,"delta":0.12288000000000004},{"weight":1.91808,"loss":0.0067108863999999985,"gradient":-0.16383999999999999,"delta":0.049151999999999994},{"weight":1.967232,"loss":0.001073741823999994,"gradient":-0.06553599999999982,"delta":0.019660799999999944},{"weight":1.9868928000000001,"loss":0.00017179869183999672,"gradient":-0.02621439999999975,"delta":0.007864319999999925}],[{"weight":-1.2,"loss":10.240000000000002,"gradient":-6.4,"delta":6.208},{"weight":5.008,"loss":9.048064,"gradient":6.016,"delta":-5.83552},{"weight":-0.8275199999999998,"loss":7.994869350399999,"gradient":-5.65504,"delta":5.485388799999999},{"weight":4.657868799999999,"loss":7.064266558013436,"gradient":5.3157375999999985,"delta":-5.1562654719999985},{"weight":-0.49839667199999926,"loss":6.241985930660672,"gradient":-4.9967933439999985,"delta":4.846889543679999},{"weight":4.3484928716799995,"loss":5.515418768331771,"gradient":4.696985743359999,"delta":-4.556076171059199},{"weight":-0.20758329937919928,"loss":4.873424023697951,"gradient":-4.415166598758399,"delta":4.282711600795646}]],"steps":6,"width":3660,"height":2148,"axes":[[335,188,1908,1821],[2027,188,3600,1821]],"xlim":[-1.8,5.8],"ylim":[0,12]};
// END calc.py output
const COLORS=['#008f45','#c91d32'];
const fmt=x=>Math.abs(x)<.0001?x.toExponential(2):Number(x.toFixed(4)).toString();
const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;};
const point=(panel,w,loss)=>{const [x0,y0,x1,y1]=D.axes[panel];return [x0+(w-D.xlim[0])/(D.xlim[1]-D.xlim[0])*(x1-x0),y1-loss/D.ylim[1]*(y1-y0)];};
const states=D.rows[0].map((left,i)=>{
 const right=D.rows[1][i],minimum=fmt(D.minimum);
 let description;
 if(i===0){
  description=`Both pointers start at w = ${fmt(left.weight)}. The dashed tangent has slope ${fmt(left.gradient)}, so the first update moves both weights to the right. The learning rate is ${fmt(D.rates[0])} for the green weight and ${fmt(D.rates[1])} for the red weight.`;
 }else if(i===1){
  description=`The green point moves toward the minimum at w = ${minimum} and stops at ${fmt(left.weight)}. The red point crosses the minimum and lands at ${fmt(right.weight)}. The slope there is positive, so its next update moves left.`;
 }else if(i===2){
  description=`The red point crosses back to w = ${fmt(right.weight)}. It lands a little lower on the curve than on its previous step, so the loss falls even as the weight changes direction. The green point moves to w = ${fmt(left.weight)} and stays to the left of the minimum at w = ${minimum}.`;
 }else if(i===D.steps){
  const remaining=D.rows.map(rows=>Math.abs((rows[1].weight-D.minimum)/(rows[0].weight-D.minimum)));
  const limit=1/D.curvature;
  description=`Each green step leaves ${fmt(remaining[0]*100)}% of the preceding distance to the minimum. Each red step crosses to the other side with ${fmt(remaining[1]*100)}% of that distance still to go. After ${D.steps} updates the losses are ${fmt(left.loss)} and ${fmt(right.loss)}, respectively. At a learning rate of ${fmt(limit)}, the weight would oscillate at a fixed distance from the minimum. Above that rate, the loss diverges.`;
 }else{
  const nextDirection=right.gradient>0?'left':'right';
  description=`At w = ${fmt(left.weight)}, the green point is on a flatter part of the curve, so its next step shrinks. The red point lands at w = ${fmt(right.weight)}. Its slope of ${fmt(right.gradient)} sends the next update ${nextDirection}.`;
 }
 return {label:i?`Update ${i}`:'Same starting weight',description};
});
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons[NAME]=async(root,{outer,verifiedArtwork})=>{
 if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified loss plot and shared player required');
 if(verifiedArtwork.dataset.mlsysArtworkKind!=='png'||verifiedArtwork.getAttribute('viewBox')!==`0 0 ${D.width} ${D.height}`)throw Error('Loss plot geometry changed; review pixel mapping');
 root.classList.add(NAME);const art=verifiedArtwork.cloneNode(true);art.removeAttribute('width');art.removeAttribute('height');art.setAttribute('role','img');art.setAttribute('aria-label','Original two-panel quadratic loss plot. Pointers identify the current weight in each learning-rate trace.');
 // Split in the gutter. The strip before the left tick marks contains the shared Loss scale.
 const split=Math.round((D.axes[0][2]+D.axes[1][0])/2),stride=D.axes[1][0]-D.axes[0][0];
 const image=art.querySelector('image');
 function crop(x,width){
  const panel=node('svg',{x,y:0,width,height:D.height,viewBox:`${x} 0 ${width} ${D.height}`,overflow:'hidden'});
  panel.append(image.cloneNode(true));
  return panel;
 }
 const left=crop(0,split),right=crop(split,D.width-split),scale=crop(0,split-stride);
 scale.setAttribute('x',stride);
 const pair=node('g');
 pair.append(scale,right);
 art.replaceChildren(left,pair);
 const pointers=[left,right].map((panel,p)=>{
  const g=node('g'),color=COLORS[p];
  const box=node('rect',{y:-48,height:96,rx:16,fill:'#ffffff','fill-opacity':.95,stroke:color,'stroke-width':6});
  const badge=node('text',{x:0,y:17,'text-anchor':'middle','font-family':'sans-serif','font-size':62,'font-weight':'700',fill:color});
  const label=node('g');
  label.append(box,badge);
  const arrow=node('g',{fill:'none','stroke-linejoin':'round'});
  arrow.append(node('path',{stroke:'#fff','stroke-width':24}),node('path',{stroke:color,'stroke-width':14}));
  g.append(node('circle',{cx:0,cy:0,r:26,fill:'none',stroke:'#fff','stroke-width':15,'data-mlsys-focus':''}),
   node('circle',{cx:0,cy:0,r:24,fill:'none',stroke:color,'stroke-width':9}),arrow,label);
  panel.append(g);
  return {g,arrow,label,box,badge};
 });
 const frame=document.createElement('div');frame.className='gd-source';frame.append(art);
 const label=document.createElement('label');label.className='gd-view';label.append('Diagram view ');const view=document.createElement('select');view.setAttribute('aria-label','Diagram view');[['whole','Both panels'],['left','Left panel'],['right','Right panel']].forEach(([value,title])=>view.append(new Option(title,value)));view.value='whole';label.append(view);
 const phone=matchMedia('(max-width:600px)');
 function layout(){
  const both=view.value==='whole',stack=both&&phone.matches;
  frame.classList.toggle('gd-single',!both);
  frame.toggleAttribute('data-mlsys-keep',!both||stack);
  left.style.display=view.value==='right'?'none':'';
  pair.style.display=view.value==='left'?'none':'';
  scale.style.display=both&&!stack?'none':'';
  pair.setAttribute('transform',stack?`translate(${-stride} ${D.height})`:'translate(0 0)');
  art.setAttribute('viewBox',[
   view.value==='right'?stride:0,0,both&&!stack?D.width:split,stack?2*D.height:D.height
  ].join(' '));
 }
 view.addEventListener('change',layout);layout();
 const ledger=document.createElement('div');ledger.className='gd-ledger';
 const cards=[0,1].map(p=>{const card=document.createElement('section'),heading=document.createElement('strong'),body=document.createElement('p');heading.textContent=`${p?'Right':'Left'} · learning rate ${fmt(D.rates[p])}`;card.append(heading,body);ledger.append(card);return body;});
 const note=document.createElement('p');note.className='gd-note';note.textContent='Pointers mark committed weights. During a move they follow the printed arrows; intermediate positions are not additional optimizer states. The complete original trace stays visible for comparison.';
 // Coordinates relative to the current dot, in pixels of the reviewed plot.
 const down='M0 -130 V-28 M-30 -58 L0 -28 L30 -58';
 function callout(p,index){
  const row=D.rows[p][index],x=point(p,row.weight,row.loss)[0];
  // Turn below the legend before reaching the badge.
  if(!p&&!index)return [430,265,480,'M190 240 H109 V0 H28 M58 -30 L28 0 L58 30'];
  if(p&&row.weight<D.minimum){
   // Use the open wedges above the incoming arrows, then the bowl below the last one.
   if(index===D.steps)return [345,165,430,'M132 118 L24 24 M30 65 L24 24 L64 21'];
   return [285,index===2?-135:-110,430,'M74 -68 L20 -26 M23 -67 L20 -26 L60 -23'];
  }
  return [Math.min(0,(p?3380:1680)-x),-197,480,down];
 }
 function placeLabel(p,[dx,dy,width,path]){
  const {arrow,label,box}=pointers[p];
  box.setAttribute('x',-width/2);box.setAttribute('width',width);
  label.setAttribute('transform',`translate(${dx} ${dy})`);
  for(const line of arrow.children)line.setAttribute('d',path);
 }
 function paint(index){pointers.forEach(({g,badge},p)=>{
  const row=D.rows[p][index],[x,y]=point(p,row.weight,row.loss);
  g.setAttribute('transform',`translate(${x} ${y})`);
  placeLabel(p,callout(p,index));badge.textContent=`w = ${fmt(row.weight)}`;
 });}
 function render(i,{stage,details}){if(!stage.contains(frame))stage.append(frame);if(!details.contains(ledger))details.append(ledger,note);paint(i);cards.forEach((body,p)=>{const row=D.rows[p][i],previous=D.rows[p][Math.max(0,i-1)];body.textContent=i?`Update: ${fmt(previous.weight)} − ${fmt(D.rates[p])} × (${fmt(previous.gradient)}) ≈ ${fmt(row.weight)}. Loss: ${fmt(row.loss)}. New slope: ${fmt(row.gradient)}.`:`Weight: ${fmt(row.weight)}. Loss: ${fmt(row.loss)}. Slope: ${fmt(row.gradient)}.`;});root.dataset.ledger=JSON.stringify({step:i,rows:D.rows.map(rows=>rows[i])});}
 const player=window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Follow 6 weight updates from w = -1.2 on the quadratic loss curve and compare learning rates 0.3 and 0.97.',title:'Why does the larger step make slower progress?',scope:'Same illustrative quadratic, starting weight, learning rates, and six updates as the original plot. Exact values come from its chapter calculation. This is an optimizer example, not a measured training trace or execution-time model.',viewControls:label,steps:states,render,transition:({from,to,onFrame})=>onFrame(t=>pointers.forEach(({g},p)=>{
  const a=D.rows[p][from],b=D.rows[p][to],start=point(p,a.weight,a.loss),end=point(p,b.weight,b.loss);
  g.setAttribute('transform',`translate(${start[0]+t*(end[0]-start[0])} ${start[1]+t*(end[1]-start[1])})`);
  // Keep the committed value in its clear space as the pointer follows the trace.
  if(t>0&&(p||from===0)){
   const [dx,dy,width]=callout(p,from);
   placeLabel(p,[dx-t*(end[0]-start[0]),dy-t*(end[1]-start[1]),width,down]);
  }
 }))});
 phone.addEventListener('change',layout);
 const destroy=player.destroy;
 player.destroy=()=>{phone.removeEventListener('change',layout);destroy();};
 return player;
};})();
