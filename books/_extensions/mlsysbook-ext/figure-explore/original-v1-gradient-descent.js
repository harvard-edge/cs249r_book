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
  description=`Both pointers start at w = ${fmt(left.weight)}. The dashed tangent has slope ${fmt(left.gradient)}, so the first update moves both weights to the right. The learning rates are ${fmt(D.rates[0])} on the left and ${fmt(D.rates[1])} on the right.`;
 }else if(i===1){
  description=`The green point moves toward the minimum at w = ${minimum} and stops at ${fmt(left.weight)}. The red point crosses the minimum and lands at ${fmt(right.weight)}. The slope there is positive, so its next update moves left.`;
 }else if(i===2){
  description=`The red point crosses back to w = ${fmt(right.weight)}. It lands a little lower on the curve than on its previous step, so the loss falls even as the weight changes direction. The green point stays on the same side of the minimum at w = ${fmt(left.weight)}.`;
 }else if(i===D.steps){
  const remaining=D.rows.map(rows=>Math.abs((rows[1].weight-D.minimum)/(rows[0].weight-D.minimum)));
  description=`Each green step leaves ${fmt(remaining[0]*100)}% of the preceding distance to the minimum. Each red step crosses to the other side with ${fmt(remaining[1]*100)}% of that distance still to go. After ${D.steps} updates the losses are ${fmt(left.loss)} and ${fmt(right.loss)}, respectively.`;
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
 root.classList.add(NAME);const art=verifiedArtwork.cloneNode(true);art.removeAttribute('width');art.removeAttribute('height');art.setAttribute('role','img');art.setAttribute('aria-label','Original two-panel quadratic loss plot. Downward pointers identify the current weight in each learning-rate trace.');
 const overlay=node('g');art.append(overlay);
 const badges=[],badgeBoxes=[];
 const pointers=[0,1].map(p=>{const g=node('g'),box=node('rect',{x:-240,y:-245,width:480,height:96,rx:16,fill:'#ffffff','fill-opacity':.95,stroke:COLORS[p],'stroke-width':6}),badge=node('text',{x:0,y:-180,'text-anchor':'middle','font-family':'sans-serif','font-size':62,'font-weight':'700',fill:COLORS[p]},'');badges.push(badge);badgeBoxes.push(box);g.append(node('circle',{cx:0,cy:0,r:26,fill:'none',stroke:'#fff','stroke-width':15,'data-mlsys-focus':''}),node('circle',{cx:0,cy:0,r:24,fill:'none',stroke:COLORS[p],'stroke-width':9}),node('path',{d:'M0 -130 V-28 M-30 -58 L0 -28 L30 -58',fill:'none',stroke:'#fff','stroke-width':24,'stroke-linejoin':'round'}),node('path',{d:'M0 -130 V-28 M-30 -58 L0 -28 L30 -58',fill:'none',stroke:COLORS[p],'stroke-width':14,'stroke-linejoin':'round'}),box,badge);overlay.append(g);return g;});
 const frame=document.createElement('div');frame.className='gd-source';frame.append(art);
 const label=document.createElement('label');label.className='gd-view';label.append('Diagram view ');const view=document.createElement('select');view.setAttribute('aria-label','Diagram view');[['whole','Both panels'],['left','Left panel'],['right','Right panel']].forEach(([value,title])=>view.append(new Option(title,value)));view.value=matchMedia('(max-width:600px)').matches?'left':'whole';label.append(view);
 function layout(){art.setAttribute('viewBox',view.value==='left'?`0 0 1968 ${D.height}`:view.value==='right'?`1968 0 1692 ${D.height}`:`0 0 ${D.width} ${D.height}`);pointers.forEach((g,p)=>{g.style.display=view.value==='whole'||(view.value==='left'?p===0:p===1)?'':'none';});}
 view.addEventListener('change',layout);layout();
 const ledger=document.createElement('div');ledger.className='gd-ledger';
 const cards=[0,1].map(p=>{const card=document.createElement('section'),heading=document.createElement('strong'),body=document.createElement('p');heading.textContent=`${p?'Right':'Left'} · learning rate ${fmt(D.rates[p])}`;card.append(heading,body);ledger.append(card);return body;});
 const note=document.createElement('p');note.className='gd-note';note.textContent='Pointers mark committed weights. During a move they follow the printed arrows; intermediate positions are not additional optimizer states. The complete original trace stays visible for comparison.';
 // Keep each label inside its panel. At the shared start, the left label goes below the legend.
 function labelOffset(p,index){if(!p&&!index)return[430,462];const row=D.rows[p][index],x=point(p,row.weight,row.loss)[0],minX=p?2240:590,maxX=p?3380:1680;return[x<minX?minX-x:x>maxX?maxX-x:0,0];}
 function placeLabel(p,[dx,dy]){badgeBoxes[p].setAttribute('x',-240+dx);badgeBoxes[p].setAttribute('y',-245+dy);badges[p].setAttribute('x',dx);badges[p].setAttribute('y',-180+dy);}
 function paint(index){pointers.forEach((g,p)=>{const row=D.rows[p][index],[x,y]=point(p,row.weight,row.loss);g.setAttribute('transform',`translate(${x} ${y})`);placeLabel(p,labelOffset(p,index));badges[p].textContent=`w = ${fmt(row.weight)}`;});}
 function render(i,{stage,details}){if(!stage.contains(frame))stage.append(frame);if(!details.contains(ledger))details.append(ledger,note);paint(i);cards.forEach((body,p)=>{const row=D.rows[p][i],previous=D.rows[p][Math.max(0,i-1)];body.textContent=i?`Update: ${fmt(previous.weight)} − ${fmt(D.rates[p])} × (${fmt(previous.gradient)}) ≈ ${fmt(row.weight)}. Loss: ${fmt(row.loss)}. New slope: ${fmt(row.gradient)}.`:`Weight: ${fmt(row.weight)}. Loss: ${fmt(row.loss)}. Slope: ${fmt(row.gradient)}.`;});root.dataset.ledger=JSON.stringify({step:i,rows:D.rows.map(rows=>rows[i])});}
 return window.MLSysOriginalPlayer.create({root,outer,layout:'compact',intro:'Follow 6 weight updates from w = -1.2 on the quadratic loss curve and compare learning rates 0.3 and 0.97.',title:'Why does the larger step make slower progress?',scope:'Same illustrative quadratic, starting weight, learning rates, and six updates as the original plot. Exact values come from its chapter calculation. This is an optimizer example, not a measured training trace or execution-time model.',viewControls:label,steps:states,render,transition:({from,to,onFrame})=>onFrame(t=>pointers.forEach((g,p)=>{const a=D.rows[p][from],b=D.rows[p][to],start=point(p,a.weight,a.loss),end=point(p,b.weight,b.loss);g.setAttribute('transform',`translate(${start[0]+t*(end[0]-start[0])} ${start[1]+t*(end[1]-start[1])})`);const u=labelOffset(p,from),v=labelOffset(p,to);const rise=u[1]===v[1]?t:Math.min(1,2*t),slide=u[1]===v[1]?t:Math.max(0,2*t-1);placeLabel(p,[u[0]+slide*(v[0]-u[0]),u[1]+rise*(v[1]-u[1])]);} ))});
};})();
