(()=>{'use strict';const NAME="original-v3-block-diagonal-mask",NS='http://www.w3.org/2000/svg';const el=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n};window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons[NAME]=async(root,context)=>{if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified artwork and original player required');const art=context.verifiedArtwork.cloneNode(true);art.classList.add(NAME+'-art');const all=[...art.querySelectorAll('*')],rects=[...art.querySelectorAll('rect')],texts=[...art.querySelectorAll('text')];const layer=el('g');art.append(layer);let attached=false;const proof=document.createElement('p');proof.className=NAME+'-proof';function attach(stage,details){if(!attached){stage.classList.add(NAME+'-stage');stage.tabIndex=0;stage.append(art);details.append(proof);attached=true}layer.replaceChildren();root.dataset.animationProgress='0'}function state(value){root.dataset.originalState=JSON.stringify(value)}function marker(x,y,label){const g=el('g',{'data-motion-object':'true'});g.append(el('rect',{x:-25,y:-10,width:50,height:20,rx:3,fill:'#fff7ed',stroke:'#c2410c'}),el('text',{'text-anchor':'middle',y:4,'font-size':11,fill:'#7c2d12'},label));g.setAttribute('transform',`translate(${x},${y})`);layer.append(g);return g}const TITLE='Which values reach a query across a packed-example boundary?',INTRO='Compare ordinary causal and block-diagonal attention masks on query 6 across 4 steps to see how masking cross-example scores prevents value leakage.',SCOPE='An 8-token packed buffer containing example 1 (s1 = 5 tokens, indices 0..4, toy value V = 10) and example 2 (s2 = 3 tokens, indices 5..7, toy value V = 0) with cumulative boundary offsets [0, 5, 8]. The walkthrough inspects query 6 (the second token of example 2), where all permitted pre-softmax logits equal 0 and masked logits equal −∞.',steps=[
{label:'Ordinary causal scores',description:'In panel (a), row i = 6 (query 6, in example 2) permits every causal key j ≤ 6: keys 0 through 6 have logit 0, and key 7 is set to −∞. Because keys 0 through 4 belong to example 1 (red leak block), causality alone fails to isolate packed examples.'},
{label:'Ordinary attention mixes examples',description:'Applying softmax across row 6 in Panel (a) assigns equal probability 1/7 (approximately 0.1429) to each of the 7 permitted keys. Five example-1 tokens (V = 10) and two example-2 tokens (V = 0) mix into query 6, producing a contaminated weighted output of (5 × 10 + 2 × 0) / 7 = 50 / 7 ≈ 7.1429.'},
{label:'Block cross-example scores first',description:'In Panel (b), cumulative boundary offsets [0, s1, s1 + s2] = [0, 5, 8] restrict query 6 to keys inside [5, 8), setting all 5 cross-example logits (keys 0 through 4) to −∞ before softmax so only same-example causal keys 5 and 6 remain at logit 0.'},
{label:'Normalize the isolated row',description:'Applying softmax to the isolated row in Panel (b) assigns probability 1/2 = 0.50 to keys 5 and 6 and 0 to keys 0 through 4. Only example-2 values (V = 0) reach query 6, yielding the uncontaminated weighted output (2 × 0) / 2 = 0. The mask guarantees isolation; whether a kernel also skips the masked blocks depends on the implementation.'}];
art.setAttribute('viewBox','0 0 700 445');const base=art.querySelector('g[transform]'),cells=rects.filter(n=>+n.getAttribute('width')===26&&+n.getAttribute('height')===26),row=6,originalFills=cells.map(n=>n.getAttribute('fill'));if(cells.length!==128)throw Error('Mask grid changed');texts.filter(n=>n.textContent==='−∞'||n.textContent==='leak').forEach(n=>n.style.display='none');let resultText;

// The artwork translates both panels by (8, 6) and panel (b) by another 10 horizontally.
const phone = window.matchMedia('(max-width: 560px)');
const grids = rects.filter(n => +n.getAttribute('width') === 208);
const legend = rects.filter(n => +n.getAttribute('width') === 14);
const valuesY = 384, boxY = 394;
art.querySelector('rect').setAttribute('height', 445);
let activePanel = 0;
function framePanel(blocked) {
  activePanel = blocked ? 1 : 0;
  const left = 8 + activePanel * 340;
  art.setAttribute('viewBox', phone.matches ? `${left} 0 340 445` : '0 0 700 445');
  grids.forEach((grid, i) => grid.toggleAttribute('data-mlsys-focus', i === activePanel));
  // Wrap the existing swatches and their labels between the offsets and values.
  const positions = [[18,342], [200,342], [100,362]];
  legend.forEach((swatch, i) => {
    const [x,y] = positions[i];
    const dx = left + x - 8 - Number(swatch.getAttribute('x'));
    const dy = y - 354;
    for (const node of [swatch, swatch.nextElementSibling]) {
      node.setAttribute('data-mlsys-keep', '');
      if (phone.matches) node.setAttribute('transform', `translate(${dx},${dy})`);
      else node.removeAttribute('transform');
    }
  });
}
const reframe = () => framePanel(activePanel === 1);
phone.addEventListener('change', reframe);

function render(i,{stage,details}){attach(stage,details);framePanel(i>=2);art.querySelectorAll('[data-dynamic]').forEach(n=>n.remove());cells.forEach((n,j)=>{n.setAttribute('fill',originalFills[j]);n.style.opacity='1'});const blocked=i>=2,offset=blocked?64:0,normalized=i===1||i===3;const probs=Array.from({length:8},(_,j)=>j<=row&&(!blocked||j>=5)?1/(blocked?row-5+1:row+1):0),values=Array.from({length:8},(_,j)=>j<5?10:0),output=probs.reduce((a,p,j)=>a+p*values[j],0);for(let j=0;j<8;j++){const n=cells[offset+row*8+j];n.setAttribute('fill',j<=row&&(!blocked||j>=5)?j<5?'#fee2e2':'#dcfce7':'#f1f5f9');const t=el('text',{x:+n.getAttribute('x')+13,y:+n.getAttribute('y')+17,'text-anchor':'middle','font-size':10,fill:'#0f172a','data-dynamic':'true'},normalized?(probs[j]===0?'0':probs[j].toFixed(2)):j<=row&&(!blocked||j>=5)?'0':'−∞');n.parentNode.append(t)}const x=blocked?550:220;
const result = blocked ? String(output) : '≈ ' + output.toFixed(4);
layer.append(el('rect',{x:x-106,y:boxY,width:212,height:43,rx:3,fill:blocked?'#dcfce7':'#fee2e2',stroke:blocked?'#16a34a':'#dc2626','data-mlsys-keep':''}));
resultText=el('text',{x,y:boxY+18,'text-anchor':'middle','font-size':12,fill:'#0f172a'},'Query 6 output: '+(normalized?result:'not yet computed'));
layer.append(resultText,el('text',{x,y:boxY+35,'text-anchor':'middle','font-size':10,fill:'#475569'},normalized?'raw values × weight 1/'+(blocked?row-5+1:row+1):blocked?'only same-example keys admitted':'five cross-example keys admitted'));
if(normalized){
  const raw = el('g', {'font-size':11, 'data-mlsys-keep':''});
  raw.append(el('text', {x:cellCenter(blocked,0).x-21, y:valuesY, 'text-anchor':'end', fill:'#475569'}, 'values V'));
  for (let key = blocked ? 5 : 0; key <= row; key++) {
    raw.append(el('text', {x:cellCenter(blocked,key).x, y:valuesY, 'text-anchor':'middle',
      fill: key < 5 ? '#b91c1c' : '#15803d'}, String(values[key])));
  }
  layer.append(raw);
}
proof.textContent=normalized?'Row 6 softmax probabilities (rounded): ['+probs.map(p=>Number(p.toFixed(4))).join(', ')+'] (unrounded sum = '+probs.reduce((a,b)=>a+b,0).toFixed(4)+') | Value vector V = [10, 10, 10, 10, 10, 0, 0, 0] | Query 6 weighted output '+(blocked?'= ':'')+result+'.':blocked?'Panel (b) row 6 pre-softmax logits: [−∞, −∞, −∞, −∞, −∞, 0, 0, −∞] | Offsets [0, 5, 8] mask all 5 example-1 keys before softmax.':
'Panel (a) row 6 pre-softmax logits: [0, 0, 0, 0, 0, 0, 0, −∞] | 5 cross-example keys (j = 0..4, V = 10) in red leak block + 2 same-example keys (j = 5..6, V = 0) permitted.';state({query:row,masked:blocked,softmax:normalized,probabilities:normalized?probs:null,weightedOutput:normalized?output:null})}
function cellCenter(blocked, key) {
  const cell = cells[(blocked ? 64 : 0) + row * 8 + key];
  const b = cell.getBBox();
  const local = new DOMPoint(b.x + b.width / 2, b.y + b.height / 2);
  return local.matrixTransform(cell.getCTM()).matrixTransform(art.getCTM().inverse());
}
function valueToken(x,y,label){const g=el('g',{'data-motion-object':'true'});g.append(el('rect',{x:-8,y:-8,width:16,height:16,fill:label==='0'?'#e0f2fe':'#fee2e2',stroke:label==='0'?'#0284c7':'#b91c1c'}),el('text',{'text-anchor':'middle',y:3,'font-size':9,fill:label==='0'?'#0369a1':'#7f1d1d'},label));g.setAttribute('transform',`translate(${x},${y})`);layer.append(g);return g}
function transition({from,to,onFrame,stage}){const blocked=to>=2;framePanel(blocked);layer.replaceChildren();const x=blocked?550:220;layer.append(el('rect',{x:x-106,y:boxY,width:212,height:43,'data-mlsys-keep':'',fill:blocked?'#dcfce7':'#fee2e2',stroke:'#64748b'}));layer.append(el('text',{x,y:boxY+21,'text-anchor':'middle','font-size':12,fill:'#0f172a'},to===2?'Mask before softmax':'Query 6: awaiting values'));
const normalizing = to === 1 || to === 3;
const firstKey = to === 3 ? 5 : 0;
const lastKey = normalizing ? row : 4;
const carriers = [];
for (let key = firstKey; key <= lastKey; key++) {
  const start = cellCenter(blocked, key);
  const label = normalizing ? (key < 5 ? '10' : '0') : '×';
  const token = valueToken(start.x, start.y, label);
  const end = normalizing ? {x: start.x, y:valuesY-4} : start;
  carriers.push({token, start, end});
}
proof.textContent=to===2?'Cross-example values are blocked while scores become −∞. Softmax has not started.':'Each permitted key contributes its value with weight 1/'+(row-firstKey+1)+'. The zero values still count in the softmax denominator.';
onFrame(progress => {
  root.dataset.animationProgress = String(progress);
  for (const {token, start, end} of carriers) {
    const cx = start.x + (end.x - start.x) * progress;
    const cy = start.y + (end.y - start.y) * progress;
    token.setAttribute('transform', `translate(${cx},${cy})`);
  }
});}

const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,title:TITLE,intro:INTRO,layout:'compact',scope:SCOPE,steps,render,transition});return{pause:()=>player.pause(),destroy:()=>{phone.removeEventListener('change',reframe);player.destroy()}};};})();