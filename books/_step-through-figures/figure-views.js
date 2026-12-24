/* Shared, progressively enhanced views for one existing numbered figure. */
(()=>{
  'use strict';
  let serial=0;
  function enhance({figure,diagram,explore,initialView='diagram'}){
    if(!figure||!diagram||!explore||!figure.contains(diagram)||!figure.contains(explore))throw new Error('Figure views require two panels in one figure.');
    if(figure.dataset.figureViewsReady==='true')return;
    const prefix=(figure.id||figure.closest('[id]')?.id||'mlsys-figure')+'-views-'+(++serial);
    const views={diagram,explore};
    const tabs=document.createElement('div');
    tabs.className='mlsys-figure-tabs';tabs.setAttribute('role','tablist');tabs.setAttribute('aria-label','Figure views');
    const buttons={};
    for(const [name,panel] of Object.entries(views)){
      panel.id=panel.id||prefix+'-'+name;
      panel.classList.add('mlsys-'+name+'-panel');
      panel.setAttribute('role','tabpanel');
      const button=document.createElement('button');
      button.type='button';button.id=prefix+'-'+name+'-tab';button.setAttribute('role','tab');
      button.setAttribute('aria-controls',panel.id);button.textContent=name==='diagram'?'Diagram':'Step through';
      panel.setAttribute('aria-labelledby',button.id);button.addEventListener('click',()=>select(name));
      button.addEventListener('keydown',event=>{
        const key=event.key;if(!['ArrowLeft','ArrowRight','Home','End'].includes(key))return;
        event.preventDefault();const target=key==='Home'?'diagram':key==='End'?'explore':name==='diagram'?'explore':'diagram';
        select(target);buttons[target].focus();
      });
      buttons[name]=button;tabs.append(button);
    }
    function select(name){
      for(const [view,panel] of Object.entries(views)){
        const active=view===name;panel.hidden=!active;buttons[view].setAttribute('aria-selected',String(active));buttons[view].tabIndex=active?0:-1;
      }
      figure.dataset.figureView=name;
      figure.dispatchEvent(new CustomEvent('mlsys-view-change',{detail:{view:name},bubbles:false}));
    }
    figure.classList.add('mlsys-figure-views');figure.dataset.figureViewsReady='true';figure.insertBefore(tabs,figure.firstChild);
    select(initialView==='explore'?'explore':'diagram');
    return {select};
  }
  window.MLSysFigureViews=Object.freeze({enhance});
})();
