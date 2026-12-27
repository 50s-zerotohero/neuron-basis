/* On-demand J-Lens preview at the graph node; no selection or intervention on hover. */
const graphLens={node:null,mode:null,request:0,showTimer:null,hideTimer:null};
const graphLensCard=document.createElement('aside');
graphLensCard.id='graphLensPreview';
graphLensCard.className='graph-lens-preview';
graphLensCard.hidden=true;
graphLensCard.setAttribute('role','region');
graphLensCard.setAttribute('aria-label','ニューロンのJ-Lens Top5');
document.body.append(graphLensCard);

function graphLensAnchor(){
    return [...$('pathGraph').querySelectorAll('.graph-node')].find(el=>el.dataset.node===graphLens.node);
}
function positionGraphLens(){
    if(graphLensCard.hidden)return;
    const anchor=graphLensAnchor();
    if(!anchor){hideGraphLens();return}
    const box=anchor.getBoundingClientRect(),plot=$('pathGraph').getBoundingClientRect();
    if(box.right<Math.max(0,plot.left)||box.left>Math.min(innerWidth,plot.right)||box.bottom<Math.max(0,plot.top)||box.top>Math.min(innerHeight,plot.bottom)){
        hideGraphLens();return;
    }
    const width=graphLensCard.offsetWidth,height=graphLensCard.offsetHeight;
    graphLensCard.style.left=Math.max(8,Math.min(box.left,innerWidth-width-8))+'px';
    const below=box.bottom+8,above=box.top-height-8;
    graphLensCard.style.top=Math.max(8,Math.min(below+height<=innerHeight-8?below:above,innerHeight-height-8))+'px';
}
function hideGraphLens(){
    clearTimeout(graphLens.showTimer);clearTimeout(graphLens.hideTimer);
    graphLens.request++;graphLens.node=null;graphLens.mode=null;graphLensCard.hidden=true;
    $('pathGraph').querySelectorAll('[aria-expanded]').forEach(el=>el.setAttribute('aria-expanded','false'));
}
function scheduleGraphLensHide(){
    clearTimeout(graphLens.showTimer);clearTimeout(graphLens.hideTimer);
    if(graphLens.mode==='selected')return;
    graphLens.hideTimer=setTimeout(()=>{
        if(!graphLensCard.matches(':hover')&&!graphLensCard.contains(document.activeElement)&&document.activeElement!==graphLensAnchor())hideGraphLens();
    },180);
}
function previewGraphLens(anchor,mode){
    clearTimeout(graphLens.hideTimer);clearTimeout(graphLens.showTimer);
    const node=G.graph?.baseline.nodes.find(n=>n.id===anchor.dataset.node);
    if(!node||!S.analysis)return;
    if(graphLens.node===node.id&&!graphLensCard.hidden){
        if(mode!=='hover'||graphLens.mode!=='selected')graphLens.mode=mode;
        positionGraphLens();return;
    }
    // Invalidate the previous result immediately, even while the hover is debounced.
    graphLens.request++;graphLens.node=node.id;graphLens.mode=mode;graphLensCard.hidden=true;
    const analysisId=S.analysis.id,request=graphLens.request;
    const show=async()=>{
        if(request!==graphLens.request||S.analysis?.id!==analysisId)return;
        graphLensCard.innerHTML=`<div class="graph-lens-heading"><strong>J-Lens · L${node.layer} / n${node.neuron}</strong><button type="button" class="graph-lens-close" aria-label="J-Lensプレビューを閉じる">×</button></div><p class="graph-lens-context">位置 #${node.position} ${esc(visible(S.analysis.tokens[node.position].text))} · 介入前 Activation ${fmt(node.activation,3)}</p><div class="graph-lens-content" aria-live="polite">出力方向を読み出し中…</div>`;
        graphLensCard.querySelector('button').onclick=hideGraphLens;
        graphLensCard.hidden=false;window.bindGraphJLens();
        try{
            const result=await fetchNeuronLens(analysisId,node.layer,node.neuron);
            if(request!==graphLens.request||S.analysis?.id!==analysisId)return;
            graphLensCard.querySelector('.graph-lens-content').innerHTML=`<div class="jlens-poles"><div><h3>＋ Top5</h3>${lensTable(result.positive.slice(0,5),'cosine')}</div><div><h3>− Top5</h3>${lensTable(result.negative.slice(0,5),'cosine')}</div></div><p class="graph-lens-note">固定の出力方向とのコサイン類似度 · 確率ではありません</p>`;
        }catch(e){
            if(request!==graphLens.request)return;
            graphLensCard.querySelector('.graph-lens-content').textContent='読み出しに失敗しました: '+e.message;
        }
        positionGraphLens();
    };
    if(mode==='hover')graphLens.showTimer=setTimeout(show,200);else show();
}
window.bindGraphJLens=()=>{
    for(const el of $('pathGraph').querySelectorAll('.graph-node')){
        // The preview includes the node identity and activation, without a competing native tooltip.
        el.querySelector('title')?.remove();
        el.setAttribute('aria-controls',graphLensCard.id);
        el.setAttribute('aria-expanded',String(el.dataset.node===graphLens.node&&!graphLensCard.hidden));
    }
    positionGraphLens();
};
const graphPlot=$('pathGraph');
graphPlot.addEventListener('pointerover',e=>{
    if(e.pointerType==='touch')return;
    const node=e.target.closest('.graph-node');
    if(node&&!node.contains(e.relatedTarget))previewGraphLens(node,'hover');
});
graphPlot.addEventListener('pointerout',e=>{
    const node=e.target.closest('.graph-node');
    if(node&&!node.contains(e.relatedTarget))scheduleGraphLensHide();
});
graphPlot.addEventListener('focusin',e=>{
    const node=e.target.closest('.graph-node');if(node)previewGraphLens(node,'focus');
});
graphPlot.addEventListener('focusout',e=>{
    if(e.target.closest('.graph-node'))scheduleGraphLensHide();
});
graphPlot.addEventListener('click',e=>{
    const node=e.target.closest('.graph-node');
    if(node)previewGraphLens(node,'selected');else hideGraphLens();
});
graphLensCard.addEventListener('pointerenter',()=>clearTimeout(graphLens.hideTimer));
graphLensCard.addEventListener('pointerleave',scheduleGraphLensHide);
graphLensCard.addEventListener('focusout',scheduleGraphLensHide);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!graphLensCard.hidden)hideGraphLens()});
document.addEventListener('pointerdown',e=>{
    if(!graphLensCard.contains(e.target)&&!e.target.closest('.graph-node'))hideGraphLens();
});
document.addEventListener('scroll',positionGraphLens,true);
window.addEventListener('resize',positionGraphLens);
window.addEventListener('lab:analysis',hideGraphLens);
window.bindGraphJLens();
