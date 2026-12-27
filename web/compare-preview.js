/* Shared neuron directions, with A/B activation context, beside comparison nodes. */
const CP={id:null,side:null,request:0,timer:null,hideTimer:null,pinned:false};
const comparePreview=document.createElement('aside');
comparePreview.id='compareLensPreview';comparePreview.className='graph-lens-preview';comparePreview.hidden=true;
comparePreview.setAttribute('role','region');comparePreview.setAttribute('aria-label','入力比較のJ-Lens Top5');
document.body.append(comparePreview);
function comparePreviewAnchor(){return [...$('compareGraphs').querySelectorAll('.compare-graph-node')].find(el=>el.dataset.compareNode===CP.id&&el.closest('[data-side]').dataset.side===CP.side)}
window.hideComparePreview=()=>{CP.request++;clearTimeout(CP.timer);clearTimeout(CP.hideTimer);CP.id=null;CP.pinned=false;comparePreview.hidden=true};
window.repositionComparePreview=()=>{
    $('compareGraphs').querySelectorAll('.compare-graph-node title').forEach(el=>el.remove());
    if(comparePreview.hidden)return;
    const anchor=comparePreviewAnchor();if(!anchor){window.hideComparePreview();return}
    const box=anchor.getBoundingClientRect(),plot=anchor.closest('.compare-graph-scroll').getBoundingClientRect();
    if(!document.body.classList.contains('compare-mode')||box.right<Math.max(0,plot.left)||box.left>Math.min(innerWidth,plot.right)||box.bottom<Math.max(0,plot.top)||box.top>Math.min(innerHeight,plot.bottom)){window.hideComparePreview();return}
    const width=comparePreview.offsetWidth,height=comparePreview.offsetHeight;
    comparePreview.style.left=Math.max(8,Math.min(box.left,innerWidth-width-8))+'px';
    comparePreview.style.top=Math.max(8,Math.min(box.bottom+height+8<=innerHeight-8?box.bottom+8:box.top-height-8,innerHeight-height-8))+'px';
};
function leaveComparePreview(){clearTimeout(CP.timer);if(CP.pinned)return;clearTimeout(CP.hideTimer);CP.hideTimer=setTimeout(()=>{if(!comparePreview.matches(':hover')&&!comparePreview.contains(document.activeElement)&&document.activeElement!==comparePreviewAnchor())window.hideComparePreview()},180)}
function showComparePreview(el,mode){
    if(!C.data)return;clearTimeout(CP.hideTimer);clearTimeout(CP.timer);
    const nodeId=el.dataset.compareNode,side=el.closest('[data-side]').dataset.side;
    if(CP.id===nodeId&&CP.side===side&&!comparePreview.hidden){if(mode==='click')CP.pinned=true;return}
    const a=C.data.graph.a.nodes.find(n=>n.id===nodeId),b=C.data.graph.b.nodes.find(n=>n.id===nodeId);
    if(!a||!b)return;
    CP.id=nodeId;CP.side=side;CP.pinned=mode==='click';comparePreview.hidden=true;const request=++CP.request,comparisonId=C.data.id,analysisId=C.data.a.id;
    const show=async()=>{
        if(request!==CP.request||C.data?.id!==comparisonId)return;
        comparePreview.innerHTML=`<div class="graph-lens-heading"><strong>J-Lens · L${a.layer} / n${a.neuron}</strong><button type="button" class="graph-lens-close" aria-label="比較プレビューを閉じる">×</button></div><p class="graph-lens-context">対応 #${a.position} · Activation A ${fmt(a.activation,3)} / B ${fmt(b.activation,3)}</p><div class="graph-lens-content" aria-live="polite">A/B共通の出力方向を読み出し中…</div>`;
        comparePreview.querySelector('button').onclick=window.hideComparePreview;comparePreview.hidden=false;window.repositionComparePreview();
        try{const lens=await fetchNeuronLens(analysisId,a.layer,a.neuron);if(request!==CP.request||C.data?.id!==comparisonId)return;comparePreview.querySelector('.graph-lens-content').innerHTML=`<div class="jlens-poles"><div><h3>＋ Top5</h3>${lensTable(lens.positive.slice(0,5),'cosine')}</div><div><h3>− Top5</h3>${lensTable(lens.negative.slice(0,5),'cosine')}</div></div><p class="graph-lens-note">A/B共通の固定出力方向 · コサイン類似度</p>`}catch(e){if(request===CP.request)comparePreview.querySelector('.graph-lens-content').textContent=e.message}
        window.repositionComparePreview();
    };
    if(mode==='hover')CP.timer=setTimeout(show,200);else show();
}
const comparePlots=$('compareGraphs');
comparePlots.addEventListener('pointerover',e=>{const el=e.target.closest('.compare-graph-node');if(e.pointerType!=='touch'&&el&&!el.contains(e.relatedTarget))showComparePreview(el,'hover')});
comparePlots.addEventListener('pointerout',e=>{const el=e.target.closest('.compare-graph-node');if(el&&!el.contains(e.relatedTarget))leaveComparePreview()});
comparePlots.addEventListener('focusin',e=>{const el=e.target.closest('.compare-graph-node');if(el)showComparePreview(el,'focus')});
comparePlots.addEventListener('focusout',leaveComparePreview);
comparePlots.addEventListener('click',e=>{const el=e.target.closest('.compare-graph-node');if(el)showComparePreview(el,'click')});
comparePreview.addEventListener('pointerenter',()=>clearTimeout(CP.hideTimer));comparePreview.addEventListener('pointerleave',leaveComparePreview);comparePreview.addEventListener('focusout',leaveComparePreview);
document.addEventListener('keydown',e=>{if(e.key==='Escape')window.hideComparePreview()});
document.addEventListener('pointerdown',e=>{if(!comparePreview.contains(e.target)&&!e.target.closest('.compare-graph-node'))window.hideComparePreview()});
document.addEventListener('scroll',window.repositionComparePreview,true);window.addEventListener('resize',window.repositionComparePreview);
