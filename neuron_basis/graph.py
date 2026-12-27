"""Context-specific, first-order influence graphs (not a circuit decomposition)."""
from __future__ import annotations

import gc
import json
import time
import uuid

import torch

from .engine import ROOT, edit_activation_pairs, managed_hooks


def node_id(layer, neuron, position):
    return f'L{layer}:n{neuron}:p{position}'


def pin_list(pinned):
    if not pinned:return []
    if len(pinned)==3 and all(isinstance(v,int) for v in pinned):return [tuple(pinned)]
    return list(dict.fromkeys(tuple(n) for n in pinned))


def validate_node_targets(a,nodes):
    if not nodes or len(nodes)>128:raise ValueError('無効化するノードを1〜128個選んでください。')
    result=[];seen=set()
    for node in nodes:
        l,n,p=node['layer'],node['neuron'],node['position']
        if not 0<=l<a.activations.shape[0] or not 0<=n<a.activations.shape[-1] or not 0<=p<a.prompt_length:
            raise ValueError('無効化するノードの層・番号・位置が範囲外です。')
        key=(l,n,p)
        if key in seen:raise ValueError('無効化するノードが重複しています。')
        seen.add(key);result.append(dict(layer=l,neuron=n,position=p))
    return sorted(result,key=lambda x:(x['layer'],x['position'],x['neuron']))


def selection_settings(a, layers=None, min_importance=.1, max_nodes=64, pinned=None):
    count = a.activations.shape[0]
    chosen = list(range(count)) if layers is None else sorted(set(layers))
    if not chosen or any(not isinstance(l,int) or not 0 <= l < count for l in chosen):
        raise ValueError('表示する層を1つ以上、モデルの層番号の範囲内で選んでください。')
    if not 0 <= min_importance <= 1 or not 1 <= max_nodes <= 128:
        raise ValueError('重要度しきい値は0〜1、描画上限は1〜128で指定してください。')
    pins=pin_list(pinned)
    if len(pins)>max_nodes:raise ValueError('描画上限を手動追加するノード数以上にしてください。')
    for l,n,p in pins:
        if not 0 <= l < count or not 0 <= n < a.activations.shape[-1] or not 0 <= p < a.prompt_length:
            raise ValueError('追加するニューロンの指定が範囲外です。')
        chosen = sorted(set(chosen + [l]))
    return dict(layers=chosen,min_importance=float(min_importance),max_nodes=max_nodes)


def importance_band(ratio):
    return 'high' if ratio >= .25 else 'medium' if ratio >= .1 else 'low' if ratio >= .02 else 'tiny'


def select_importance_nodes(a, pinned=None, layers=None, min_importance=.1, max_nodes=64):
    settings = selection_settings(a,layers,min_importance,max_nodes,pinned)
    all_scores = (a.activations * a.gradients).abs()
    scores = all_scores[settings['layers']]
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('推定寄与度に非有限値があります。再解析してください。')
    reference = float(scores.max())
    cutoff = reference * min_importance
    flat = scores.flatten()
    eligible = (flat > 0) & (flat >= cutoff)
    positions, width = a.activations.shape[1:]
    vals, indices = flat.topk(min(max_nodes,flat.numel()))
    nodes = []
    for value,index in zip(vals.tolist(),indices.tolist()):
        if value <= 0 or value < cutoff: continue
        li,remainder = divmod(index,positions*width)
        position,neuron = divmod(remainder,width)
        layer=settings['layers'][li]
        nodes.append(dict(id=node_id(layer,neuron,position),layer=layer,neuron=neuron,position=position,pinned=False))
    pins=pin_list(pinned)
    if pins:
        forced=[dict(id=node_id(l,n,p),layer=l,neuron=n,position=p,pinned=True) for l,n,p in pins]
        forced_ids={n['id'] for n in forced}
        nodes=[n for n in nodes if n['id'] not in forced_ids][:max_nodes-len(forced)]+forced
    eligible_count=int(eligible.sum())
    shown_eligible=sum(float(all_scores[n['layer'],n['position'],n['neuron']])>0 and
                       float(all_scores[n['layer'],n['position'],n['neuron']])>=cutoff for n in nodes)
    high=int((flat>=reference*.25).logical_and(flat>0).sum())
    medium=int((flat>=reference*.1).logical_and(flat>0).sum())-high
    low=int((flat>=reference*.02).logical_and(flat>0).sum())-high-medium
    tiny=int((flat>0).sum())-high-medium-low
    stats=dict(reference_max=reference,cutoff=cutoff,eligible_count=eligible_count,displayed_count=len(nodes),
               truncated_count=eligible_count-shown_eligible,
               bands=dict(high=high,medium=medium,low=low,tiny=tiny),zero_count=int((flat==0).sum()))
    return sorted(nodes,key=lambda n:(n['layer'],n['position'],n['neuron'])),stats


def candidate_nodes(a, pinned=None, layers=None, min_importance=.1, max_nodes=64):
    return select_importance_nodes(a,pinned,layers,min_importance,max_nodes)[0]


def label_importance(nodes,reference):
    for node in nodes:
        ratio=abs(node['contribution'])/reference if reference else 0
        node.update(importance_ratio=ratio,importance_band=importance_band(ratio))


class GraphService:
    def __init__(self, engine):
        self.engine = engine
        self.graphs = {}
        self.latest_comparisons = {}
        self.active_graphs = {}

    def latest(self, analysis_id):
        self.engine.require(analysis_id)
        matching = [g for g in self.graphs.values() if g['analysis_id']==analysis_id]
        if not matching: return None
        graph = self.graphs.get(self.active_graphs.get(analysis_id)) or matching[-1]
        return dict(graph=graph,comparison=self.latest_comparisons.get(graph['id']))

    def invalidate_comparisons(self, analysis_id, completed_at):
        # A later ordinary intervention must not reload an older graph comparison.
        for key, comparison in list(self.latest_comparisons.items()):
            if comparison['analysis_id']==analysis_id and comparison['intervention']['created_at']<=completed_at:
                self.latest_comparisons.pop(key,None)

    def build(self, analysis_id, pinned=None, layers=None, min_importance=.1, max_nodes=64):
        with self.engine.lock:
            a = self.engine.require(analysis_id)
            if a.prompt_length>32:
                raise ValueError('推定経路グラフは現在32入力トークンまで対応しています。入力を短くしてください。')
            settings = selection_settings(a,layers,min_importance,max_nodes,pinned)
            nodes,selection_stats = select_importance_nodes(a,pinned,**settings)
            # Reuse the same candidate set rather than spend another GPU pass.
            for g in self.graphs.values():
                if g['analysis_id']==a.id and g.get('settings')==settings and [(n['id'],n.get('pinned',False)) for n in g['baseline']['nodes']]==[(n['id'],n.get('pinned',False)) for n in nodes]:
                    self.active_graphs[a.id]=g['id']
                    self.latest_comparisons.pop(g['id'],None)
                    return g
            started = time.time()
            measured = self.measure(a,nodes)
            label_importance(measured['nodes'],selection_stats['reference_max'])
            if abs(measured['prediction']['log_probability']-a.summary['baseline']['log_probability'])>.02:
                raise RuntimeError('グラフ計算の基準予測が解析結果と一致しません。再解析してください。')
            graph = dict(id=uuid.uuid4().hex[:12],analysis_id=a.id,
                         layers=settings['layers'], settings=settings,selection_stats=selection_stats,
                         selection='global absolute target attribution threshold relative to selected-layer maximum; no per-layer quota; cap is only a rendering limit',
                         edge_metric='activation(source) × d activation(destination)/d activation(source) × d target_logP/d activation(destination)',
                         interpretation='Total downstream derivative across intervening computations; not direct wiring. Overlapping edges are not additive paths.',
                         elapsed_seconds=round(time.time()-started,2), baseline=measured)
            self.graphs[graph['id']]=graph
            self.active_graphs[a.id]=graph['id']
            while len(self.graphs)>4:
                key=next(iter(self.graphs)); removed=self.graphs.pop(key); self.latest_comparisons.pop(key,None)
                if self.active_graphs.get(removed['analysis_id'])==key:
                    self.active_graphs.pop(removed['analysis_id'],None)
            folder=ROOT/'results/ui'/a.id
            (folder/f"graph-{graph['id']}.json").write_text(json.dumps(graph,ensure_ascii=False,indent=2))
            return graph

    def measure(self,a,nodes,edit=None):
        """One forward plus VJPs, freezing the displayed nodes for comparisons."""
        e=self.engine
        captured={}
        try:
            with torch.enable_grad(), managed_hooks() as hooks:
                # Register edit first, so capture sees the actually ablated/scaled value.
                if edit:
                    targets=edit['nodes'] if 'nodes' in edit else [dict(layer=edit['layer'],neuron=n,position=p) for n in edit['neurons'] for p in edit['positions']]
                    groups={}
                    for node in targets:groups.setdefault(node['layer'],[]).append((node['position'],node['neuron']))
                    for layer,pairs in groups.items():
                        def apply_edit(module,args,pairs=pairs):
                            return (edit_activation_pairs(args[0],pairs,edit.get('factor',0)),*args[1:])
                        hooks.append(e.layers[layer].mlp.down_proj.register_forward_pre_hook(apply_edit))
                for layer,block in enumerate(e.layers):
                    def capture(module,args,layer=layer): captured[layer]=args[0]
                    hooks.append(block.mlp.down_proj.register_forward_pre_hook(capture))
                embeds=e.model.get_input_embeddings()(a.ids).detach().requires_grad_(True)
                output=e.model(inputs_embeds=embeds,use_cache=False)
                score=e.score(output.logits,a)
                prediction=e.prediction(output.logits.detach(),a)
                ordered=[captured[l] for l in range(len(e.layers))]
                gradients=torch.autograd.grad(score,ordered+[embeds],retain_graph=True)
                acts=torch.stack([x.detach()[0,:a.prompt_length].float().cpu() for x in ordered])
                grads=torch.stack([x.detach()[0,:a.prompt_length].float().cpu() for x in gradients[:-1]])
                contribution=acts*grads
                inputs=[]
                input_values=(embeds.detach().float()*gradients[-1].detach().float()).sum(-1)[0]
                for p in range(a.prompt_length):
                    inputs.append(dict(id=f'input:{p}',position=p,attribution=float(input_values[p])))
                measured=[]; edges=[]
                layers=sorted(set(n['layer'] for n in nodes))
                for node in nodes:
                    l,n,p=node['layer'],node['neuron'],node['position']
                    measured.append({**node,'activation':float(acts[l,p,n]),'gradient':float(grads[l,p,n]),
                                     'contribution':float(contribution[l,p,n])})
                    earlier=[k for k in layers if k<l]
                    previous=earlier[-1] if earlier else None
                    sources=[s for s in nodes if s['layer']==previous and s['position']<=p]
                    source_tensor=captured[previous] if previous is not None else embeds
                    derivative=torch.autograd.grad(captured[l][0,p,n],source_tensor,
                                                   retain_graph=True,allow_unused=True)[0]
                    target_grad=float(grads[l,p,n])
                    if previous is None:
                        for source_position in range(p+1):
                            effect=0.0 if derivative is None else float((derivative[0,source_position].detach().float()*embeds[0,source_position].detach().float()).sum())
                            edges.append(dict(source=f'input:{source_position}',target=node['id'],kind='input',
                                              activation_effect=effect,score=effect*target_grad))
                    else:
                        for source in sources:
                            sp,sn=source['position'],source['neuron']
                            sensitivity=0.0 if derivative is None else float(derivative[0,sp,sn])
                            effect=float(acts[previous,sp,sn])*sensitivity
                            edges.append(dict(source=source['id'],target=node['id'],kind='neuron',
                                              derivative=sensitivity,activation_effect=effect,score=effect*target_grad))
                for node in measured:
                    if node['layer']==layers[-1]:
                        edges.append(dict(source=node['id'],target='output',kind='output',score=node['contribution']))
                return dict(nodes=measured,edges=edges,inputs=inputs,prediction=prediction,
                            layer_token_activation_rms=acts.square().mean(-1).sqrt().tolist(),
                            layer_token_importance=contribution.abs().sum(-1).tolist())
        finally:
            captured.clear()
            gc.collect()

    def ablate(self,analysis_id,graph_id,layer,neuron,positions):
        with self.engine.lock:
            a=self.engine.require(analysis_id)
            graph=self.graphs.get(graph_id)
            if not graph or graph['analysis_id']!=a.id:
                raise ValueError('グラフが更新されました。経路を再計算してください。')
            if not positions or len(set(positions))!=len(positions) or any(not 0<=p<a.prompt_length for p in positions):
                raise ValueError('介入位置が範囲外または重複しています。')
            if not any(n['layer']==layer and n['neuron']==neuron and n['position'] in positions for n in graph['baseline']['nodes']):
                raise ValueError('選択ニューロンをグラフに追加してから比較してください。')
            return self.ablate_nodes(analysis_id,graph_id,[dict(layer=layer,neuron=neuron,position=p) for p in positions])

    def ablate_nodes(self,analysis_id,graph_id,nodes):
        with self.engine.lock:
            e=self.engine;a=e.require(analysis_id)
            graph=self.graphs.get(graph_id)
            if not graph or graph['analysis_id']!=a.id:
                raise ValueError('グラフが更新されました。経路を再計算してください。')
            targets=validate_node_targets(a,nodes)
            keys={node_id(n['layer'],n['neuron'],n['position']) for n in targets}
            started=time.time()
            if not keys.issubset({n['id'] for n in graph['baseline']['nodes']}):
                settings=graph['settings']
                graph=self.build(a.id,[(n['layer'],n['neuron'],n['position']) for n in targets],
                    layers=settings['layers'],min_importance=settings['min_importance'],
                    max_nodes=max(settings['max_nodes'],len(targets)))
            after=self.measure(a,graph['baseline']['nodes'],dict(nodes=targets))
            label_importance(after['nodes'],graph.get('selection_stats',{}).get('reference_max',max((abs(n['contribution']) for n in graph['baseline']['nodes']),default=0)))
            with torch.inference_mode():
                restored=e.prediction(e.model(input_ids=a.ids,use_cache=False).logits,a)
            before=a.summary['baseline']
            if abs(restored['log_probability']-before['log_probability'])>.02:
                raise RuntimeError('介入解除後の予測が基準と一致しません。再解析してください。')
            layers=sorted({n['layer'] for n in targets})
            source=layers[0] if len(layers)==1 else None
            estimate=-sum(float(a.activations[n['layer'],n['position'],n['neuron']]*a.gradients[n['layer'],n['position'],n['neuron']]) for n in targets)
            record=dict(id=uuid.uuid4().hex[:12],created_at=time.time(),analysis_id=a.id,graph_id=graph['id'],
                        source_layer=source,neurons=sorted({n['neuron'] for n in targets}),positions=sorted({n['position'] for n in targets}),
                        nodes=targets,node_count=len(targets),scope='exact_nodes',mode='ablate',strength=0,destination=source,
                        baseline=before,after=after['prediction'],
                        delta_log_probability=after['prediction']['log_probability']-before['log_probability'],
                        estimated_delta_log_probability=estimate,
                        hook_restored=True,restored_log_probability=restored['log_probability'])
            comparison=dict(id=record['id'],analysis_id=a.id,graph_id=graph['id'],intervention=record,after=after,
                            elapsed_seconds=round(time.time()-started,2),
                            note='Exact selected layer/neuron/position tuples clamped simultaneously; same baseline nodes/layout; joint effect measured, not a sum of individual effects.')
            self.latest_comparisons[graph['id']]=comparison
            self.active_graphs[a.id]=graph['id']
            folder=ROOT/'results/ui'/a.id
            (folder/f"intervention-{record['id']}.json").write_text(json.dumps(record,ensure_ascii=False,indent=2))
            (folder/f"graph-comparison-{record['id']}.json").write_text(json.dumps(comparison,ensure_ascii=False,indent=2))
            return dict(graph=graph,comparison=comparison)
