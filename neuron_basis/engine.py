from __future__ import annotations

from contextlib import contextmanager
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import gc
import json
import math
import threading
import time
import uuid

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'Qwen/Qwen3-4B'


@dataclass
class Analysis:
    id: str
    prompt: str
    target: str
    ids: torch.Tensor
    target_ids: list[int]
    prompt_length: int
    activations: torch.Tensor
    gradients: torch.Tensor
    summary: dict
    residuals: torch.Tensor | None = None
    intervention_reset_at: float = 0


@contextmanager
def managed_hooks():
    handles = []
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()


def edit_activation(hidden, neurons, positions, factor):
    changed = hidden.clone()
    for n in neurons:
        changed[:, positions, n] = hidden[:, positions, n] * factor
    return changed


def edit_activation_pairs(hidden, pairs, factor=0):
    """Edit exact (position, neuron) pairs, without taking their Cartesian product."""
    changed=hidden.clone()
    for position,neuron in pairs:
        changed[:,position,neuron]=hidden[:,position,neuron]*factor
    return changed


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.model = None
        self.analysis = None
        self.analyses = OrderedDict()

    def load(self):
        if self.model is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA にアクセスできません。GPU が使える WSL ターミナルから起動してください。')
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation='eager'
        ).to('cuda').eval().requires_grad_(False)
        self.layers = self.model.model.layers
        config_path = try_to_load_from_cache(MODEL, 'config.json')
        self.revision = Path(config_path).parent.name if isinstance(config_path, str) else None

    def status(self):
        return dict(model=MODEL, loaded=self.model is not None,
                    analysis_id=self.analysis.id if self.analysis else None,
                    cuda=torch.cuda.is_available(), layers=36, neurons_per_layer=9728)

    def require(self, analysis_id):
        with self.lock:
            if self.analysis and self.analysis.id == analysis_id:
                return self.analysis
            if analysis_id in self.analyses:
                return self.analyses[analysis_id]
            raise ValueError('解析がメモリにありません。入力を再解析・再比較してください。')

    def retain(self, analysis):
        self.analyses[analysis.id] = analysis
        self.analyses.move_to_end(analysis.id)
        while len(self.analyses)>6:
            key=next(k for k in self.analyses if not self.analysis or k!=self.analysis.id)
            self.analyses.pop(key)

    def score(self, logits, a):
        # Explicitly tokenize the continuation separately; no boundary retokenization.
        selected = logits[0, a.prompt_length - 1:a.prompt_length - 1 + len(a.target_ids)].float()
        target = torch.tensor(a.target_ids, device=logits.device)
        terms = selected.log_softmax(-1).gather(-1, target[:, None]).squeeze(-1)
        return terms.sum()

    def prediction(self, logits, a):
        first = logits[0, a.prompt_length - 1].float()
        probabilities = first.softmax(-1)
        vals, ids = probabilities.topk(10)
        score = float(self.score(logits, a).detach())
        target_id = a.target_ids[0]
        return dict(log_probability=score, probability=math.exp(score),
                    first_token_probability=float(probabilities[target_id]),
                    first_token_rank=int((first > first[target_id]).sum()) + 1,
                    top_tokens=[dict(id=int(i), text=self.tokenizer.decode([int(i)]), probability=float(v))
                                for i, v in zip(ids, vals)])

    def analyze(self, prompt, target):
        with self.lock:
            self.load()
            p = self.tokenizer.encode(prompt, add_special_tokens=False)
            t = self.tokenizer.encode(target, add_special_tokens=False)
            if not p or not t or len(p) + len(t) > 128:
                raise ValueError('入力と評価する続きを合わせて1〜128トークンにしてください。')
            ids = torch.tensor([p + t[:-1]], device='cuda')
            activations = {}
            grads = {}
            residuals = {}
            a = Analysis(uuid.uuid4().hex[:12], prompt, target, ids, t, len(p), None, None, {})
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            try:
                with torch.enable_grad(), managed_hooks() as hooks:
                    for layer, block in enumerate(self.layers):
                        def capture(module, args, layer=layer):
                            x = args[0]
                            activations[layer] = x.detach()[0, :len(p)].float().cpu()
                            x.register_hook(lambda grad, layer=layer: grads.__setitem__(
                                layer, grad.detach()[0, :len(p)].float().cpu()))
                        hooks.append(block.mlp.down_proj.register_forward_pre_hook(capture))
                        def capture_residual(module, args, output, layer=layer):
                            hidden = output if torch.is_tensor(output) else output[0]
                            residuals[layer] = hidden.detach()[0, :len(p)].float().cpu()
                        hooks.append(block.register_forward_hook(capture_residual))
                    embeds = self.model.get_input_embeddings()(ids).detach().requires_grad_(True)
                    output = self.model(inputs_embeds=embeds, use_cache=False)
                    baseline = self.prediction(output.logits.detach(), a)
                    self.score(output.logits, a).backward()
                a.activations = torch.stack([activations[i] for i in range(len(self.layers))])
                a.gradients = torch.stack([grads[i] for i in range(len(self.layers))])
                a.residuals = torch.stack([residuals[i] for i in range(len(self.layers))])
                contribution = a.activations * a.gradients
                a.summary = dict(
                    id=a.id, prompt=prompt, target=target, model=MODEL, revision=self.revision,
                    torch=torch.__version__, dtype='bfloat16', device=torch.cuda.get_device_name(),
                    elapsed_seconds=round(time.time()-start, 2), peak_vram_gb=round(torch.cuda.max_memory_allocated()/1e9, 2),
                    metric='sum log P(target tokens | prompt, earlier target tokens)',
                    attribution='activation × gradient of target log probability; local first-order estimate',
                    tokens=[dict(index=i, id=tid, text=self.tokenizer.decode([tid])) for i, tid in enumerate(p)],
                    target_tokens=[dict(id=tid, text=self.tokenizer.decode([tid])) for tid in t],
                    baseline=baseline, layer_token_importance=contribution.abs().sum(-1).tolist(),
                    layers=len(self.layers), neurons_per_layer=a.activations.shape[-1])
                self.analysis = a
                self.retain(a)
                path = ROOT / 'results/ui' / a.id
                path.mkdir(parents=True, exist_ok=True)
                (path / 'analysis.json').write_text(json.dumps(a.summary, ensure_ascii=False, indent=2))
                return a.summary
            finally:
                activations.clear()
                grads.clear()
                residuals.clear()
                gc.collect()
                torch.cuda.empty_cache()

    def ranking(self, analysis_id, position, layer=None, order='support', limit=100):
        a = self.require(analysis_id)
        if not 0 <= position < a.prompt_length:
            raise ValueError('無効なトークン位置です。')
        values = (a.activations * a.gradients)[:, position]
        ranked = (values if order == 'support' else -values if order == 'suppress'
                  else a.activations[:, position].abs() if order == 'activation' else values.abs())
        if layer is not None:
            if not 0 <= layer < len(self.layers): raise ValueError('無効な層です。')
            ranked = ranked[layer:layer+1]
        _, indices = ranked.flatten().topk(min(limit, ranked.numel()))
        width = values.shape[-1]
        rows = []
        for index in indices.tolist():
            l, n = divmod(index, width)
            if layer is not None: l = layer
            rows.append(dict(layer=l, neuron=n, activation=float(a.activations[l, position, n]),
                             gradient=float(a.gradients[l, position, n]), contribution=float(values[l, n])))
        return rows

    def neuron(self, analysis_id, layer, neuron):
        a = self.require(analysis_id)
        if not 0 <= layer < len(self.layers) or not 0 <= neuron < a.activations.shape[-1]:
            raise ValueError('ニューロンの範囲外です。')
        return dict(layer=layer, neuron=neuron, activations=a.activations[layer, :, neuron].tolist(),
                    gradients=a.gradients[layer, :, neuron].tolist(),
                    contributions=(a.activations[layer, :, neuron]*a.gradients[layer, :, neuron]).tolist())

    def reset_interventions(self, analysis_id):
        """Verify the unedited model and reset the displayed result, keeping history."""
        with self.lock:
            a=self.require(analysis_id)
            with torch.inference_mode():
                restored=self.prediction(self.model(input_ids=a.ids,use_cache=False).logits,a)
            if abs(restored['log_probability']-a.summary['baseline']['log_probability'])>.02:
                raise RuntimeError('通常時の予測が基準と一致しません。再解析してください。')
            result=dict(analysis_id=a.id,reset_at=time.time(),hook_restored=True,prediction=restored)
            (ROOT/'results/ui'/a.id/'view-state.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
            a.intervention_reset_at=result['reset_at']
            return result

    def intervene(self, analysis_id, layer, neurons, mode, strength, positions, destination=None):
        with self.lock:
            a = self.require(analysis_id)
            width = a.activations.shape[-1]
            if not 0 <= layer < len(self.layers) or any(not 0 <= n < width for n in neurons):
                raise ValueError('ニューロンの範囲外です。')
            if not positions or any(not 0 <= p < a.prompt_length for p in positions):
                raise ValueError('介入位置が入力トークンの範囲外です。')
            if len(set(positions)) != len(positions): raise ValueError('介入位置が重複しています。')
            if len(set(neurons)) != len(neurons): raise ValueError('ニューロンが重複しています。')
            dest = layer if destination is None else destination
            if not 0 <= dest < len(self.layers): raise ValueError('挿入先の層が範囲外です。')
            factor = 0.0 if mode == 'ablate' else strength
            with torch.inference_mode(), managed_hooks() as hooks:
                if mode in ['ablate', 'scale']:
                    def edit(module, args):
                        return (edit_activation(args[0], neurons, positions, factor), *args[1:])
                    hooks.append(self.layers[layer].mlp.down_proj.register_forward_pre_hook(edit))
                else:
                    # Unit-normalized sum of selected output columns, sign from strength.
                    direction = self.layers[layer].mlp.down_proj.weight[:, neurons].float().sum(-1)
                    norm = direction.norm()
                    if float(norm) == 0: raise ValueError('出力方向のノルムが0です。')
                    direction = direction / norm
                    def steer(module, args, output):
                        hidden = output[0] if isinstance(output, tuple) else output
                        changed = hidden.clone()
                        selected = hidden[:, positions, :]
                        # strength is a signed percentage of the local residual L2 norm.
                        delta = selected.float().norm(dim=-1, keepdim=True) * (strength/100) * direction
                        changed[:, positions, :] = selected + delta.to(hidden.dtype)
                        return (changed, *output[1:]) if isinstance(output, tuple) else changed
                    hooks.append(self.layers[dest].register_forward_hook(steer))
                result = self.prediction(self.model(input_ids=a.ids, use_cache=False).logits, a)
            # Confirm hooks are gone with a fresh unedited forward.
            with torch.inference_mode():
                restored = self.prediction(self.model(input_ids=a.ids, use_cache=False).logits, a)
            baseline = a.summary['baseline']
            if abs(restored['log_probability']-baseline['log_probability']) > 0.02:
                raise RuntimeError('介入解除後の予測が基準と一致しません。再解析してください。')
            estimate = None
            if mode in ['ablate','scale']:
                estimate = float((a.activations[layer, positions][:,neurons]*a.gradients[layer,positions][:,neurons]).sum())*(factor-1)
            record = dict(id=uuid.uuid4().hex[:12], created_at=time.time(), analysis_id=a.id, source_layer=layer, neurons=neurons,
                          mode=mode, strength=strength, positions=positions, destination=dest,
                          baseline=baseline, after=result, delta_log_probability=result['log_probability']-baseline['log_probability'],
                          estimated_delta_log_probability=estimate,
                          hook_restored=True, restored_log_probability=restored['log_probability'])
            (ROOT/'results/ui'/a.id/f"intervention-{record['id']}.json").write_text(json.dumps(record,ensure_ascii=False,indent=2))
            return record
