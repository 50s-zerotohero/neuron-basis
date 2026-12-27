"""Reproducible 10-person pilot: baseline, mapping, intervention, then reporting.

Run from the repository with python -m experiments.factual_recall_pilot --stage ...
All model and catalog access is local. GPU is required except for reporting.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace

import torch

from neuron_basis import catalog
from neuron_basis.engine import Analysis, Engine, MODEL, ROOT, managed_hooks
from neuron_basis.jlens import JLensService, LENS_PATH

DATA = ROOT/'data/factual_recall/pilot10.json'
PROTOCOL = ROOT/'data/factual_recall/pilot10-protocol.json'
OUTPUT = ROOT/'results/factual_recall/pilot10-v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def subject_positions(tokenizer, prompt, name):
    """Use character offsets, including tokens with a leading space, not name token IDs."""
    if prompt.count(name) != 1:
        raise ValueError('Expected exactly one subject span')
    start = prompt.index(name)
    end = start+len(name)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    positions = [i for i, (left, right) in enumerate(encoded['offset_mapping'])
                 if right > start and left < end]
    if not positions or encoded['offset_mapping'][positions[-1]][1] != end:
        raise ValueError('Subject boundary is not aligned with the tokenizer')
    return positions


def answer_sport(text):
    """Strict answer-prefix classification; mentions later in an explanation do not count."""
    text = text.strip().lower().lstrip('*_\"\'` ')
    text = re.sub(r'^(?:the sport (?:is|of)\s+)', '', text)
    patterns = [('ice_hockey', r'(?:ice[- ]hockey|hockey)'),
                ('basketball', 'basketball'), ('baseball', 'baseball'),
                ('tennis', 'tennis'), ('golf', 'golf')]
    for sport, pattern in patterns:
        if re.match(pattern+r'(?![a-z])', text):
            return sport
    return None


def rank_candidates(selection_tensors, max_k):
    """Only the two selection-template tensors may enter this function."""
    scores = torch.stack(selection_tensors).mean(0)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('Nonfinite attribution')
    positive = int((scores > 0).sum())
    if positive < max_k:
        raise ValueError(f'Only {positive} supporting neurons for k={max_k}')
    # Stable flatten order makes equal-score tie breaking reproducible.
    order = torch.argsort(scores.flatten(), descending=True, stable=True)[:max_k]
    width = scores.shape[-1]
    return [dict(rank=i+1, layer=int(index)//width, neuron=int(index)%width,
                 selection_score=float(scores.flatten()[index])) for i, index in enumerate(order)]


def random_matched_order(ranked, width, seed):
    """Each prefix matches the exact layer counts of the corresponding ranked prefix."""
    rng = random.Random(seed)
    excluded = defaultdict(set)
    for node in ranked:
        excluded[node['layer']].add(node['neuron'])
    result = []
    for node in ranked:
        layer = node['layer']
        choices = [i for i in range(width) if i not in excluded[layer]]
        if not choices:
            raise ValueError('No disjoint same-layer random control')
        neuron = rng.choice(choices)
        excluded[layer].add(neuron)
        result.append(dict(layer=layer, neuron=neuron))
    return result


@contextmanager
def edited_neurons(engine, state, nodes, mode, donor=None):
    if mode not in ('zero', 'resample', 'self'):
        raise ValueError(mode)
    grouped = defaultdict(list)
    for node in nodes:
        grouped[node['layer']].append(node['neuron'])
    if len({(n['layer'], n['neuron']) for n in nodes}) != len(nodes):
        raise ValueError('Duplicate intervention coordinates')
    position = state.subject_position
    if not 0 <= position < state.prompt_length:
        raise ValueError('Intervention must be inside the prompt')
    with managed_hooks() as hooks:
        for layer, neurons in grouped.items():
            if mode == 'resample':
                values = donor.activations[layer, donor.subject_position, neurons]
            elif mode == 'self':
                values = state.activations[layer, position, neurons]
            else:
                values = torch.zeros(len(neurons))
            def edit(module, args, neurons=neurons, values=values):
                # With generation KV caching, later calls contain only a new token.
                # The subject has already been edited in the cached prompt pass.
                if args[0].shape[1] < state.prompt_length:
                    return None
                changed = args[0].clone()
                changed[:, position, neurons] = values.to(changed.device, changed.dtype)
                return (changed, *args[1:])
            hooks.append(engine.layers[layer].mlp.down_proj.register_forward_pre_hook(edit))
        yield


class Pilot:
    def __init__(self, data, protocol, output):
        self.data_path, self.protocol_path, self.output = data, protocol, output
        self.dataset, self.config = read_json(data), read_json(protocol)
        self.people = self.dataset['people']
        self.templates = self.config['templates']
        if len(self.people) != 10 or len({p['id'] for p in self.people}) != 10:
            raise ValueError('Expected ten unique people')
        self.signature = dict(dataset_sha256=digest(data), protocol_sha256=digest(protocol))
        output.mkdir(parents=True, exist_ok=True)
        path = output/'manifest.json'
        self.manifest = read_json(path) if path.exists() else dict(
            signature=self.signature, created_at=datetime.now(timezone.utc).isoformat(), stages={})
        if self.manifest['signature'] != self.signature:
            raise ValueError('Inputs changed; use a new output directory')
        write_json(output/'dataset.json', self.dataset)
        write_json(output/'protocol.json', self.config)
        self.engine = None

    def begin(self, stage):
        self.stage_lock = (self.output/'.stage.lock').open('a')
        try:
            fcntl.flock(self.stage_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stage_lock.close()
            raise RuntimeError('Another stage is already running in this output directory') from None
        path = self.output/'manifest.json'
        if path.exists():
            self.manifest = read_json(path)
        prerequisites = {'mapping': ['baseline'], 'intervention': ['baseline', 'mapping']}
        for required in prerequisites.get(stage, []):
            if self.manifest['stages'].get(required, {}).get('status') != 'complete':
                raise RuntimeError(f'Complete {required} before {stage}')
        self.active_stage = stage
        source_hash = digest(__file__)
        snapshots = self.output/'code'
        snapshots.mkdir(exist_ok=True)
        legacy = self.output/f'runner-{stage}.py'
        if legacy.exists():
            (snapshots/f'{digest(legacy)}.py').write_bytes(legacy.read_bytes())
        snapshot = snapshots/f'{source_hash}.py'
        snapshot.write_bytes(Path(__file__).read_bytes())
        if stage in self.manifest['stages']:
            self.manifest.setdefault('previous_attempts', []).append(dict(stage=stage, **self.manifest['stages'][stage]))
        self.manifest['stages'][stage] = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                                             runner_sha256=source_hash, runner_snapshot=str(snapshot.relative_to(self.output)))
        write_json(self.output/'manifest.json', self.manifest)
        if not legacy.exists():
            legacy.write_bytes(Path(__file__).read_bytes())

    def finish(self, stage, **info):
        self.manifest = read_json(self.output/'manifest.json')
        self.manifest['stages'][stage].update(status='complete', finished_at=datetime.now(timezone.utc).isoformat(), **info)
        write_json(self.output/'manifest.json', self.manifest)
        self.stage_lock.close()

    def load_model(self):
        if self.engine is not None:
            return self.engine
        torch.manual_seed(self.config['seed'])
        random.seed(self.config['seed'])
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.engine = Engine()
        e = self.engine
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; run in the GPU-enabled WSL environment')
        from transformers import AutoModelForCausalLM, AutoTokenizer
        revision = self.config['model_revision']
        e.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=True)
        e.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=revision, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation='eager').to('cuda').eval().requires_grad_(False)
        e.layers = e.model.model.layers
        from huggingface_hub import try_to_load_from_cache
        config_path = try_to_load_from_cache(MODEL, 'config.json', revision=revision)
        if not isinstance(config_path, str):
            raise ValueError('Pinned model config is not cached')
        e.revision = Path(config_path).parent.name
        if MODEL != self.config['model'] or e.revision != self.config['model_revision']:
            raise ValueError('Local model revision differs from frozen protocol')
        environment = dict(model=MODEL, revision=e.revision, device=torch.cuda.get_device_name(),
                           dtype='bfloat16', attention='eager', tf32=False,
                           versions={p: importlib.metadata.version(p) for p in
                                     ['torch', 'transformers', 'numpy', 'pandas', 'matplotlib', 'pyarrow']},
                           uv_lock_sha256=digest(ROOT/'uv.lock'))
        write_json(self.output/'environment.json', environment)
        return e

    def record_path(self, person_id, template_id):
        return self.output/'baseline'/person_id/f'{template_id}.json'

    def load_state(self, person_id, template_id, tensors=True):
        record = read_json(self.record_path(person_id, template_id))
        if tensors and digest(self.output/record['tensor_file']) != record['tensor_sha256']:
            raise ValueError('Tensor checksum mismatch')
        values = torch.load(self.output/record['tensor_file'], weights_only=True, map_location='cpu') if tensors else {}
        return SimpleNamespace(**values, record=record, prompt_length=record['prompt_length'],
                               target_ids=record['target_ids'], subject_position=record['subject_positions'][-1],
                               ids=torch.tensor([record['input_ids']], device='cuda') if tensors else None)

    def baseline(self):
        self.begin('baseline')
        e = self.load_model()
        elapsed = time.perf_counter()
        completed = 0
        for person in self.people:
            for template in self.templates:
                path = self.record_path(person['id'], template['id'])
                if path.exists():
                    state = self.load_state(person['id'], template['id'])
                    del state
                    completed += 1
                    continue
                prompt = template['text'].format(name=person['name'])
                positions = subject_positions(e.tokenizer, prompt, person['name'])
                summary = e.analyze(prompt, person['target'])
                a = e.require(summary['id'])
                p = a.ids[:, :a.prompt_length]
                generation = e.model.generation_config.to_dict()
                generation.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=0)
                from transformers import GenerationConfig
                with torch.inference_mode():
                    generated = e.model.generate(input_ids=p, attention_mask=torch.ones_like(p),
                                                 generation_config=GenerationConfig.from_dict(generation),
                                                 max_new_tokens=self.config['generation_max_new_tokens'],
                                                 pad_token_id=e.tokenizer.eos_token_id)
                text = e.tokenizer.decode(generated[0, a.prompt_length:], skip_special_tokens=True)
                tensor_file = Path('tensors')/person['id']/f"{template['id']}.pt"
                destination = self.output/tensor_file
                destination.parent.mkdir(parents=True, exist_ok=True)
                tmp = destination.with_suffix('.tmp')
                torch.save(dict(activations=a.activations, gradients=a.gradients, residuals=a.residuals), tmp)
                tmp.replace(destination)
                record = dict(person_id=person['id'], name=person['name'], sport=person['sport'],
                              template_id=template['id'], split=template['split'], prompt=prompt,
                              target=person['target'], target_ids=a.target_ids, prompt_length=a.prompt_length,
                              input_ids=a.ids[0].tolist(), subject_positions=positions, tokens=summary['tokens'],
                              baseline=summary['baseline'], generation=text, generated_sport=answer_sport(text),
                              correct=answer_sport(text)==person['sport'], source_analysis_id=a.id,
                              analysis_seconds=summary['elapsed_seconds'], peak_vram_gb=summary['peak_vram_gb'],
                              layer_token_importance=summary['layer_token_importance'],
                              tensor_file=str(tensor_file), tensor_sha256=digest(destination),
                              tensor_bytes=destination.stat().st_size)
                write_json(path, record)
                completed += 1
                print(f"baseline {completed}/40 {person['name']} {template['id']} correct={record['correct']} "
                      f"p={record['baseline']['probability']:.4f} answer={text[:70]!r}", flush=True)
                # Keep the UI engine's reference alive only until this record is persisted.
                e.analyses.clear()
                e.analysis = None
                del a, generated
                gc.collect()
        candidates = []
        width = e.model.config.intermediate_size
        for index, person in enumerate(self.people):
            scores = []
            for template in self.templates:
                if template['split'] == 'selection':
                    state = self.load_state(person['id'], template['id'])
                    position = state.subject_position
                    scores.append(state.activations[:, position]*state.gradients[:, position])
                    del state
            ranked = rank_candidates(scores, max(self.config['k_values']))
            rng = random.Random(self.config['seed']+index)
            sports = sorted({p['sport'] for p in self.people if p['sport'] != person['sport']})
            rng.shuffle(sports)
            donors = [rng.choice([p['id'] for p in self.people if p['sport']==s])
                      for s in sports[:self.config['donors']]]
            controls = [random_matched_order(ranked, width, self.config['seed']+index*100+r)
                        for r in range(self.config['random_repeats'])]
            candidates.append(dict(person_id=person['id'], ranked=ranked, random_controls=controls, donors=donors))
        write_json(self.output/'candidates.json', dict(signature=self.signature, people=candidates,
                                                     ranking=self.config['ranking']))
        self.finish('baseline', completed=completed, seconds=time.perf_counter()-elapsed)

    def mapping(self):
        self.begin('mapping')
        e = self.load_model()
        candidates = read_json(self.output/'candidates.json')['people']
        # The J-Lens service uses an analysis only for tensor shape and output destination.
        state = self.load_state(self.people[0]['id'], self.templates[0]['id'])
        r = state.record
        a = Analysis(r['source_analysis_id'], r['prompt'], r['target'], state.ids, state.target_ids,
                     state.prompt_length, state.activations, state.gradients, {}, state.residuals)
        e.analysis = a
        e.retain(a)
        lens = JLensService(e)
        lens.load()
        observations = defaultdict(list)
        for person in candidates:
            for selection, nodes in [('selected', person['ranked'][:self.config['mapping_top_n']]),
                                     ('random_control', person['random_controls'][0][:self.config['mapping_top_n']])]:
                for rank, node in enumerate(nodes, 1):
                    for template in self.templates:
                        baseline = self.load_state(person['person_id'], template['id'])
                        layer, neuron = node['layer'], node['neuron']
                        activation = float(baseline.activations[layer, baseline.subject_position, neuron])
                        attribution = activation*float(baseline.gradients[layer, baseline.subject_position, neuron])
                        observations[(layer, neuron)].append(dict(
                            person_id=person['person_id'], selection=selection, rank=rank,
                            template_id=template['id'], split=template['split'], activation=activation,
                            pole=1 if activation>0 else -1 if activation<0 else 0, attribution=attribution))
                        del baseline
        mapped = []
        verified = {}
        for number, ((layer, neuron), contexts) in enumerate(sorted(observations.items()), 1):
            for kind in catalog.KINDS:
                path = catalog.CACHE/self.config['catalog_revision']/kind/f'L{layer:02d}.parquet'
                if not path.exists():
                    raise FileNotFoundError(f'Offline catalog missing: {path}')
                if str(path) not in verified:
                    provenance = read_json(path.with_suffix('.provenance.json'))
                    checksum = digest(path)
                    if checksum != provenance['sha256'] or provenance['revision'] != self.config['catalog_revision']:
                        raise ValueError('Catalog checksum/revision mismatch')
                    verified[str(path)] = checksum
            card = catalog.get_neuron(layer, neuron, revision=self.config['catalog_revision'])
            if card['errors']:
                raise RuntimeError(card['errors'])
            for kind, evidence in card['evidence'].items():
                if len(evidence) != 2 or {row['pole'] for row in evidence} != {-1, 1}:
                    raise ValueError(f'Incomplete signed catalog rows for {layer}:{neuron}/{kind}')
                if any(row['layer'] != layer or row['neuron'] != neuron for row in evidence):
                    raise ValueError('Catalog coordinate mismatch')
            jlens = lens.neuron(a.id, layer, neuron)
            card_path = Path('mapping')/f'L{layer:02d}-N{neuron}.json'
            write_json(self.output/card_path, dict(catalog=card, jlens=jlens, observations=contexts))
            mapped.append(dict(layer=layer, neuron=neuron, file=str(card_path), observations=contexts))
            print(f'mapping {number}/{len(observations)} L{layer}:N{neuron}', flush=True)
        write_json(self.output/'mapping-index.json', dict(
            model_revision=e.revision, catalog_revision=self.config['catalog_revision'],
            weight_identity='Model ID/shape match; exact catalog weight revision is not supplied',
            jlens_sha256=digest(LENS_PATH), verified_catalog_files=verified, neurons=mapped))
        self.finish('mapping', neurons=len(mapped), verified_catalog_files=len(verified))

    def prediction(self, state):
        with torch.inference_mode():
            return self.engine.prediction(self.engine.model(input_ids=state.ids, use_cache=False).logits, state)

    def generate(self, state):
        with torch.inference_mode():
            inputs = state.ids[:, :state.prompt_length]
            generated = self.engine.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                max_new_tokens=self.config['generation_max_new_tokens'],
                pad_token_id=self.engine.tokenizer.eos_token_id,
                temperature=None, top_p=None, top_k=None, use_cache=True)
        return self.engine.tokenizer.decode(generated[0, state.prompt_length:], skip_special_tokens=True)

    def intervene(self):
        self.begin('intervention')
        e = self.load_model()
        hypotheses = self.output/'role-hypotheses.json'
        if not hypotheses.exists():
            raise FileNotFoundError('Record role-hypotheses.json after mapping and before intervention')
        hypothesis_data = read_json(hypotheses)
        hypothesis_sha = digest(hypotheses)
        path = self.output/'interventions.jsonl'
        old = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if any(row['hypotheses_sha256'] != hypothesis_sha for row in old):
            raise ValueError('Hypotheses changed after interventions started')
        completed = {row['key'] for row in old}
        candidates = read_json(self.output/'candidates.json')['people']
        counter = len(old)
        started = time.perf_counter()
        with path.open('a') as stream:
            for candidate in candidates:
                person_id = candidate['person_id']
                for template in self.templates:
                    if template['split'] != 'evaluation':
                        continue
                    state = self.load_state(person_id, template['id'])
                    donors = {p: self.load_state(p, template['id']) for p in candidate['donors']}
                    baseline = self.prediction(state)
                    baseline_error = abs(baseline['log_probability']-state.record['baseline']['log_probability'])
                    if baseline_error > self.config['restoration_logprob_tolerance']:
                        raise ValueError('Reloaded baseline differs from recorded baseline')
                    experiments = [('self', 'selected', None, candidate['ranked'][:1])]
                    for k in self.config['k_values']:
                        selected = candidate['ranked'][:k]
                        experiments.append(('zero', 'selected', None, selected))
                        for donor in candidate['donors']:
                            experiments.append(('resample', 'selected', donor, selected))
                            for repeat, control in enumerate(candidate['random_controls']):
                                experiments.append(('resample', f'random_{repeat}', donor, control[:k]))
                    for rank in self.config['single_neuron_ranks']:
                        if rank != 1:
                            for donor in candidate['donors']:
                                experiments.append(('resample', f'single_rank_{rank}', donor,
                                                    [candidate['ranked'][rank-1]]))
                    for node in hypothesis_data.get('cross_neurons', []):
                        experiments.append(('zero', f"cross_L{node['layer']}_N{node['neuron']}", None,
                                            [dict(layer=node['layer'], neuron=node['neuron'])]))
                    for mode, selection, donor_id, nodes in experiments:
                        key = '|'.join([person_id, template['id'], mode, selection, donor_id or '-', str(len(nodes))])
                        if key in completed:
                            continue
                        donor = donors.get(donor_id)
                        with torch.inference_mode(), edited_neurons(e, state, nodes, mode, donor):
                            after = self.prediction(state)
                            # Full answers for candidate interventions, including multi-token aliases.
                            # Random controls use the canonical-target scoring metric only.
                            needs_generation = selection == 'selected' or selection.startswith(('single_', 'cross_'))
                            generation = self.generate(state) if needs_generation else None
                        if mode == 'self' and generation != state.record['generation']:
                            raise RuntimeError('Self-patching changed greedy generation')
                        restored = self.prediction(state)
                        error = abs(restored['log_probability']-baseline['log_probability'])
                        restored_ok = (error <= self.config['restoration_logprob_tolerance'] and
                                       restored['top_tokens'][0]['id']==baseline['top_tokens'][0]['id'])
                        if not restored_ok:
                            raise RuntimeError('Baseline failed to restore after intervention')
                        estimate = 0.0
                        for node in nodes:
                            l, n, p = node['layer'], node['neuron'], state.subject_position
                            new = (donor.activations[l, donor.subject_position, n] if mode=='resample'
                                   else state.activations[l, p, n] if mode=='self' else 0.0)
                            estimate += float((new-state.activations[l, p, n])*state.gradients[l, p, n])
                        # Scoring forward and free generation have the same first-step logits.
                        top_sport = answer_sport(after['top_tokens'][0]['text'])
                        record = dict(key=key, person_id=person_id, template_id=template['id'],
                                      mode=mode, selection=selection, donor_id=donor_id, k=len(nodes),
                                      nodes=[dict(layer=n['layer'], neuron=n['neuron']) for n in nodes],
                                      position=state.subject_position, baseline=baseline, after=after,
                                      delta_log_probability=after['log_probability']-baseline['log_probability'],
                                      estimated_delta_log_probability=estimate, top_token_sport=top_sport,
                                      baseline_top_token_sport=answer_sport(baseline['top_tokens'][0]['text']),
                                      generation=generation,
                                      generated_sport=answer_sport(generation) if generation is not None else None,
                                      generation_correct=(answer_sport(generation)==state.record['sport']) if generation is not None else None,
                                      restoration_error=error, hook_restored=True,
                                      hypotheses_sha256=hypothesis_sha)
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                        stream.flush()
                        completed.add(key)
                        counter += 1
                    print(f'intervention {person_id} {template["id"]} rows={counter} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
                    del state, donors
        self.finish('intervention', rows=counter, seconds_this_invocation=time.perf_counter()-started,
                    hypotheses_sha256=hypothesis_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['baseline', 'mapping', 'intervention'])
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    pilot = Pilot(args.data, args.protocol, args.output)
    try:
        getattr(pilot, {'intervention': 'intervene'}.get(args.stage, args.stage))()
    except Exception as exc:
        if getattr(pilot, 'active_stage', None) == args.stage:
            pilot.manifest = read_json(pilot.output/'manifest.json')
            entry = pilot.manifest['stages'].setdefault(args.stage, {})
            entry.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            write_json(pilot.output/'manifest.json', pilot.manifest)
        raise
    finally:
        if getattr(pilot, 'stage_lock', None) is not None:
            pilot.stage_lock.close()


if __name__ == '__main__':
    main()
