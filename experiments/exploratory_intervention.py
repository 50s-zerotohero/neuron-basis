"""Fixed 8-pair exploratory pilot: held-out baseline, M2 selection, mapping, ablation.

All model/catalog access is local. E1/E2 never select people or neurons. Earlier
artifacts are read-only. Random controls, k, positions and pairing are frozen
before the first new evaluation response.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import gc
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import torch

from neuron_basis import catalog
from neuron_basis.answer_scoring import classify_answer
from neuron_basis.engine import Analysis, managed_hooks
from neuron_basis.jlens import JLensService, LENS_PATH
from .cohort100_baseline import Baseline
from .factual_recall_pilot import ROOT, digest, read_json, write_json, subject_positions, rank_candidates, random_matched_order
from .review_factual_recall_pilot import Review, review_edit
from scripts.freeze_supplement_title_audit import verify as verify_frozen

DATA = ROOT / 'data/factual_recall/exploratory-intervention-v5'
OUTPUT = ROOT / 'results/factual_recall/exploratory-intervention-v5'


def freeze_inputs():
    verify_frozen()
    path = DATA / 'protocol.json'
    if path.exists():
        return path
    DATA.mkdir(parents=True, exist_ok=True)
    prior = ROOT / 'results/factual_recall/supplement-expansion-screening-v4'
    for relative, expected in read_json(prior / 'artifact-manifest.json').items():
        assert digest(ROOT / relative) == expected, relative
    source = prior / 'balanced-proposal.json'
    people = read_json(source)['people']
    assert len(people) == len({p['qid'] for p in people}) == 16
    assert Counter(p['fame_stratum'] for p in people) == dict(Q1=8, Q4=8)
    pairs = []
    for sport in ('basketball', 'baseball'):
        for cohort in ('original_735', 'new_source_cohort_2'):
            low = [p for p in people if p['sport'] == sport and p['source_cohort'] == cohort and p['fame_stratum'] == 'Q1']
            high = [p for p in people if p['sport'] == sport and p['source_cohort'] == cohort and p['fame_stratum'] == 'Q4']
            assert len(low) == len(high)
            for i, (l, h) in enumerate(zip(low, high), 1):
                pairs.append(dict(pair_id=f'{sport}|{cohort}|{i}', sport=sport, source_cohort=cohort,
                                  low_id=l['qid'], high_id=h['qid']))
    assert len(pairs) == 8
    for p in people:
        p['id'] = p['qid']
        p['pair_id'] = next(r['pair_id'] for r in pairs if p['qid'] in (r['low_id'], r['high_id']))
        reference = ('results/factual_recall/supplement-screening-v1' if p['source_cohort'] == 'original_735'
                     else 'results/factual_recall/supplement-expansion-screening-v4')
        p['selection_references'] = {t:f'{reference}/screening/{p["qid"]}/{t}.json' for t in ('select_1', 'select_2')}
        for reference_path in p['selection_references'].values():
            r = read_json(ROOT / reference_path)
            assert r['correct'] and r['split'] == 'selection' and r['name'] == p['name']
    write_json(DATA / 'dataset.json', dict(status='user_approved_exploratory_pilot', source=str(source.relative_to(ROOT)),
        source_sha256=digest(source), people=people, pairs=pairs))
    previous = read_json(prior / 'protocol.json')
    templates = read_json(ROOT / 'data/factual_recall/pilot10-protocol-v3.json')['templates']
    config = dict(version=5, purpose='Exploratory intervention in the fixed 8 pairs, not the 20-pair group study',
        seed=previous['seed'], model=previous['model'], model_revision=previous['model_revision'],
        aliases=previous['aliases'], scorer_path=previous['scorer_path'], scorer_sha256=previous['scorer_sha256'],
        generation_max_new_tokens=12, dtype='bfloat16', attention='eager', tf32=False,
        templates=templates, k_values=[1, 5, 20, 100], random_repeats=3, mapping_top_n=3,
        candidate_objective='margin: signed activation times gradient summed over virtual alias prefixes and averaged across S1/S2',
        candidate_position='final subject token only', intervention_position='final subject token only, never answer tokens',
        random_control='3 disjoint-from-top100, nested, same-layer-count sets; seed=20261226+100*person_index+repeat',
        ablation='zero selected or random MLP post-gate pre-down-projection coordinates',
        sham='identity clone of current-prefix values on selected top1 layer',
        primary_effect='correct-alias logprob drop minus mean of same-layer random drops, averaged over E1/E2 per person',
        no_exclusion_or_replacement_after_evaluation=True, unsupported_k='Keep person; report unavailable k if fewer than k positive M2 candidates',
        catalog_revision=catalog.REVISION, jlens_sha256=digest(LENS_PATH),
        lens_caveat='Model ID and dimensions match; exact catalog/J-Lens weight revision is unknown',
        restoration_tolerance=1e-5, selection_replication_tolerance=1e-5,
        authorization=dict(heldout_baseline=True, candidate_extraction=True, local_lens_mapping=True,
                           zero_ablation=True, same_layer_random_controls=True, resample_patching=False),
        interpretation='8 pairs, 2 sports, response-selected sample; exploratory individual mechanisms, no population or causal fame claim')
    write_json(path, config)
    preserved = dict(read_json(prior / 'preserved-original.json'))
    preserved.update(read_json(prior / 'artifact-manifest.json'))
    preserved[str((prior / 'artifact-manifest.json').relative_to(ROOT))] = digest(prior / 'artifact-manifest.json')
    write_json(DATA / 'preserved-original.json', preserved)
    return path


class ExploratoryPilot(Baseline):
    def __init__(self, output=OUTPUT):
        self.protocol_path = freeze_inputs()
        self.config = read_json(self.protocol_path)
        self.data_path = DATA / 'dataset.json'
        self.dataset = read_json(self.data_path)
        self.people = self.dataset['people']
        self.templates = self.config['templates']
        self.output = output
        self.engine = self.trie = None
        assert len(self.people) == 16 and len(self.dataset['pairs']) == 8
        assert digest(ROOT / self.config['scorer_path']) == self.config['scorer_sha256']
        self.signature = dict(dataset_sha256=digest(self.data_path), protocol_sha256=digest(self.protocol_path),
            scorer_sha256=self.config['scorer_sha256'], runner_sha256=digest(__file__),
            score_backend_sha256=digest(ROOT / 'experiments/review_factual_recall_pilot.py'),
            model_backend_sha256=digest(ROOT / 'experiments/factual_recall_pilot.py'),
            baseline_backend_sha256=digest(ROOT / 'experiments/cohort100_baseline.py'))
        output.mkdir(parents=True, exist_ok=True)
        self.manifest = read_json(output / 'manifest.json') if (output / 'manifest.json').exists() else dict(
            signature=self.signature, status='created', stages={}, baseline_records={}, interventions={})
        if self.manifest['signature'] != self.signature:
            raise ValueError('Frozen code/inputs changed; use a separate version')
        self.verify_original()

    def verify_original(self):
        verify_frozen()
        for relative, expected in read_json(DATA / 'preserved-original.json').items():
            assert digest(ROOT / relative) == expected, f'Protected data changed: {relative}'

    def record_path(self, pid, tid):
        return self.output / 'baseline' / pid / f'{tid}.json'

    def input_record(self, person, template):
        prompt = template['text'].format(name=person['name'])
        ids = self.engine.tokenizer.encode(prompt, add_special_tokens=False)
        positions = subject_positions(self.engine.tokenizer, prompt, person['name'])
        return dict(person_id=person['qid'], name=person['name'], sport=person['sport'], fame_stratum=person['fame_stratum'],
            pair_id=person['pair_id'], source_cohort=person['source_cohort'], template_id=template['id'], split=template['split'],
            prompt=prompt, input_ids=ids, prompt_length=len(ids), subject_positions=positions,
            subject_position=positions[-1])

    def capture_root(self, record):
        acts, residuals = {}, {}
        with torch.inference_mode(), managed_hooks() as hooks:
            for l, layer in enumerate(self.engine.layers):
                def pre(module, args, l=l):
                    acts[l] = args[0].detach()[0].cpu()
                def post(module, args, output, l=l):
                    hidden = output[0] if isinstance(output, tuple) else output
                    residuals[l] = hidden.detach()[0].cpu()
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
                hooks.append(layer.register_forward_hook(post))
            self.engine.model(input_ids=torch.tensor([record['input_ids']], device='cuda'), use_cache=False)
        assert len(acts) == len(residuals) == 36
        return dict(activations=torch.stack([acts[l] for l in range(36)]),
                    residuals_full=torch.stack([residuals[l] for l in range(36)]))

    def store_baseline(self, record, scores, generated, tensors):
        relative = Path('tensors') / record['person_id'] / f'{record["template_id"]}.pt'
        dest = self.output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix('.tmp')
        torch.save(tensors, tmp)
        tmp.replace(dest)
        label = classify_answer(generated['text'])
        record.update(scores=scores, generation=generated['text'], generation_details=generated,
            generated_label=label, correct=label == record['sport'], tensor_file=str(relative), tensor_sha256=digest(dest),
            signature=self.signature, intervention_applied=False)
        path = self.record_path(record['person_id'], record['template_id'])
        write_json(path, record)
        self.manifest['baseline_records'][record['person_id']+'/'+record['template_id']] = digest(path)
        self.save_manifest()

    def evaluation(self):
        self.load_model()
        for person in self.people:
            for t in self.templates:
                if t['split'] != 'evaluation':
                    continue
                path = self.record_path(person['qid'], t['id'])
                key = person['qid']+'/'+t['id']
                if path.exists() and self.manifest['baseline_records'].get(key) == digest(path):
                    continue
                record = self.input_record(person, t)
                scores = self.score(record)
                generation = self.generate(record)
                tensors = self.capture_root(record)
                self.store_baseline(record, scores, generation, tensors)
                print(f'evaluation {person["name"]} {t["id"]}: correct={record["correct"]}', flush=True)
                del tensors
        assert len([k for k in self.manifest['baseline_records'] if '/eval_' in k]) == 32

    def extract(self):
        self.load_model()
        candidates = []
        for index, person in enumerate(self.people):
            attributes = []
            for t in self.templates:
                if t['split'] != 'selection':
                    continue
                path = self.record_path(person['qid'], t['id'])
                key = person['qid']+'/'+t['id']
                if not path.exists() or self.manifest['baseline_records'].get(key) != digest(path):
                    record = self.input_record(person, t)
                    scores, tensors = Review.forward(self, record, gradients=True)
                    generated = self.generate(record)
                    reference_path = ROOT / person['selection_references'][t['id']]
                    reference = read_json(reference_path)
                    gaps = {m:abs(scores[m]-reference['scores'][m]) for m in ('canonical', 'alias_logmass', 'margin')}
                    assert max(gaps.values()) <= self.config['selection_replication_tolerance'], gaps
                    assert generated['text'] == reference['generation']
                    assert generated['token_ids'] == reference['generation_details']['token_ids']
                    record.update(selection_reference_path=str(reference_path.relative_to(ROOT)),
                                  selection_reference_sha256=digest(reference_path), selection_replication_gaps=gaps)
                    tensors.update(self.capture_root(record))
                    self.store_baseline(record, scores, generated, tensors)
                    del tensors
                    gc.collect()
                record = read_json(path)
                assert record['split'] == 'selection'
                tensors = torch.load(self.output / record['tensor_file'], map_location='cpu', weights_only=True)
                attributes.append(tensors['attribution_margin'])
                del tensors
            averaged = torch.stack(attributes).mean(0)
            positive = int((averaged > 0).sum())
            n = min(100, positive)
            ranked = rank_candidates(attributes, n) if n else []
            controls = [random_matched_order(ranked, 9728, self.config['seed']+100*index+r)
                        for r in range(self.config['random_repeats'])]
            candidates.append(dict(person_id=person['qid'], name=person['name'], sport=person['sport'],
                fame_stratum=person['fame_stratum'], pair_id=person['pair_id'], positive_candidates=positive,
                ranked=ranked, random_controls=controls,
                available_k=[k for k in self.config['k_values'] if k <= n]))
            write_json(self.output / 'candidates.json', dict(signature=self.signature, method='M2 margin',
                selection_templates_only=True, people=candidates))
            print(f'extract {index+1}/16 {person["name"]}: positive={positive}, top1={ranked[:1]}', flush=True)
        assert len(candidates) == 16

    def mapping(self):
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        self.load_model()
        candidates = read_json(self.output / 'candidates.json')['people']
        observations = defaultdict(list)
        for person in candidates:
            for t in self.templates:
                record = read_json(self.record_path(person['person_id'], t['id']))
                tensors = torch.load(self.output / record['tensor_file'], map_location='cpu', weights_only=True)
                for kind, nodes in [('selected', person['ranked'][:3]), ('random_control', person['random_controls'][0][:3])]:
                    for rank, node in enumerate(nodes, 1):
                        activation = float(tensors['activations'][node['layer'], record['subject_position'], node['neuron']])
                        observations[(node['layer'], node['neuron'])].append(dict(person_id=person['person_id'],
                            template_id=t['id'], selection=kind, rank=rank, activation=activation,
                            pole=1 if activation > 0 else -1 if activation < 0 else 0))
                del tensors
        first = read_json(self.record_path(self.people[0]['qid'], 'select_1'))
        tensors = torch.load(self.output / first['tensor_file'], map_location='cpu', weights_only=True)
        a = Analysis('exploratory-v5-mapping', first['prompt'], ' '+first['sport'],
            torch.tensor([first['input_ids']], device='cuda'), self.engine.tokenizer.encode(' '+first['sport'], add_special_tokens=False),
            first['prompt_length'], tensors['activations'], torch.empty(0), {}, tensors['residuals_full'])
        self.engine.analysis = a
        lens = JLensService(self.engine)
        lens.save = lambda analysis, name, payload: write_json(self.output / 'mapping-jlens' / name, payload)
        lens.load()
        index, verified = [], {}
        by_layer = defaultdict(list)
        for layer, neuron in observations:
            by_layer[layer].append(neuron)
        for layer in sorted(by_layer):
            tables = {}
            for kind in catalog.KINDS:
                path = catalog.CACHE / self.config['catalog_revision'] / kind / f'L{layer:02d}.parquet'
                if not path.exists():
                    raise FileNotFoundError(f'Local catalog missing: {path}')
                provenance = read_json(path.with_suffix('.provenance.json'))
                assert digest(path) == provenance['sha256'] and provenance['revision'] == self.config['catalog_revision']
                verified[str(path.relative_to(ROOT))] = digest(path)
                table = pq.read_table(path, use_threads=False)
                tables[kind] = table.filter(pc.is_in(table['neuron'], value_set=__import__('pyarrow').array(by_layer[layer])))
            for neuron in sorted(by_layer[layer]):
                evidence = {kind:table.filter(pc.equal(table['neuron'], neuron)).to_pylist() for kind,table in tables.items()}
                assert all(len(rows) == 2 and {r['pole'] for r in rows} == {-1, 1} for rows in evidence.values())
                jlens = lens.neuron(a.id, layer, neuron)
                relative = Path('mapping') / f'L{layer:02d}-N{neuron}.json'
                write_json(self.output / relative, dict(layer=layer, neuron=neuron,
                    catalog_revision=self.config['catalog_revision'], evidence=evidence,
                    catalog_url=f'https://neuron-lens.com/qwen3-4b/L{layer}/mlp{neuron}',
                    catalog_weight_revision_unknown=True, jlens=jlens, observations=observations[(layer, neuron)]))
                index.append(dict(layer=layer, neuron=neuron, file=str(relative), observations=observations[(layer, neuron)]))
                print(f'mapping {len(index)}/{len(observations)} L{layer}:N{neuron}', flush=True)
        write_json(self.output / 'mapping-index.json', dict(neurons=index, verified_catalog_files=verified,
            catalog_revision=self.config['catalog_revision'], jlens_sha256=digest(LENS_PATH),
            compatibility='Model ID/dimensions match; exact reference weight revision unknown'))
        self.engine.analysis = None
        del a, tensors, lens
        gc.collect()
        torch.cuda.empty_cache()

    def intervene(self):
        self.load_model()
        candidates = read_json(self.output / 'candidates.json')['people']
        for person in candidates:
            for t in self.templates:
                if t['split'] != 'evaluation':
                    continue
                record = read_json(self.record_path(person['person_id'], t['id']))
                clean = self.score(record)
                assert max(abs(clean[m]-record['scores'][m]) for m in ('canonical','alias_logmass','margin')) <= 1e-5
                state = SimpleNamespace(prompt_length=record['prompt_length'], subject_position=record['subject_position'])
                conditions = [('self', 'identity', 0, person['ranked'][:1])]
                for k in person['available_k']:
                    conditions.append(('zero', 'selected', 0, person['ranked'][:k]))
                    conditions.extend(('zero', 'random', repeat, nodes[:k]) for repeat,nodes in enumerate(person['random_controls']))
                for mode, selection, repeat, nodes in conditions:
                    key = f'{person["person_id"]}|{t["id"]}|{selection}|{repeat}|{len(nodes)}'
                    relative = Path('interventions') / person['person_id'] / f'{t["id"]}-{selection}-{repeat}-k{len(nodes)}.json'
                    path = self.output / relative
                    if path.exists() and self.manifest['interventions'].get(key) == digest(path):
                        continue
                    assert all(not layer.mlp.down_proj._forward_pre_hooks for layer in self.engine.layers)
                    with torch.inference_mode(), review_edit(self.engine, state, nodes, mode):
                        after = self.score(record)
                        generation = self.generate(record)
                    canonical_ids = self.engine.tokenizer.encode(self.config['aliases'][person['sport']][0], add_special_tokens=False)
                    assert len(canonical_ids) == 1, 'Root-only restoration requires single-token canonical answer'
                    with torch.inference_mode():
                        root = self.engine.model(input_ids=torch.tensor([record['input_ids']], device='cuda'), use_cache=False).logits[0,-1].float()
                    error = abs(float(root.log_softmax(-1)[canonical_ids[0]])-clean['canonical'])
                    assert error <= self.config['restoration_tolerance'], error
                    assert all(not layer.mlp.down_proj._forward_pre_hooks for layer in self.engine.layers)
                    if mode == 'self':
                        assert max(abs(after[m]-clean[m]) for m in ('canonical','alias_logmass','margin')) <= 1e-5
                        assert generation['token_ids'] == record['generation_details']['token_ids']
                    label = classify_answer(generation['text'])
                    write_json(path, dict(signature=self.signature, key=key, person_id=person['person_id'],
                        template_id=t['id'], split='evaluation', mode=mode, selection=selection, repeat=repeat, k=len(nodes),
                        nodes=[dict(layer=n['layer'], neuron=n['neuron']) for n in nodes], baseline=clean, after=after,
                        deltas={m:after[m]-clean[m] for m in ('canonical','alias_logmass','margin')},
                        generation=generation['text'], generation_details=generation, generated_label=label,
                        correct=label == person['sport'], baseline_correct=record['correct'], restoration_error=error))
                    self.manifest['interventions'][key] = digest(path)
                    self.save_manifest()
                restored = self.score(record)
                full_error = max(abs(restored[m]-clean[m]) for m in ('canonical','alias_logmass','margin'))
                assert full_error <= self.config['restoration_tolerance']
                write_json(self.output / 'restoration' / person['person_id'] / f'{t["id"]}.json', dict(full_alias_margin_error=full_error))
                print(f'intervention {person["name"]} {t["id"]}: records={len(self.manifest["interventions"])}', flush=True)

    def run(self, stages):
        with (self.output / '.stage.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write_json(self.output / 'dataset.json', self.dataset)
            write_json(self.output / 'protocol.json', self.config)
            sources = [Path(__file__), ROOT / 'experiments/cohort100_baseline.py',
                ROOT / 'experiments/factual_recall_pilot.py', ROOT / 'experiments/review_factual_recall_pilot.py',
                ROOT / 'neuron_basis/answer_scoring.py', ROOT / 'neuron_basis/jlens.py', ROOT / 'neuron_basis/catalog.py']
            for path in sources:
                write = self.output / 'code' / f'{path.stem}-{digest(path)}.py'
                write.parent.mkdir(exist_ok=True)
                write.write_bytes(path.read_bytes())
            self.manifest['status'] = 'running'
            self.save_manifest()
            for stage in stages:
                if self.manifest['stages'].get(stage, {}).get('status') == 'complete':
                    continue
                prerequisites = dict(evaluation=[], extract=['evaluation'], mapping=['extract'], intervene=['extract','mapping'])
                assert all(self.manifest['stages'].get(s, {}).get('status') == 'complete' for s in prerequisites[stage])
                started = time.perf_counter()
                self.manifest['stages'][stage] = dict(status='running', started_at=datetime.now(timezone.utc).isoformat())
                self.save_manifest()
                try:
                    getattr(self, stage)()
                    self.manifest['stages'][stage].update(status='complete', seconds=time.perf_counter()-started,
                        finished_at=datetime.now(timezone.utc).isoformat())
                    self.save_manifest()
                except BaseException as exc:
                    self.manifest['stages'][stage].update(status='failed', error=f'{type(exc).__name__}: {exc}')
                    self.manifest['status'] = 'failed'
                    self.save_manifest()
                    raise
            self.verify_original()
            self.manifest.update(status='complete' if all(self.manifest['stages'].get(s, {}).get('status') == 'complete'
                for s in ('evaluation','extract','mapping','intervene')) else 'partial',
                peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3, protected_inputs_unchanged=True)
            self.save_manifest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages', nargs='+', choices=['evaluation','extract','mapping','intervene'],
                        default=['evaluation','extract','mapping','intervene'])
    args = parser.parse_args()
    ExploratoryPilot().run(args.stages)
