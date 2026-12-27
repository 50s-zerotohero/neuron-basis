"""Same-ten-person review: alias-aware scoring and contrastive candidate selection."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from neuron_basis.answer_scoring import AliasTrie, classify_answer
from neuron_basis import catalog
from neuron_basis.engine import Analysis, managed_hooks
from neuron_basis.jlens import JLensService, LENS_PATH
from .factual_recall_pilot import (
    DATA, ROOT, Pilot, digest, edited_neurons, random_matched_order,
    rank_candidates, read_json, write_json,
)

PROTOCOL = ROOT/'data/factual_recall/pilot10-protocol-v3.json'
OUTPUT = ROOT/'results/factual_recall/pilot10-v3'
METHOD_METRIC = {'legacy': 'canonical', 'alias_logmass': 'alias_logmass', 'margin': 'margin'}


@contextmanager
def review_edit(engine, state, nodes, mode, donor=None):
    # Self is an identity edit at the current prefix, not a clamp to a differently
    # shaped historical forward's bfloat16 values. Other edits match v2 exactly.
    if mode=='self':
        with managed_hooks() as hooks:
            for layer in sorted({n['layer'] for n in nodes}):
                def identity(module,args):
                    return (args[0].clone(), *args[1:])
                hooks.append(engine.layers[layer].mlp.down_proj.register_forward_pre_hook(identity))
            yield
    else:
        with edited_neurons(engine,state,nodes,mode,donor):
            yield


def detached_scores(scores, trie):
    masses = scores['label_logmasses'].detach().cpu()
    return dict(canonical=float(scores['canonical'].detach()),
                alias_logmass=float(scores['alias_logmass'].detach()),
                margin=float(scores['margin'].detach()),
                alias_probability=math.exp(float(scores['alias_logmass'].detach())),
                label_logmasses=dict(zip(trie.labels, masses.tolist())),
                event_logprobs=scores['event_logprobs'].detach().cpu().tolist(),
                restricted_prediction=trie.labels[int(masses.argmax())])


class Review(Pilot):
    def __init__(self, data, protocol, output):
        super().__init__(data, protocol, output)
        self.reference = ROOT/self.config['reference_directory']
        for key, filename in [('reference_candidates_sha256', 'candidates.json'),
                              ('reference_interventions_sha256', 'interventions.jsonl'),
                              ('reference_protocol_sha256', 'protocol.json')]:
            if digest(self.reference/filename) != self.config[key]:
                raise ValueError(f'Reference changed: {filename}')
        self.reference_candidates = read_json(self.reference/'candidates.json')['people']
        reference_protocol = read_json(self.reference/'protocol.json')
        for field in ['templates','model','model_revision','catalog_revision','seed','k_values','donors','random_repeats']:
            if self.config[field] != reference_protocol[field]:
                raise ValueError(f'Controlled comparison changed {field}')
        if self.signature['dataset_sha256'] != read_json(self.reference/'manifest.json')['signature']['dataset_sha256']:
            raise ValueError('Controlled comparison changed the ten-person dataset')
        self.trie = None

    def begin(self, stage):
        super().begin(stage)
        source_hash = digest(__file__)
        path = self.output/'code'/f'review-{source_hash}.py'
        path.write_bytes(Path(__file__).read_bytes())
        scoring_path = ROOT/'neuron_basis/answer_scoring.py'
        scoring_hash = digest(scoring_path)
        (self.output/'code'/f'scoring-{scoring_hash}.py').write_bytes(scoring_path.read_bytes())
        self.manifest['stages'][stage].update(review_runner_sha256=source_hash,
                                            scoring_sha256=scoring_hash,
                                            review_runner_snapshot=str(path.relative_to(self.output)))
        write_json(self.output/'manifest.json', self.manifest)

    def load_model(self):
        e = super().load_model()
        if self.trie is None:
            self.trie = AliasTrie(e.tokenizer, self.config['aliases'])
            write_json(self.output/'alias-events.json', self.trie.metadata())
        return e

    def legacy_record(self, person, template):
        return read_json(self.reference/'baseline'/person/f'{template}.json')

    def legacy_state(self, person, template):
        record = self.legacy_record(person, template)
        tensor_path = self.reference/record['tensor_file']
        if digest(tensor_path) != record['tensor_sha256']:
            raise ValueError('Reference tensor changed')
        values = torch.load(tensor_path, map_location='cpu', weights_only=True)
        return SimpleNamespace(**values, record=record, prompt_length=record['prompt_length'],
                               target_ids=record['target_ids'], subject_position=record['subject_positions'][-1],
                               ids=torch.tensor([record['input_ids']], device='cuda'))

    def forward(self, record, gradients=False):
        e = self.engine
        prompt_ids = record['input_ids'][:record['prompt_length']]
        position = record['subject_positions'][-1]
        captured, residuals = defaultdict(list), {}
        prefix_logits = []
        with torch.set_grad_enabled(gradients), managed_hooks() as hooks:
            if gradients:
                for layer, block in enumerate(e.layers):
                    def capture(module, args, layer=layer):
                        captured[layer].append(args[0])
                    hooks.append(block.mlp.down_proj.register_forward_pre_hook(capture))
                    def residual(module, args, output, layer=layer):
                        hidden = output[0] if isinstance(output, tuple) else output
                        if layer not in residuals:
                            residuals[layer] = hidden.detach()[0, :record['prompt_length']].float().cpu()
                    hooks.append(block.register_forward_hook(residual))
            for prefix in self.trie.prefixes:
                ids = torch.tensor([prompt_ids+list(prefix)],device='cuda')
                if gradients:
                    embeddings = e.model.get_input_embeddings()(ids).detach().requires_grad_(True)
                    output = e.model(inputs_embeds=embeddings,use_cache=False)
                else:
                    output = e.model(input_ids=ids,use_cache=False)
                prefix_logits.append(output.logits[0,-1])
            logits = torch.stack(prefix_logits)
            scores = self.trie.scores(logits, record['sport'])
            result = detached_scores(scores, self.trie)
            if not gradients:
                return result, None
            source_acts = torch.stack([torch.cat([x.detach()[:,position].float().cpu() for x in captured[l]])
                                       for l in range(len(e.layers))])
            tensors = dict(source_activations=source_acts, residuals=torch.stack(list(residuals.values())))
            for index, metric in enumerate(['canonical', 'alias_logmass', 'margin']):
                inputs = [x for l in range(len(e.layers)) for x in captured[l]]
                grads = torch.autograd.grad(scores[metric],inputs,retain_graph=index<2)
                branch_count = len(self.trie.prefixes)
                source_grads = torch.stack([torch.cat([g[:,position].float().cpu() for g in grads[l*branch_count:(l+1)*branch_count]])
                                            for l in range(len(e.layers))])
                tensors[f'gradients_{metric}'] = source_grads
                tensors[f'attribution_{metric}'] = (source_acts*source_grads).sum(1)
                del grads, source_grads
            return result, tensors

    def probe(self):
        self.begin('probe')
        e = self.load_model()
        records = []
        for person in ['michael_jordan', 'tomas_holmstrom']:
            record = self.legacy_record(person, 'eval_1')
            with torch.inference_mode():
                score, _ = self.forward(record)
                sequential = []
                for _, _, suffix in self.trie.events:
                    terms = []
                    for step,token in enumerate(suffix):
                        p = record['input_ids'][:record['prompt_length']]+list(suffix[:step])
                        logits = e.model(input_ids=torch.tensor([p],device='cuda'),use_cache=False).logits[0,-1].float()
                        terms.append(float(logits.log_softmax(-1)[token]))
                    sequential.append(sum(terms))
            gap = max(abs(a-b) for a,b in zip(sequential, score['event_logprobs']))
            old_gap = abs(score['canonical']-record['baseline']['log_probability'])
            records.append(dict(person_id=person, max_trie_vs_sequential_gap=gap,
                                canonical_vs_v2_gap=old_gap, scores=score))
            print('probe', person, 'trie gap', gap, 'legacy gap', old_gap, flush=True)
        if max(r['max_trie_vs_sequential_gap'] for r in records)>self.config['numerical_probe_logprob_tolerance']:
            raise RuntimeError('Trie score differs materially from sequential conditional scoring')
        if max(r['canonical_vs_v2_gap'] for r in records)>1e-5:
            raise RuntimeError('Canonical root score no longer matches v2')
        write_json(self.output/'numerical-probe.json', records)
        self.finish('probe', examples=len(records))

    def baseline(self):
        self.begin('baseline')
        self.load_model()
        if self.manifest['stages'].get('probe', {}).get('status') != 'complete':
            raise RuntimeError('Complete numerical probe before baseline')
        for person in self.people:
            for template in self.templates:
                path = self.record_path(person['id'], template['id'])
                if path.exists():
                    r = read_json(path)
                    if r.get('tensor_file') and digest(self.output/r['tensor_file']) != r['tensor_sha256']:
                        raise ValueError('Review tensor checksum mismatch')
                    continue
                old = self.legacy_record(person['id'], template['id'])
                scores, tensors = self.forward(old, gradients=template['split']=='selection')
                record = dict(person_id=person['id'], name=person['name'], sport=person['sport'],
                              template_id=template['id'], split=template['split'], prompt=old['prompt'],
                              generation=old['generation'], revised_generated_label=classify_answer(old['generation']),
                              revised_correct=classify_answer(old['generation'])==person['sport'],
                              legacy_correct=old['correct'], scores=scores,
                              legacy_canonical_logprob=old['baseline']['log_probability'],
                              canonical_numerical_gap=scores['canonical']-old['baseline']['log_probability'],
                              reference_tensor_file=str(self.reference/old['tensor_file']),
                              reference_tensor_sha256=old['tensor_sha256'])
                if tensors is not None:
                    tensor_file = Path('tensors')/person['id']/f"{template['id']}.pt"
                    dest = self.output/tensor_file
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    temp = dest.with_suffix('.tmp')
                    torch.save(tensors, temp)
                    temp.replace(dest)
                    record.update(tensor_file=str(tensor_file), tensor_sha256=digest(dest),
                                  max_source_branch_activation_gap=float((tensors['source_activations']-tensors['source_activations'][:, :1]).abs().max()))
                write_json(path, record)
                print('baseline', person['name'], template['id'], 'mass', round(scores['alias_probability'],4),
                      'margin', round(scores['margin'],3), flush=True)
                del tensors
                gc.collect()
        methods = {}
        for method in self.config['methods']:
            candidate_people = []
            for index, reference in enumerate(self.reference_candidates):
                if method=='legacy':
                    candidate_people.append(reference)
                    continue
                scores = []
                for template in self.templates:
                    if template['split']=='selection':
                        record = read_json(self.record_path(reference['person_id'], template['id']))
                        tensors = torch.load(self.output/record['tensor_file'], map_location='cpu', weights_only=True)
                        scores.append(tensors[f'attribution_{method}'])
                        del tensors
                ranked = rank_candidates(scores, max(self.config['k_values']))
                controls = [random_matched_order(ranked, self.engine.model.config.intermediate_size,
                                                self.config['seed']+index*100+r)
                            for r in range(self.config['random_repeats'])]
                candidate_people.append(dict(person_id=reference['person_id'], ranked=ranked,
                                             random_controls=controls, donors=reference['donors']))
            methods[method] = candidate_people
        write_json(self.output/'candidates.json', dict(methods=methods, signature=self.signature))
        self.finish('baseline', inputs=40, selection_inputs=20)

    def mapping(self):
        self.begin('mapping')
        e = self.load_model()
        methods = read_json(self.output/'candidates.json')['methods']
        observations = defaultdict(list)
        # Local catalog mapping is independent of the choice of objective.
        for method, people in methods.items():
            for person in people:
                states = {t['id']: self.legacy_state(person['person_id'], t['id']) for t in self.templates}
                for selection, nodes in [('selected', person['ranked'][:3]),
                                         ('random_control', person['random_controls'][0][:3])]:
                    for rank, node in enumerate(nodes, 1):
                        l,n = node['layer'],node['neuron']
                        for t in self.templates:
                            state = states[t['id']]
                            activation = float(state.activations[l,state.subject_position,n])
                            observations[(l,n)].append(dict(method=method, person_id=person['person_id'],
                                rank=rank, selection=selection, template_id=t['id'], split=t['split'],
                                activation=activation, pole=1 if activation>0 else -1 if activation<0 else 0))
                del states
        state = self.legacy_state(self.people[0]['id'], self.templates[0]['id'])
        r = state.record
        a = Analysis(r['source_analysis_id'],r['prompt'],r['target'],state.ids,state.target_ids,
                     state.prompt_length,state.activations,state.gradients,{},state.residuals)
        e.analysis = a
        e.retain(a)
        lens = JLensService(e)
        lens.load()
        verified, index = {}, []
        for number, ((l,n), obs) in enumerate(sorted(observations.items()),1):
            for kind in catalog.KINDS:
                path = catalog.CACHE/self.config['catalog_revision']/kind/f'L{l:02d}.parquet'
                if str(path) not in verified:
                    if not path.exists():
                        raise FileNotFoundError(path)
                    checksum = digest(path)
                    provenance = read_json(path.with_suffix('.provenance.json'))
                    if checksum != provenance['sha256'] or provenance['revision'] != self.config['catalog_revision']:
                        raise ValueError('Catalog checksum/revision mismatch')
                    verified[str(path)] = checksum
            card = catalog.get_neuron(l,n,revision=self.config['catalog_revision'])
            if card['errors']:
                raise RuntimeError(card['errors'])
            for rows in card['evidence'].values():
                if len(rows)!=2 or {r['pole'] for r in rows}!={-1,1} or any(r['layer']!=l or r['neuron']!=n for r in rows):
                    raise ValueError('Catalog coordinate/pole mismatch')
            jlens = lens.neuron(a.id,l,n)
            file = Path('mapping')/f'L{l:02d}-N{n}.json'
            write_json(self.output/file,dict(catalog=card,jlens=jlens,observations=obs))
            index.append(dict(layer=l,neuron=n,file=str(file),observations=obs))
            print(f'mapping {number}/{len(observations)} L{l}:N{n}',flush=True)
        write_json(self.output/'mapping-index.json',dict(neurons=index,verified_catalog_files=verified,
            catalog_revision=self.config['catalog_revision'],model_revision=e.revision,jlens_sha256=digest(LENS_PATH),
            compatibility='Model ID/shape matched; exact catalog weight revision is unknown'))
        self.finish('mapping',neurons=len(index))

    def intervene(self):
        self.begin('intervention')
        self.load_model()
        methods = read_json(self.output/'candidates.json')['methods']
        legacy_rows = [json.loads(line) for line in (self.reference/'interventions.jsonl').read_text().splitlines()]
        old_rows = {r['key']:r for r in legacy_rows}
        path = self.output/'interventions.jsonl'
        existing = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        completed = {r['key'] for r in existing}
        count = len(existing)
        started = time.perf_counter()
        for method, people in methods.items():
            for person in people:
                for template in self.templates:
                    if template['split']!='evaluation':
                        continue
                    pid,tid = person['person_id'],template['id']
                    state = self.legacy_state(pid,tid)
                    donors = {p:self.legacy_state(p,tid) for p in person['donors']}
                    baseline,_ = self.forward(state.record)
                    experiments = []
                    if method=='legacy':
                        for row in legacy_rows:
                            if row['person_id']==pid and row['template_id']==tid:
                                experiments.append((row['mode'],row['selection'],row['donor_id'],row['nodes']))
                    else:
                        experiments.append(('self','selected',None,person['ranked'][:1]))
                        for k in self.config['k_values']:
                            nodes = person['ranked'][:k]
                            experiments.append(('zero','selected',None,nodes))
                            for donor in person['donors']:
                                experiments.append(('resample','selected',donor,nodes))
                                for rep,control in enumerate(person['random_controls']):
                                    experiments.append(('resample',f'random_{rep}',donor,control[:k]))
                        for rank in self.config['single_neuron_ranks']:
                            if rank!=1:
                                for donor in person['donors']:
                                    experiments.append(('resample',f'single_rank_{rank}',donor,[person['ranked'][rank-1]]))
                    with path.open('a') as stream:
                        for mode,selection,donor_id,nodes in experiments:
                            old_key = '|'.join([pid,tid,mode,selection,donor_id or '-',str(len(nodes))])
                            key = method+'|'+old_key
                            if key in completed:
                                continue
                            donor = donors.get(donor_id)
                            with torch.inference_mode(),review_edit(self.engine,state,nodes,mode,donor):
                                after,_ = self.forward(state.record)
                                if method=='legacy':
                                    generation = old_rows[old_key]['generation']
                                    generation_origin = 'frozen v2, same coordinates/donor'
                                elif selection=='selected' or selection.startswith('single_'):
                                    generation = self.generate(state)
                                    generation_origin = 'new greedy generation'
                                else:
                                    generation,generation_origin = None,None
                            # Hooks are managed for all layers. Check the unedited root after
                            # every intervention, and all alias branches at each block's end.
                            with torch.inference_mode():
                                root_logits = self.engine.model(input_ids=state.ids,use_cache=False).logits
                                canonical = float(self.engine.score(root_logits,state))
                            restoration = abs(canonical-baseline['canonical'])
                            if restoration>1e-5:
                                raise RuntimeError('Unedited canonical score failed to restore')
                            if method!='legacy' and mode=='self' and generation!=state.record['generation']:
                                raise RuntimeError('Self-patching changed generation')
                            delta = {m:after[m]-baseline[m] for m in ['canonical','alias_logmass','margin']}
                            record = dict(key=key,method=method,person_id=pid,template_id=tid,mode=mode,
                                selection=selection,donor_id=donor_id,k=len(nodes),
                                nodes=[dict(layer=n['layer'],neuron=n['neuron']) for n in nodes],
                                baseline=baseline,after=after,deltas=delta,restoration_error=restoration,
                                generation=generation,generation_origin=generation_origin,
                                revised_generated_label=classify_answer(generation) if generation is not None else None,
                                revised_correct=classify_answer(generation)==state.record['sport'] if generation is not None else None,
                                reference_canonical_delta=old_rows[old_key]['delta_log_probability'] if method=='legacy' else None)
                            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                            stream.flush()
                            completed.add(key)
                            count += 1
                    restored,_ = self.forward(state.record)
                    full_restoration = max(abs(restored[m]-baseline[m]) for m in ['canonical','alias_logmass','margin'])
                    if full_restoration>1e-5:
                        raise RuntimeError('Full alias/margin scores failed to restore at block end')
                    write_json(self.output/'restoration'/method/pid/f'{tid}.json',
                               dict(canonical_each_condition=True,full_alias_margin_error=full_restoration))
                    print(f'intervention {method} {pid} {tid} rows={count} elapsed={time.perf_counter()-started:.1f}s',flush=True)
                    del state,donors
        self.finish('intervention',rows=count,seconds_this_invocation=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['probe','baseline','mapping','intervention'])
    parser.add_argument('--protocol',type=Path,default=PROTOCOL)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args = parser.parse_args()
    review = Review(DATA,args.protocol,args.output)
    try:
        getattr(review,'intervene' if args.stage=='intervention' else args.stage)()
    except Exception as exc:
        if getattr(review,'active_stage',None)==args.stage:
            review.manifest = read_json(review.output/'manifest.json')
            review.manifest['stages'][args.stage].update(status='failed',error=f'{type(exc).__name__}: {exc}')
            write_json(review.output/'manifest.json',review.manifest)
        raise
    finally:
        if getattr(review,'stage_lock',None) is not None:
            review.stage_lock.close()


if __name__=='__main__':
    main()
