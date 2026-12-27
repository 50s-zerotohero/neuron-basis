"""Approved 102-person S1/S2 screening, preserving all earlier artifacts.

Uses the unchanged baseline model/score/generation backend. Calibration uses
selection inputs only; no E1/E2 inputs, gradients, captures, or interventions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

import torch

from neuron_basis.answer_scoring import classify_answer
from .cohort100_baseline import Baseline
from .factual_recall_pilot import ROOT, digest, read_json, write_json, subject_positions
from scripts.freeze_supplement_title_audit import verify as verify_frozen

DATA = ROOT / 'data/factual_recall/supplement-expansion-screening-v4'
OUTPUT = ROOT / 'results/factual_recall/supplement-expansion-screening-v4'


def freeze_inputs():
    verify_frozen()
    protocol_path = DATA / 'protocol.json'
    if protocol_path.exists():
        return protocol_path
    DATA.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'data/factual_recall/supplement-expansion-metadata-v3/proposed-screening-roster.json'
    prior = ROOT / 'results/factual_recall/supplement-screening-v1'
    metadata = ROOT / 'results/factual_recall/supplement-expansion-metadata-v3'
    metadata_manifest = read_json(metadata / 'artifact-manifest.json')
    for path, expected in metadata_manifest.items():
        assert digest(ROOT / path) == expected, f'Metadata changed: {path}'
    proposal = read_json(source)
    assert len(proposal['people']) == 102 and proposal['selection_generations'] == 204
    people = []
    for p in proposal['people']:
        people.append(dict(p, person_id=p['qid'], fame_stratum=p['revised_fame_stratum'],
            final_draw_key=__import__('hashlib').sha256(
                f'20261226|supplement-expansion-v3|final|{p["sport"]}|{p["revised_fame_stratum"]}|{p["qid"]}'.encode()).hexdigest()))
    assert len({p['qid'] for p in people}) == 102
    previous = read_json(ROOT / 'data/factual_recall/cohort100/cohort100-candidates.json')['people']
    previous += read_json(ROOT / 'data/factual_recall/supplement-screening-v1/dataset.json')['people']
    assert not {p['qid'] for p in people} & {p['qid'] for p in previous}
    dataset = dict(status='user_approved_selection_screening_only', source_path=str(source.relative_to(ROOT)),
        source_sha256=digest(source), people=people)
    write_json(DATA / 'dataset.json', dataset)
    config = read_json(prior / 'protocol.json')
    config.update(version=4, purpose='Approved 102-person selection-only screening; no E1/E2 or interventions',
        roster_path=str((DATA / 'dataset.json').relative_to(ROOT)), roster_sha256=digest(DATA / 'dataset.json'),
        expected_people=102, expected_inputs=204,
        numerical_probe='Replay two frozen select_1 records; selection calibration is excluded from cohort counts',
        calibration_records=[str((prior / 'screening' / qid / 'select_1.json').relative_to(ROOT))
                             for qid in ('Q7817575', 'Q16847519')],
        analysis_plan=dict(pass_rule='Both select_1/select_2 correct with unchanged alias-aware scorer',
            roster_order='Exactly the user-approved proposed-screening-roster.json order',
            final_draw='SHA256(20261226|supplement-expansion-v3|final|sport|stratum|QID)',
            primary_balance='Within sport and source_cohort; retain frozen v2 pairs, add up to four total per sport',
            no_early_success_stopping=True, no_reselection_or_fame_redefinition=True,
            heldout_evaluation_not_run=True, operational_minimum='10 pairs and at least 3 paired sports; not power guarantee'))
    config.pop('probe_reference_people', None)
    config.pop('probe_reference', None)
    write_json(protocol_path, config)
    preserved = dict(metadata_manifest)
    preserved[str((metadata / 'artifact-manifest.json').relative_to(ROOT))] = digest(metadata / 'artifact-manifest.json')
    for path in (ROOT / 'data/factual_recall/frozen/supplement-title-audit-v2/release.json',
                 ROOT / 'data/factual_recall/frozen/supplement-title-audit-v2/snapshot-manifest.json'):
        preserved[str(path.relative_to(ROOT))] = digest(path)
    write_json(DATA / 'preserved-original.json', preserved)
    return protocol_path


class ExpansionScreening(Baseline):
    def __init__(self, protocol, output):
        self.protocol_path = protocol
        self.config = read_json(protocol)
        self.output = output
        self.data_path = ROOT / self.config['roster_path']
        self.dataset = read_json(self.data_path)
        self.people = self.dataset['people']
        self.templates = self.config['templates']
        assert len(self.people) == len({p['qid'] for p in self.people}) == 102
        assert len(self.templates) == 2 and {t['id'] for t in self.templates} == {'select_1', 'select_2'}
        assert all(t['split'] == 'selection' for t in self.templates)
        assert self.config['authorization']['screening_approved']
        assert not any(self.config['authorization'][k] for k in (
            'heldout_evaluation_approved_this_stage', 'candidate_extraction_approved_this_stage', 'interventions_approved_this_stage'))
        assert digest(self.data_path) == self.config['roster_sha256']
        assert digest(ROOT / self.config['scorer_path']) == self.config['scorer_sha256']
        self.preserved_path = protocol.parent / 'preserved-original.json'
        self.verify_original()
        self.engine = None
        self.trie = None
        self.signature = dict(dataset_sha256=digest(self.data_path), protocol_sha256=digest(protocol),
            scorer_sha256=self.config['scorer_sha256'], runner_sha256=digest(__file__),
            baseline_backend_sha256=digest(ROOT / 'experiments/cohort100_baseline.py'),
            review_backend_sha256=digest(ROOT / 'experiments/review_factual_recall_pilot.py'),
            pilot_backend_sha256=digest(ROOT / 'experiments/factual_recall_pilot.py'))
        output.mkdir(parents=True, exist_ok=True)
        self.manifest = read_json(output / 'manifest.json') if (output / 'manifest.json').exists() else dict(
            signature=self.signature, status='created', created_at=datetime.now(timezone.utc).isoformat(),
            records={}, heldout_inputs_run=0, interventions_run=False, candidate_extraction_run=False)
        if self.manifest['signature'] != self.signature:
            raise ValueError('Frozen inputs or code changed; use a new version')

    def verify_original(self):
        verify_frozen()
        for path, expected in read_json(self.preserved_path).items():
            assert digest(ROOT / path) == expected, f'Original metadata changed: {path}'

    def probe(self):
        records = []
        for relative in self.config['calibration_records']:
            path = ROOT / relative
            old = read_json(path)
            assert old['template_id'] == 'select_1' and old['split'] == 'selection'
            scores = self.score(old)
            generation = self.generate(old)
            gaps = {k:abs(scores[k]-old['scores'][k]) for k in ('canonical', 'alias_logmass', 'margin')}
            matches = generation['text'] == old['generation']
            tokens_match = generation['token_ids'] == old['generation_details']['token_ids']
            records.append(dict(reference_path=relative, reference_sha256=digest(path),
                split='selection', score_gaps=gaps, generation_matches=matches, token_ids_match=tokens_match,
                excluded_from_102_person_analysis=True))
            if max(gaps.values()) > self.config['probe_absolute_tolerance'] or not matches or not tokens_match:
                write_json(self.output / 'selection-calibration.json', records)
                raise RuntimeError('Selection-only calibration differs from frozen reference')
        write_json(self.output / 'selection-calibration.json', records)
        self.manifest.update(selection_calibration_complete=True, calibration_selection_inputs_run=len(records))
        self.save_manifest()
        print('Selection-only calibration matched; no held-out inputs used', flush=True)

    def run(self):
        with (self.output / '.stage.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for filename, value in [('dataset.json', self.dataset), ('protocol.json', self.config),
                                    ('preserved-original.json', read_json(self.preserved_path))]:
                write_json(self.output / filename, value)
            snapshots = self.output / 'code'
            snapshots.mkdir(exist_ok=True)
            for path in (Path(__file__), ROOT / 'experiments/cohort100_baseline.py',
                         ROOT / 'experiments/review_factual_recall_pilot.py', ROOT / 'experiments/factual_recall_pilot.py',
                         ROOT / 'neuron_basis/answer_scoring.py', ROOT / 'neuron_basis/engine.py'):
                (snapshots / f'{path.stem}-{digest(path)}.py').write_bytes(path.read_bytes())
            self.manifest.update(status='running', started_at=datetime.now(timezone.utc).isoformat())
            self.save_manifest()
            started = time.perf_counter()
            try:
                engine = self.load_model()
                self.probe()
                for number, person in enumerate(self.people, 1):
                    for template in self.templates:
                        key = person['qid'] + '/' + template['id']
                        path = self.output / 'screening' / person['qid'] / f'{template["id"]}.json'
                        if path.exists() and self.manifest['records'].get(key) == digest(path):
                            assert read_json(path)['signature'] == self.signature
                            continue
                        assert all(not layer.mlp.down_proj._forward_pre_hooks for layer in engine.layers)
                        prompt = template['text'].format(name=person['name'])
                        ids = engine.tokenizer.encode(prompt, add_special_tokens=False)
                        positions = subject_positions(engine.tokenizer, prompt, person['name'])
                        inputs = dict(input_ids=ids, prompt_length=len(ids), subject_positions=positions, sport=person['sport'])
                        scores = self.score(inputs)
                        generated = self.generate(inputs)
                        label = classify_answer(generated['text'])
                        record = dict(**inputs, signature=self.signature, person_id=person['qid'], name=person['name'],
                            source_cohort=person['source_cohort'], fame_stratum=person['fame_stratum'],
                            fame_log1p=person['fame_log1p'], template_id=template['id'], split='selection', prompt=prompt,
                            generation=generated['text'], generation_details=generated, generated_label=label,
                            correct=label == person['sport'], classification_status='recognized' if label is not None else 'unclassified',
                            scores=scores, interventions_run=False, candidate_extraction_run=False)
                        write_json(path, record)
                        self.manifest['records'][key] = digest(path)
                        self.save_manifest()
                    if number % 10 == 0 or number == 102:
                        print(f'screening {number}/102 people; {len(self.manifest["records"])}/204 answers', flush=True)
                assert len(self.manifest['records']) == 204
                self.verify_original()
                self.manifest.update(status='complete', finished_at=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds_this_invocation=time.perf_counter()-started,
                    peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3, original_data_unchanged=True)
                self.save_manifest()
            except BaseException as exc:
                self.manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                self.save_manifest()
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    ExpansionScreening(freeze_inputs(), args.output).run()
