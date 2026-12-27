"""Offline inventory and resource scenarios for the proposed next cohort.

Reads frozen historical observations. Does not select new people, query any API,
load a tokenizer/model, rescore answers, or authorize further experiments.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/factual_recall/supplement-expansion-plan-v3'
SPORTS = ('basketball', 'baseball', 'tennis', 'golf', 'ice_hockey')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def csvwrite(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def chance_at_least_four(n, p):
    return 1 - sum(math.comb(n, k) * p**k * (1-p)**(n-k) for k in range(4))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from scripts.freeze_supplement_title_audit import verify
    receipt = verify()
    with (ROOT / 'data/factual_recall/cohort100/eligible-pool.csv').open(encoding='utf-8-sig') as f:
        pool = list(csv.DictReader(f))
    original = read(ROOT / 'data/factual_recall/cohort100/cohort100-candidates.json')['people']
    audited = read(ROOT / 'data/factual_recall/supplement-title-audit-v2/revised-dataset.json')['people']
    measured = {p['qid'] for p in original + audited}
    remaining = [p for p in pool if p['qid'] not in measured]
    assert len(remaining) == 315 and len(measured) == 420
    counts = Counter((p['sport'], p['fame_stratum']) for p in remaining)
    inventory = []
    deficits = []
    frame_inventory = []
    summary = read(ROOT / 'results/factual_recall/supplement-title-audit-v2/summary.json')
    old_baseline = read(ROOT / 'results/factual_recall/cohort100-baseline-v1/summary.json')
    for sport in SPORTS:
        c = next(c for c in summary['by_sport'] if c['sport'] == sport)
        deficits.append(dict(sport=sport, current_q1_passed=c['q1_passed'],
            current_q4_passed=c['q4_passed'], current_balanced_each=c['balanced_per_group'],
            target_each=4, extra_low_passers_minimum=max(0, 4-c['q1_passed']),
            extra_high_passers_minimum=max(0, 4-c['q4_passed']),
            extra_pairs_needed=4-c['balanced_per_group']))
        q2_baseline = next(c for c in old_baseline['cells'] if c['sport'] == sport and c['fame_stratum'] == 'Q2')
        inventory.append(dict(sport=sport, old_q2_unmeasured=counts[(sport, 'Q2')],
            old_q3_unmeasured=counts[(sport, 'Q3')], old_q1_unmeasured=counts[(sport, 'Q1')],
            old_q4_unmeasured=counts[(sport, 'Q4')], title_audit_status='not_audited',
            historical_original100_q2_passed=q2_baseline['stable_known'],
            historical_original100_q2_n=q2_baseline['people'],
            historical_q2_fame_labels_audited=False))
        frame = read(ROOT / f'data/factual_recall/cohort100/frame-{sport}.json')
        frame_ids = {r['p'].rsplit('/', 1)[-1] for r in frame}
        prefame = read(ROOT / f'data/factual_recall/cohort100/prefame-{sport}.json')
        excluded = read(ROOT / f'data/factual_recall/cohort100/pre-exclusions-{sport}.json')
        reviewed = {r['qid'] for r in prefame + excluded}
        frame_inventory.append(dict(sport=sport, saved_frame_unique_people=len(frame_ids),
            previously_source_screened=len(frame_ids & reviewed),
            unreviewed_source_frame_people=len(frame_ids-reviewed),
            new_eligibility_verified=False, new_fame_verified=False))
    assert sum(d['extra_pairs_needed'] for d in deficits) == 13
    assert sum(d['extra_low_passers_minimum'] for d in deficits) == 13
    assert sum(d['extra_high_passers_minimum'] for d in deficits) == 0
    active_sports = [d['sport'] for d in deficits if d['extra_pairs_needed'] > 0]
    active_remaining = sum(p['sport'] in active_sports for p in remaining)
    assert len(active_sports) == 4 and active_remaining == 249
    scenarios = [dict(new_q1_candidates_in_one_sport=n, assumed_pass_probability=p,
        expected_passers=n*p, probability_at_least_four=chance_at_least_four(n, p),
        actual_prediction=False) for n in (40, 80) for p in (.02, .05, .10)]
    plan = dict(status='proposal_awaiting_user_confirmation', frozen_release=receipt['release_id'],
        metadata_collection_authorized=False, model_screening_authorized=False,
        heldout_evaluation_authorized=False, neuron_extraction_authorized=False,
        intervention_authorized=False, new_model_answers=0,
        recommended_route='Keep original Q1/Q4 numeric thresholds and extend the saved source frame',
        active_sports=active_sports, initially_prioritized_existing_candidates=active_remaining,
        first_metadata_stage='Audit the remaining 249 in the four sports with deficits without model calls; inspect at most 100 unreviewed frame IDs per active sport',
        metadata_maximum_after_separate_review='500 previously unreviewed frame IDs per active sport, subject to frame size',
        proposed_screening_batches=[dict(batch='new_wave_2', q1_per_sport_max=40, q4_per_sport_max=20,
            active_sports=active_sports, people_max=240, selection_generations_max=480, authorized=False),
            dict(batch='new_wave_3', q1_per_sport_max=40, q4_per_sport_max=20,
            active_sports=active_sports, people_max=240, selection_generations_max=480, authorized=False)],
        finish_each_approved_batch_even_if_target_reached=True,
        final_target_per_sport_per_group=4, final_target_per_group=20,
        final_allocation='n_s=min(4,sum_w min(L_s_w,H_s_w)); w=source cohort, independent of answer generation date',
        pairing_strata=['sport', 'source_cohort'],
        source_cohort_definitions={'original_735':'Frozen v2 plus audited remaining original-pool candidates',
            'new_source_cohort_2':'Newly qualified saved-frame candidates fixed before new model batch 2',
            'new_source_cohort_3':'Further saved-frame candidates fixed before new model batch 3'},
        original_pool_new_low_may_use_unused_frozen_high_controls=True,
        source_cohort_priority=['original_735', 'new_source_cohort_2', 'new_source_cohort_3'],
        within_wave_origin_priority=['remaining_original_pool', 'unreviewed_saved_frame'],
        random_order_recipe='SHA256(20261226|supplement-expansion-v3|stage|sport|stratum|QID)',
        screening='Unchanged select_1/select_2 and existing alias-aware scorer; require 2/2',
        heldout='Do not use E1/E2 for selection, replacement, or matching',
        q2_alternative='Separate low-to-moderate Q2 vs Q4 experiment, never relabel as Q1 or auto-switch',
        hard_stop='At approved cap or frame exhaustion; no threshold, name, prompt, or scoring rescue',
        no_guarantee_of_twenty_pairs=True)
    csvwrite(OUT / 'remaining-pool-inventory.csv', inventory)
    csvwrite(OUT / 'sport-deficits.csv', deficits)
    csvwrite(OUT / 'source-frame-inventory.csv', frame_inventory)
    csvwrite(OUT / 'budget-scenarios.csv', scenarios)
    write(OUT / 'proposal.json', plan)
    sources = [Path(__file__), ROOT / 'docs/factual-recall-supplement-expansion-plan.md',
               ROOT / 'scripts/freeze_supplement_title_audit.py']
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sources if p.exists()}
    write(OUT / 'planning-checks.json', dict(frozen_release_verified=True,
        unmeasured_pool_people=len(remaining), old_q2_unmeasured=sum(r['old_q2_unmeasured'] for r in inventory),
        old_q3_unmeasured=sum(r['old_q3_unmeasured'] for r in inventory), additional_pairs_needed=13,
        initially_prioritized_sports=len(active_sports), initially_prioritized_existing_candidates=active_remaining,
        candidate_source_eligibility_not_yet_verified=True, new_people_selected=0,
        new_model_answers=0, interventions_run=False, source_hashes=source_hashes))
    print(json.dumps(dict(status=plan['status'], frozen_release=receipt['release_id'],
        inventory=inventory, deficits=deficits, source_frames=frame_inventory,
        new_model_answers=0, interventions_run=False), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
