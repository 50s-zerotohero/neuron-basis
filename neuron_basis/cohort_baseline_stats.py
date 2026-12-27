"""Person-level ordinary-answer summaries; no model or GPU dependencies."""
from __future__ import annotations

from collections import Counter
import math


def person_summary(records):
    if len(records)!=4 or len({r['template_id'] for r in records})!=4:
        raise ValueError('Expected four unique templates per person')
    if len({r['person_id'] for r in records})!=1:raise ValueError('Mixed people')
    selection=[r for r in records if r['split']=='selection']
    evaluation=[r for r in records if r['split']=='evaluation']
    if len(selection)!=2 or len(evaluation)!=2:raise ValueError('Expected 2+2 split')
    first=records[0]
    same=lambda rows:all(r['generated_label'] is not None for r in rows) and len({r['generated_label'] for r in rows})==1
    sc=sum(r['correct'] for r in selection);ec=sum(r['correct'] for r in evaluation)
    return dict(person_id=first['person_id'],name=first['name'],sport=first['sport'],
        fame_stratum=first['fame_stratum'],fame_log1p=first['fame_log1p'],
        selection_correct=sc,evaluation_correct=ec,all_correct=sc+ec,
        evaluation_accuracy=ec/2,selection_accuracy=sc/2,all_accuracy=(sc+ec)/4,
        known_state='stable_known' if sc==2 else 'unstable' if sc==1 else 'not_correct_on_selection',
        selection_both_correct=sc==2,evaluation_both_correct=ec==2,all_four_correct=sc+ec==4,
        evaluation_label_agreement=same(evaluation),all_label_agreement=same(records),
        evaluation_stable_wrong=same(evaluation) and ec==0,
        evaluation_both_unclassified=all(r['generated_label'] is None for r in evaluation),
        all_raw_text_identical=len({r['generation'] for r in records})==1,
        unclassified_inputs=sum(r['generated_label'] is None for r in records),
        evaluation_unclassified_inputs=sum(r['generated_label'] is None for r in evaluation),
        mean_evaluation_alias_probability=sum(r['scores']['alias_probability'] for r in evaluation)/2,
        evaluation_labels=[r['generated_label'] for r in evaluation],
        selection_labels=[r['generated_label'] for r in selection])


def summarize_group(people):
    if not people:raise ValueError('Empty group')
    n=len(people)
    return dict(people=n,evaluation_responses=2*n,selection_responses=2*n,all_responses=4*n,
        evaluation_correct=sum(r['evaluation_correct'] for r in people),
        evaluation_accuracy=sum(r['evaluation_accuracy'] for r in people)/n,
        selection_correct=sum(r['selection_correct'] for r in people),
        selection_accuracy=sum(r['selection_accuracy'] for r in people)/n,
        all_correct=sum(r['all_correct'] for r in people),all_accuracy=sum(r['all_accuracy'] for r in people)/n,
        stable_known=sum(r['selection_both_correct'] for r in people),
        selection_unstable=sum(r['known_state']=='unstable' for r in people),
        selection_not_correct=sum(r['known_state']=='not_correct_on_selection' for r in people),
        evaluation_both_correct=sum(r['evaluation_both_correct'] for r in people),
        all_four_correct=sum(r['all_four_correct'] for r in people),
        evaluation_label_agreement=sum(r['evaluation_label_agreement'] for r in people),
        evaluation_stable_wrong=sum(r['evaluation_stable_wrong'] for r in people),
        evaluation_both_unclassified=sum(r['evaluation_both_unclassified'] for r in people),
        all_label_agreement=sum(r['all_label_agreement'] for r in people),
        all_raw_text_identical=sum(r['all_raw_text_identical'] for r in people),
        unclassified_inputs=sum(r['unclassified_inputs'] for r in people),
        mean_evaluation_alias_probability=sum(r['mean_evaluation_alias_probability'] for r in people)/n)


def adequacy(people):
    low=[p for p in people if p['fame_stratum']=='Q1' and p['selection_both_correct']]
    high=[p for p in people if p['fame_stratum']=='Q4' and p['selection_both_correct']]
    paired=sorted({p['sport'] for p in low}.intersection(p['sport'] for p in high))
    return dict(q1_stable_known=len(low),q4_stable_known=len(high),paired_sports=paired,
        sufficient_by_operational_rule=len(low)>=10 and len(high)>=10 and len(paired)>=3,
        is_power_guarantee=False)
