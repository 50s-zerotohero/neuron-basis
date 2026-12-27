from experiments.report_supplement_expansion_metadata import pair_ceiling
from scripts.collect_supplement_expansion_metadata import resolve_bare_name, multisport_contexts, apply_multisport_review


def test_pair_ceiling_does_not_use_old_highs_as_new_frame_controls():
    assert pair_ceiling(3, 24, 0, 0, 10, 0) == 3
    assert pair_ceiling(0, 13, 0, 0, 4, 3) == 3


def test_original_pool_new_lows_can_reuse_old_controls_without_exceeding_four():
    assert pair_ceiling(3, 24, 1, 0, 0, 0) == 4
    assert pair_ceiling(7, 24, 0, 0, 0, 0) == 4


def test_new_cohort_can_supply_the_missing_pairs():
    assert pair_ceiling(0, 20, 0, 0, 4, 4) == 4
    assert pair_ceiling(3, 24, 0, 0, 2, 1) == 4


def test_bare_name_resolution_follows_normalization_and_multiple_redirects():
    body = {'query': {'normalized': [{'from': 'A_B', 'to': 'A B'}],
        'redirects': [{'from': 'A B', 'to': 'Other'}, {'from': 'Other', 'to': 'Athlete'}],
        'pages': [{'title': 'Athlete', 'pageprops': {'wikibase_item': 'Q123'}}]}}
    assert resolve_bare_name(body, 'A_B') == 'Q123'
    assert resolve_bare_name(body, 'Unknown') is None


def test_redirect_cycle_does_not_confirm_identity():
    body = {'query': {'redirects': [{'from': 'A', 'to': 'B'}, {'from': 'B', 'to': 'A'}],
                       'pages': [{'title': 'A', 'pageprops': {'wikibase_item': 'Q123'}}]}}
    assert resolve_bare_name(body, 'A') is None


def test_multisport_context_is_a_review_flag_including_family_false_positives():
    assert multisport_contexts('His uncle played in the NFL.', 'basketball')
    assert multisport_contexts('He played minor league baseball.', 'basketball')
    assert not multisport_contexts('He played professional basketball in the NBA.', 'basketball')


def test_context_review_does_not_rescue_wrong_identity():
    p = dict(source_eligible=False, source_status='not_qualified',
             source_reason='bare_name_ambiguous_or_wrong_entity;multisport_context_review_pending')
    result = apply_multisport_review(p, {'exclude': False})
    assert result['source_eligible'] is False
    assert result['source_reason'] == 'bare_name_ambiguous_or_wrong_entity'


def test_false_positive_context_can_clear_the_only_review_gate():
    p = dict(source_eligible=False, source_status='not_qualified', source_reason='multisport_context_review_pending')
    assert apply_multisport_review(p, {'exclude': False})['source_eligible'] is True
    assert apply_multisport_review(p, {'exclude': True})['source_reason'] == 'documented_professional_multisport'
