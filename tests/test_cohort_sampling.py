import math
import pytest

from neuron_basis.cohort_sampling import stratify, summarize_months, atp_peak_evidence_eligible


@pytest.mark.parametrize('rank,year,field,expected',[
    (1,1963,'No. 1 (1963, Ned Potter)',False),
    (8,1928,'No. 8 in USTA Singles (1928)',False),
    (3,1999,'No. 3 (1999)',True),
    (201,1999,'No. 201 (1999)',False),
    (3,2021,'No. 3 (2021)',False),
])
def test_atp_peak_not_confused_with_historical_or_domestic_rank(rank,year,field,expected):
    assert atp_peak_evidence_eligible(dict(peak_singles_rank=rank,peak_achieved_year=year,peak_field=field)) is expected


def months():
    return [dict(timestamp=f'{y}{m:02}0100',views=366 if y==2024 else 365,
                 project='en.wikipedia',access='all-access',agent='user')
            for y in (2022,2023,2024) for m in range(1,13)]


def test_leap_year_and_median():
    s=summarize_months(months())
    assert s['annual_daily_means']=={'2022':12,'2023':12,'2024':12}
    assert s['fame_log1p']==pytest.approx(math.log(13))


def test_observed_zero_is_not_missing():
    m=months();m[0]['views']=0
    result=summarize_months(m)
    assert result['annual_views']['2022']==11*365
    assert result['median_daily_views']==12


@pytest.mark.parametrize('change',['duplicate','missing','scope','negative'])
def test_invalid_months_rejected(change):
    m=months()
    if change=='duplicate':m[-1]=m[0]
    if change=='missing':m.pop()
    if change=='scope':m[0]['agent']='all-agents'
    if change=='negative':m[0]['views']=-1
    with pytest.raises(ValueError):summarize_months(m)


def test_selection_is_order_independent_and_exact():
    rows=[dict(qid=f'Q{x}',fame_log1p=float(x)) for x in range(100)]
    a,r,meta=stratify(rows,sport='tennis')
    b,_,_=stratify(list(reversed(rows)),sport='tennis')
    assert [x['qid'] for x in a]==[x['qid'] for x in b]
    assert len(a)==20 and len(r)==80
    assert meta['strata']=={f'Q{q}':25 for q in range(1,5)}
    assert {x['qid'] for x in a}.isdisjoint(x['qid'] for x in r)


def test_ties_are_not_artificially_split():
    rows=[dict(qid=f'Q{x}',fame_log1p=1.) for x in range(100)]
    with pytest.raises(ValueError,match='Too few'):stratify(rows,sport='golf')


def test_duplicate_identity_rejected():
    rows=[dict(qid='Q1',fame_log1p=float(x)) for x in range(100)]
    with pytest.raises(ValueError,match='Duplicate'):stratify(rows,sport='golf')
