"""Offline, strict reconstruction of historical canonical Wikipedia titles.

No model outcomes or network access. Public logs cannot establish the absence of
suppressed/deleted history; callers must report that limitation.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import date, datetime, timedelta
import calendar
import math
import statistics

START = '2022-01-01T00:00:00Z'
END = '2025-01-01T00:00:00Z'


def norm(title):
    return title.replace('_', ' ').strip()


def matching_moves(events, pageid):
    """logpage, rather than pageid of the surviving redirect, identifies a move."""
    found = {}
    for event in events:
        if int(event.get('logpage', 0)) != int(pageid):
            continue
        params = event.get('params', {})
        if event.get('ns') != 0 or params.get('target_ns') != 0:
            raise ValueError('Article moved across namespace boundary')
        if not params.get('target_title'):
            raise ValueError('Missing move target')
        found[event['logid']] = event
    return sorted(found.values(), key=lambda e: (e['timestamp'], e['logid']))


def reconstruct(start_title, end_title, current_title, moves, cutoff):
    """Validate a continuous move chain against two historical sitelink anchors."""
    current = norm(start_title)
    if not current or not end_title or not current_title:
        raise ValueError('Missing title anchor')
    unique = {m['logid']: m for m in moves}
    relevant = sorted((m for m in unique.values() if START <= m['timestamp'] <= cutoff),
                      key=lambda m: (m['timestamp'], m['logid']))
    end_checked = False
    for event in relevant:
        if event['timestamp'] > END and not end_checked:
            if current != norm(end_title):
                raise ValueError('End anchor disagrees with move chain')
            end_checked = True
        if current != norm(event['title']):
            raise ValueError(f'Discontinuous move chain: {current} -> {event["title"]}')
        current = norm(event['params']['target_title'])
    if not end_checked and current != norm(end_title):
        raise ValueError('End anchor disagrees with move chain')
    if current != norm(current_title):
        raise ValueError('Current title disagrees with historical move chain')

    day_titles = {}
    current = norm(start_title)
    by_day = {}
    for event in relevant:
        if event['timestamp'] < END:
            by_day.setdefault(event['timestamp'][:10], []).append(event)
    day = date(2022, 1, 1)
    while day < date(2025, 1, 1):
        titles = {current}
        for event in by_day.get(day.isoformat(), []):
            current = norm(event['params']['target_title'])
            titles.add(current)
        day_titles[day.strftime('%Y%m%d00')] = sorted(titles)
        day += timedelta(days=1)
    return day_titles


def summarize_totals(totals):
    if set(totals) != {'2022', '2023', '2024'}:
        raise ValueError('Three complete years required')
    if any(type(v) is not int or v < 0 for v in totals.values()):
        raise ValueError('Invalid annual count')
    means = {y: v / (366 if calendar.isleap(int(y)) else 365) for y, v in totals.items()}
    median = statistics.median(means.values())
    return dict(annual_views=totals, annual_daily_means=means,
                median_daily_views=median, fame_log1p=math.log1p(median),
                total_views=sum(totals.values()))


def aggregate_days(day_titles, series):
    """series maps title to timestamp->count. Missing days are errors, never zero."""
    expected = set(reconstruct('X', 'X', 'X', [], END))
    if set(day_titles) != expected:
        raise ValueError('Require exactly all 1096 UTC days')
    totals = {str(y): 0 for y in (2022, 2023, 2024)}
    lower = totals.copy()
    for day, titles in day_titles.items():
        if not titles:
            raise ValueError('Day without canonical title')
        counts = [series[t][day] for t in set(titles)]
        if any(type(v) is not int or v < 0 for v in counts):
            raise ValueError('Invalid daily count')
        totals[day[:4]] += sum(counts)
        lower[day[:4]] += min(counts)
    return summarize_totals(totals), summarize_totals(lower)


def classify(value, cutpoints):
    if not math.isfinite(value):
        raise ValueError('Nonfinite fame')
    if len(cutpoints) != 3 or list(cutpoints) != sorted(cutpoints):
        raise ValueError('Invalid cutpoints')
    return f'Q{bisect_left(cutpoints, value) + 1}'
