"""Publication precision, no modified-date substitution, explicit source coverage."""
from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())/'src'))
from trading_system.data.pfe_news import canonical_url,publication_value,extract_publication,validate_news_rows


@pytest.mark.parametrize('value',['2026-01-21','2026-01-21T00:00:00Z','2026-01-21T07:00:00'])
def test_no_invented_publication_midnight_or_zone(value):
    day,clock=publication_value(value)
    assert day=='2026-01-21' and clock is None


def test_reported_aware_clock_kept():
    day,clock=publication_value('2026-01-21T07:00:00-05:00')
    assert day=='2026-01-21' and clock=='2026-01-21T12:00:00+00:00'


def test_modified_date_is_not_original_publication():
    source=b'<meta property="article:modified_time" content="2026-01-21T07:00:00Z"><h1>Report</h1>'
    result=extract_publication(source,'Report')
    assert result['published_at'] is None and result['published_date'] is None
    assert result['modified_values']==['2026-01-21T07:00:00Z']


def test_explicit_metadata_only_date_is_retained():
    source=b'<meta property="article:published_time" content="2026-01-21"><h1>Report</h1>'
    result=extract_publication(source,'Report')
    assert result['published_date']=='2026-01-21' and result['published_at'] is None


def test_conflicting_metadata_is_not_silently_selected():
    source=b'<meta name="date" content="2026-01-21"><meta property="article:published_time" content="2026-01-22">'
    result=extract_publication(source,'Report')
    assert result['publication_issues'] and result['published_date'] is None


def test_jsonld_modified_not_substituted():
    source=b'<script type="application/ld+json">{"@type":"NewsArticle","dateModified":"2026-02-01","datePublished":"2026-01-21T12:00:00Z"}</script>'
    result=extract_publication(source,'Report')
    assert result['published_at']=='2026-01-21T12:00:00+00:00'
    assert result['modified_values']==['2026-02-01']


def test_page_has_no_date_then_unknown():
    assert extract_publication(b'<h1>Report</h1>','Report')['publication_precision']=='unknown'


@pytest.mark.parametrize('url',['http://example.com/news','https://name:password@example.com/news','https://example.com/news?token=abc'])
def test_source_is_explicit_credential_free_https(url):
    with pytest.raises(ValueError):canonical_url(url)


def test_no_fabricated_coverage_and_no_backdating():
    articles=pd.DataFrame([dict(article_id='a',url='https://example.com/a',received_at='2026-10-16T12:00Z',
        available_at='2026-10-16T12:00Z',published_at=None,publication_precision='day',coverage_status='unknown')])
    links=pd.DataFrame([dict(article_id='a',entity_id='issuer:A')])
    validate_news_rows(articles,links)
    with pytest.raises(ValueError):validate_news_rows(articles.assign(coverage_status='covered'),links)
    with pytest.raises(ValueError):validate_news_rows(articles.assign(available_at='2026-01-21T12:00Z'),links)
    with pytest.raises(ValueError):validate_news_rows(articles,links.assign(article_id='orphan'))
