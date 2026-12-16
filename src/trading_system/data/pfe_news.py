"""Explicit primary-source news metadata; date-only is never a fake midnight."""
from __future__ import annotations
from datetime import datetime,timedelta,timezone
from html.parser import HTMLParser
import json
import re
from urllib.parse import urlsplit,urlunsplit

DATE_KEYS=frozenset(('article:published_time','datepublished','date','pubdate','publish-date',
    'publication_date','dc.date.issued','dcterms.created','parsely-pub-date','sailthru.date','og:published_time'))


def canonical_url(url):
    parts=urlsplit(url)
    if parts.scheme!='https' or not parts.hostname or parts.username or parts.password or parts.port not in (None,443):
        raise ValueError('Explicit credential-free HTTPS source required')
    if parts.query:raise ValueError('Use a clean primary URL, not tracking/query credentials')
    return urlunsplit(('https',parts.hostname,parts.path,'',''))


class NewsHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.metadata={};self.jsonld=[];self.titles=[];self._title=[];self._in_title=0
        self._json=[];self._in_json=False

    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='meta':
            key=(attrs.get('property') or attrs.get('name') or attrs.get('itemprop') or '').lower()
            if key and attrs.get('content'):self.metadata.setdefault(key,[]).append(attrs['content'])
        if tag in ('h1','title'):self._in_title+=1
        if tag=='script' and attrs.get('type','').lower()=='application/ld+json':self._in_json=True;self._json=[]

    def handle_endtag(self,tag):
        if tag in ('h1','title') and self._in_title:
            self._in_title-=1
            if not self._in_title:self.titles.append(' '.join(''.join(self._title).split()));self._title=[]
        if tag=='script' and self._in_json:
            try:self.jsonld.append(json.loads(''.join(self._json)))
            except (ValueError,TypeError):pass
            self._in_json=False

    def handle_data(self,text):
        if self._in_title:self._title.append(text)
        if self._in_json:self._json.append(text)


def json_articles(value):
    if isinstance(value,list):
        for item in value:yield from json_articles(item)
    elif isinstance(value,dict):
        kinds=value.get('@type',[]);kinds=[kinds] if isinstance(kinds,str) else kinds
        if set(kinds)&{'NewsArticle','Article','PressRelease','Report'}:yield value
        if '@graph' in value:yield from json_articles(value['@graph'])


def publication_value(value):
    """Preserve supplied precision; naive times and CMS midnights stay date-only."""
    if not isinstance(value,str):raise ValueError('Publication must be supplied text')
    value=value.strip()
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}',value):
        day=datetime.strptime(value,'%Y-%m-%d').date().isoformat();return day,None
    try:stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
    except ValueError:
        for pattern in ('%B %d, %Y','%b %d, %Y','%m/%d/%Y'):
            try:return datetime.strptime(value,pattern).date().isoformat(),None
            except ValueError:pass
        raise ValueError('Unsupported publication representation') from None
    day=stamp.date().isoformat()
    if stamp.tzinfo is None or (stamp.hour,stamp.minute,stamp.second,stamp.microsecond)==(0,0,0,0):
        return day,None
    return day,stamp.astimezone(timezone.utc).isoformat()


def extract_publication(body,text,*,reviewed_date=None,source_url=''):
    parsed=NewsHTML();parsed.feed(body.decode('utf-8-sig',errors='replace'))
    candidates=[]
    for key,values in parsed.metadata.items():
        if key in DATE_KEYS:
            candidates.extend((key,value) for value in values)
    for root in parsed.jsonld:
        for item in json_articles(root):
            if item.get('datePublished'):candidates.append(('jsonld.datePublished',item['datePublished']))
    accepted=[]
    for key,value in candidates:
        try:day,at=publication_value(value);accepted.append(dict(locator=key,source_value=value,date=day,at=at))
        except ValueError:continue
    issues=[]
    # A reviewed date must be visible in the document, or corroborated by dated
    # metadata. It is never a fiscal period inferred from another paragraph.
    visible_date=False
    if reviewed_date:
        from pfe.extraction.validation import date_in_evidence
        visible_date=date_in_evidence(reviewed_date,text)
    dates={r['date'] for r in accepted}
    day=None;at=None;basis='unknown'
    if reviewed_date and dates and any(d!=reviewed_date for d in dates):
        issues.append('Publication metadata conflicts with reviewed source date')
    elif reviewed_date and (visible_date or reviewed_date in dates):
        day=reviewed_date;basis='reviewed_publication_day_supported_by_source'
    elif len(dates)==1:
        day=next(iter(dates));basis='explicit_publication_metadata'
    elif len(dates)>1:issues.append('Conflicting publication dates in source metadata')
    elif reviewed_date:issues.append('Reviewed publication date not corroborated in archived source')
    if day:
        clocks={r['at'] for r in accepted if r['date']==day and r['at']}
        if len(clocks)==1:at=next(iter(clocks))
        elif len(clocks)>1:issues.append('Conflicting publication times; retain day only')
        # Federal Reserve gives an explicit release clock in the article body.
        if urlsplit(source_url).hostname=='www.federalreserve.gov':
            match=re.search(r'For release at\s+(\d{1,2}):(\d{2})\s*p\.m\.\s*(EDT|EST)',text,re.I)
            if match:
                offset=-4 if match[3].upper()=='EDT' else -5
                clock=datetime.fromisoformat(day).replace(hour=int(match[1])%12+12,minute=int(match[2]),
                    tzinfo=timezone(timedelta(hours=offset))).astimezone(timezone.utc).isoformat()
                if at and at!=clock:issues.append('Release clock disagrees with metadata');at=None
                else:at=clock;basis+=';explicit_Fed_release_clock'
    title=(parsed.metadata.get('og:title') or parsed.metadata.get('twitter:title') or parsed.titles or [''])[0]
    modified=[]
    for key in ('article:modified_time','datemodified','last-modified'):
        modified.extend(parsed.metadata.get(key,[]))
    for root in parsed.jsonld:
        modified.extend(item['dateModified'] for item in json_articles(root) if item.get('dateModified'))
    return dict(title=title.strip(),published_date=day,published_at=at,
        publication_precision='reported_timestamp' if at else 'day' if day else 'unknown',
        publication_evidence=accepted,publication_basis=basis,publication_issues=issues,modified_values=modified)


def validate_news_rows(articles,associations):
    """No orphan routes, duplicate versions, fake coverage or backdated receipt."""
    import pandas as pd
    if articles.article_id.duplicated().any() or articles.url.duplicated().any():raise ValueError('Duplicate news URL/version')
    if not associations.article_id.isin(articles.article_id).all():raise ValueError('Orphan article route')
    if associations.duplicated(['article_id','entity_id']).any():raise ValueError('Duplicate company news route')
    received=pd.to_datetime(articles.received_at,utc=True)
    if not pd.to_datetime(articles.available_at,utc=True).eq(received).all():raise ValueError('News availability must preserve receipt')
    known=articles.published_at.notna()
    if (pd.to_datetime(articles.loc[known,'published_at'],utc=True)>received.loc[known]).any():raise ValueError('Future publication')
    if articles.coverage_status.ne('unknown').any():raise ValueError('Curated selection cannot assert complete coverage')
    if articles.loc[articles.publication_precision.eq('day'),'published_at'].notna().any():raise ValueError('Date-only cannot acquire an invented clock')
