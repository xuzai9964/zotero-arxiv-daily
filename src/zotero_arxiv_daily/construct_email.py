from .protocol import Paper
from html import escape
import math


framework = """
<!DOCTYPE HTML>
<html>
<head>
  <style>
    .star-wrapper {
      font-size: 1.3em; /* 调整星星大小 */
      line-height: 1; /* 确保垂直对齐 */
      display: inline-flex;
      align-items: center; /* 保持对齐 */
    }
    .half-star {
      display: inline-block;
      width: 0.5em; /* 半颗星的宽度 */
      overflow: hidden;
      white-space: nowrap;
      vertical-align: middle;
    }
    .full-star {
      vertical-align: middle;
    }
  </style>
</head>
<body>

<div>
    __CONTENT__
</div>

<br><br>
<div>
To unsubscribe, remove your email in your Github Action setting.
</div>

</body>
</html>
"""

def get_empty_html():
  block_template = """
  <table border="0" cellpadding="0" cellspacing="0" width="100%" style="font-family: Arial, sans-serif; border: 1px solid #ddd; border-radius: 8px; padding: 16px; background-color: #f9f9f9;">
  <tr>
    <td style="font-size: 20px; font-weight: bold; color: #333;">
        No Papers Today. Take a Rest!
    </td>
  </tr>
  </table>
  """
  return block_template

def get_block_html(title:str, authors:str, rate:str, tldr:str, pdf_url:str, affiliations:str=None, reason:str=None):
    block_template = """
    <table border="0" cellpadding="0" cellspacing="0" width="100%" style="font-family: Arial, sans-serif; border: 1px solid #ddd; border-radius: 8px; padding: 16px; background-color: #f9f9f9;">
    <tr>
        <td style="font-size: 20px; font-weight: bold; color: #333;">
            {title}
        </td>
    </tr>
    <tr>
        <td style="font-size: 14px; color: #666; padding: 8px 0;">
            {authors}
            <br>
            <i>{affiliations}</i>
        </td>
    </tr>
    <tr>
        <td style="font-size: 14px; color: #333; padding: 8px 0;">
            <strong>相关度 Relevance:</strong> {rate}
        </td>
    </tr>
    {reason_row}
    <tr>
        <td style="font-size: 14px; color: #333; padding: 8px 0;">
            <strong>摘要 TLDR:</strong> {tldr}
        </td>
    </tr>

    <tr>
        <td style="padding: 8px 0;">
            <a href="{pdf_url}" style="display: inline-block; text-decoration: none; font-size: 14px; font-weight: bold; color: #fff; background-color: #d9534f; padding: 8px 16px; border-radius: 4px;">PDF</a>
        </td>
    </tr>
</table>
"""
    # The second line of the TLDR is the same point in the second language.
    first, _, second = (tldr or '').strip().partition('\n')
    if second.strip():
        tldr = f'{first}<br><span style="font-size: 13px; color: #777;">{second.strip()}</span>'
    reason_row = ''
    if reason:
        reason_row = f'<tr><td style="font-size: 14px; color: #333; padding: 8px 0;"><strong>推荐理由 Why:</strong> {escape(reason)}</td></tr>'
    return block_template.format(reason_row=reason_row, title=title, authors=authors,rate=rate, tldr=tldr, pdf_url=pdf_url, affiliations=affiliations)

def get_stars(score:float):
    full_star = '<span class="full-star">⭐</span>'
    half_star = '<span class="half-star">⭐</span>'
    low = 6
    high = 8
    if score <= low:
        return ''
    elif score >= high:
        return full_star * 5
    else:
        interval = (high-low) / 10
        star_num = math.ceil((score-low) / interval)
        full_star_num = int(star_num/2)
        half_star_num = star_num - full_star_num * 2
        return '<div class="star-wrapper">'+full_star * full_star_num + half_star * half_star_num + '</div>'


def get_others_html(papers:list[Paper]) -> str:
    items = ''.join(
        f'<li style="margin: 4px 0;"><a href="{escape(p.url)}">{escape(p.title)}</a>'
        + (f' <span style="color: #777;">{escape(p.gist)}</span>' if p.gist else '')
        + '</li>'
        for p in papers
    )
    return (
        '<div style="font-family: Arial, sans-serif; font-size: 14px; color: #333;">'
        f'<h3>其他新论文 Also new ({len(papers)})</h3><ul>{items}</ul></div>'
    )


def render_email(papers:list[Paper], others:list[Paper] | None = None) -> str:
    parts = []
    others_html = get_others_html(others) if others else ''
    if len(papers) == 0 and others:
        note = '<p style="font-family: Arial, sans-serif;">今天没有特别贴近你研究方向的论文。No close match today.</p>'
        return framework.replace('__CONTENT__', note + others_html)
    if len(papers) == 0 :
        return framework.replace('__CONTENT__', get_empty_html())
    
    for p in papers:
        #rate = get_stars(p.score)
        score = p.relevance if p.relevance is not None else p.score
        rate = round(score, 1) if score is not None else 'Unknown'
        author_list = [a for a in p.authors]
        num_authors = len(author_list)
        if num_authors <= 5:
            authors = ', '.join(author_list)
        else:
            authors = ', '.join(author_list[:3] + ['...'] + author_list[-2:])
        if p.affiliations is not None:
            affiliations = p.affiliations[:5]
            affiliations = ', '.join(affiliations)
            if len(p.affiliations) > 5:
                affiliations += ', ...'
        else:
            affiliations = 'Unknown Affiliation'
        parts.append(get_block_html(p.title, authors, rate, p.tldr, p.pdf_url, affiliations, p.reason))

    content = '<br>' + '</br><br>'.join(parts) + '</br>' + others_html
    return framework.replace('__CONTENT__', content)
