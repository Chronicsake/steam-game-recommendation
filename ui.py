"""HTML / CSS building blocks for the Streamlit interface.

Everything here is plain Python that returns strings, so it can be unit-tested
without running Streamlit. app.py just passes these strings to
st.markdown(..., unsafe_allow_html=True).

Security note: game names, tags and developers come from a CSV, so every piece
of text is passed through html.escape() before it goes into the page.
"""
from __future__ import annotations

import html
import math
from typing import Dict, Iterable, List, Optional, Sequence

from src.config import COVER_URL, CURRENCY_SYMBOL, SHOW_COVER_IMAGES

# ----------------------------------------------------------------- colour palette
ACCENT = "#66c0f4"   # Steam blue
GREEN = "#5ee6b0"
AMBER = "#f5c542"
ORANGE = "#ff9a62"
RED = "#ff6b6b"
GREY = "#8fa3bd"

# ------------------------------------------------------------------------- CSS
CSS = """<style>
:root{--card:#111a2b;--border:rgba(102,192,244,.18);--muted:#8fa3bd;--accent:#66c0f4;}

/* page background + cleaner Streamlit chrome */
.stApp{background:
  radial-gradient(1100px 560px at 8% -8%, rgba(102,192,244,.16), transparent 60%),
  radial-gradient(900px 480px at 100% 0%, rgba(139,92,246,.15), transparent 55%),
  #0b1220;}
#MainMenu, footer{visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.4rem;max-width:1180px;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f1a2e,#0b1220);
  border-right:1px solid rgba(102,192,244,.12);}

/* tabs */
.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid rgba(255,255,255,.06);}
.stTabs [data-baseweb="tab"]{background:rgba(255,255,255,.04);border-radius:12px 12px 0 0;
  padding:10px 20px;transition:background .2s;}
.stTabs [data-baseweb="tab"]:hover{background:rgba(102,192,244,.12);}
.stTabs [aria-selected="true"]{background:rgba(102,192,244,.16);color:#66c0f4;}

/* buttons */
div.stButton > button{border-radius:12px;border:1px solid rgba(102,192,244,.35);
  background:rgba(255,255,255,.03);transition:transform .2s, box-shadow .2s, border-color .2s;}
div.stButton > button:hover{transform:translateY(-2px);border-color:#66c0f4;
  box-shadow:0 8px 22px rgba(102,192,244,.25);}
div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(90deg,#1a9fff,#66c0f4);border:none;color:#04121f;font-weight:800;}

/* inputs */
div[data-baseweb="input"], div[data-baseweb="select"] > div{border-radius:12px !important;}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:22px;padding:34px 38px;margin-bottom:18px;
  background:linear-gradient(120deg,#13233f 0%,#1a2050 55%,#2b1b52 100%);
  border:1px solid rgba(102,192,244,.25);box-shadow:0 20px 60px rgba(0,0,0,.35);}
.hero:before{content:"";position:absolute;width:440px;height:440px;right:-130px;top:-170px;
  background:radial-gradient(circle,rgba(102,192,244,.38),transparent 65%);animation:floaty 9s ease-in-out infinite;}
.hero:after{content:"";position:absolute;width:380px;height:380px;left:-120px;bottom:-200px;
  background:radial-gradient(circle,rgba(139,92,246,.35),transparent 65%);animation:floaty 11s ease-in-out infinite reverse;}
.hero > *{position:relative;z-index:1;}
.hero-kicker{letter-spacing:.24em;font-size:.72rem;font-weight:800;color:#66c0f4;}
.hero-title{font-size:2.6rem;font-weight:900;line-height:1.1;color:#fff;margin:8px 0 10px;}
.hero-title span{background:linear-gradient(90deg,#66c0f4,#5ee6b0);-webkit-background-clip:text;
  background-clip:text;color:transparent;}
.hero-sub{color:#b9c8dc;max-width:660px;font-size:1.02rem;line-height:1.5;}
.hero-stats{display:flex;gap:10px;flex-wrap:wrap;margin-top:18px;}
.stat{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);border-radius:999px;
  padding:6px 14px;font-size:.82rem;color:#e6edf5;backdrop-filter:blur(6px);}
.stat b{color:#66c0f4;}

/* ---------- section headings ---------- */
.sec{display:flex;align-items:center;gap:10px;font-size:1.2rem;font-weight:800;color:#fff;margin:26px 0 4px;}
.sec:before{content:"";width:5px;height:22px;border-radius:3px;background:linear-gradient(#66c0f4,#5ee6b0);}
.sec-sub{color:var(--muted);font-size:.88rem;margin:0 0 10px 15px;}

/* ---------- game card ---------- */
.gcard{display:flex;gap:18px;border-radius:18px;overflow:hidden;margin:14px 0 6px;
  background:linear-gradient(135deg,#142038,#0f1829);border:1px solid var(--border);
  transition:transform .25s, box-shadow .25s, border-color .25s;animation:rise .55s ease both;}
.gcard:hover{transform:translateY(-4px);border-color:rgba(102,192,244,.55);
  box-shadow:0 16px 42px rgba(0,0,0,.5), 0 0 0 1px rgba(102,192,244,.2);}
.cover{position:relative;flex:0 0 280px;min-height:150px;display:flex;align-items:center;
  justify-content:center;overflow:hidden;}
.cover .initial{font-size:3.4rem;font-weight:900;color:rgba(255,255,255,.35);}
.cover img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;transition:transform .5s;}
.gcard:hover .cover img{transform:scale(1.06);}
.rank{position:absolute;top:10px;left:10px;z-index:2;padding:2px 11px;border-radius:10px;
  background:rgba(5,10,20,.78);border:1px solid rgba(255,255,255,.18);color:#fff;font-weight:900;
  backdrop-filter:blur(6px);}
.gbody{flex:1;min-width:0;padding:16px 6px 16px 0;}
.gtitle{font-size:1.28rem;font-weight:800;color:#fff;line-height:1.25;}
.gmeta{color:var(--muted);font-size:.86rem;margin:4px 0 11px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:11px;}
.chip{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.09);border-radius:10px;
  padding:5px 11px;font-size:.8rem;color:#aebfd6;}
.chip b{color:#fff;margin-left:4px;}
.pills{display:flex;flex-wrap:wrap;gap:6px;}
.pill{font-size:.74rem;padding:3px 10px;border-radius:999px;background:rgba(255,255,255,.06);
  color:#a9bad1;border:1px solid transparent;}
.pill.shared{background:rgba(94,230,176,.14);color:#5ee6b0;border-color:rgba(94,230,176,.45);
  box-shadow:0 0 12px rgba(94,230,176,.18);}
.pill.genre{background:rgba(102,192,244,.11);color:#8fd0f7;}
.steam-btn{display:inline-block;margin-top:12px;font-size:.82rem;font-weight:700;color:#66c0f4 !important;
  text-decoration:none !important;border:1px solid rgba(102,192,244,.4);border-radius:10px;padding:5px 12px;
  transition:background .2s;}
.steam-btn:hover{background:rgba(102,192,244,.16);}
.gside{flex:0 0 132px;display:flex;align-items:center;justify-content:center;padding-right:18px;}
.ring{width:96px;height:96px;border-radius:50%;display:grid;place-items:center;
  box-shadow:0 0 28px rgba(102,192,244,.18);}
.ring-in{width:76px;height:76px;border-radius:50%;background:#0d1626;display:flex;flex-direction:column;
  align-items:center;justify-content:center;}
.rv{font-size:1.5rem;font-weight:900;line-height:1;}
.rv small{font-size:.75rem;font-weight:700;}
.rl{font-size:.62rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);margin-top:3px;}

/* ---------- picked-game banner ---------- */
.picked{display:flex;gap:18px;border-radius:18px;overflow:hidden;margin:6px 0 4px;
  background:linear-gradient(135deg,#17294a,#12203a);border:1px solid rgba(102,192,244,.4);
  animation:rise .5s ease both;}
.picked .cover{flex-basis:230px;}
.picked .gbody{padding:16px 18px 16px 0;}
.kicker{letter-spacing:.2em;font-size:.68rem;font-weight:800;color:#66c0f4;margin-bottom:4px;}

/* ---------- stat tiles ---------- */
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:8px 0 6px;}
.tile{background:linear-gradient(135deg,#142038,#0f1829);border:1px solid var(--border);border-radius:14px;
  padding:14px 16px;transition:transform .2s, border-color .2s;animation:rise .5s ease both;}
.tile:hover{transform:translateY(-3px);border-color:rgba(102,192,244,.5);}
.tv{font-size:1.65rem;font-weight:900;background:linear-gradient(90deg,#66c0f4,#5ee6b0);
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.tl{color:var(--muted);font-size:.8rem;margin-top:2px;}

/* ---------- empty state / steps / table ---------- */
.empty{text-align:center;padding:42px 20px;margin-top:14px;border-radius:18px;
  border:1.5px dashed rgba(102,192,244,.3);background:rgba(255,255,255,.02);}
.empty-ico{font-size:2.6rem;} .empty-t{font-size:1.15rem;font-weight:800;color:#fff;margin-top:6px;}
.empty-s{color:var(--muted);margin-top:4px;}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:10px 0;}
.step{background:linear-gradient(135deg,#142038,#0f1829);border:1px solid var(--border);border-radius:16px;
  padding:18px;transition:transform .2s, border-color .2s;}
.step:hover{transform:translateY(-4px);border-color:rgba(102,192,244,.5);}
.step-n{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;font-weight:900;color:#04121f;
  background:linear-gradient(135deg,#66c0f4,#5ee6b0);margin-bottom:10px;}
.step-t{font-weight:800;color:#fff;font-size:1.05rem;} .step-d{color:#aebfd6;font-size:.88rem;margin-top:4px;line-height:1.5;}
.gt{width:100%;border-collapse:collapse;font-size:.88rem;border-radius:14px;overflow:hidden;}
.gt th{background:#16233a;color:#8fd0f7;text-align:left;padding:10px 12px;font-weight:700;}
.gt td{padding:9px 12px;border-top:1px solid rgba(255,255,255,.06);color:#d3deec;}
.gt tr:hover td{background:rgba(102,192,244,.07);}
.foot{text-align:center;color:#5f7391;font-size:.8rem;margin:34px 0 6px;}

/* ---------- animations ---------- */
@keyframes rise{from{opacity:0;transform:translateY(16px);}to{opacity:1;transform:none;}}
@keyframes floaty{0%,100%{transform:translate(0,0);}50%{transform:translate(-26px,20px);}}
@media (prefers-reduced-motion: reduce){.gcard,.picked,.tile,.hero:before,.hero:after{animation:none !important;}}

/* ---------- small screens ---------- */
@media (max-width: 780px){
  .gcard,.picked{flex-direction:column;gap:0;}
  .cover,.picked .cover{flex-basis:auto;height:150px;}
  .gbody,.picked .gbody{padding:14px 16px 6px;} .gside{padding:6px 0 16px;flex-basis:auto;}
  .hero{padding:24px 22px;} .hero-title{font-size:1.9rem;}
}
/* ---------- readability fixes (colour and sharpness only) ---------- */
:root{--muted:#b4c4da;}
.foot{color:#93a6c0;}
.pill{color:#d0dcec;} .pill.genre{color:#a9dcfa;} .pill.shared{color:#7ff0c4;box-shadow:none;}
.chip{color:#c8d6ea;}
.stat,.rank{backdrop-filter:none;}   /* blur filters can soften text */

/* Streamlit's own text: stays light even if the browser/app is in light theme */
.stApp, section[data-testid="stSidebar"] :is(h3,p,label),
.stApp :is([data-testid="stMarkdownContainer"],[data-testid="stWidgetLabel"]) :is(p,li,strong),
[data-testid="stCaptionContainer"] p, [data-testid="stSliderTickBar"] *{color:#e6edf5;}
[data-testid="stCaptionContainer"]{opacity:1;}
.stTabs [data-baseweb="tab"] p{color:#d0dcec;}
.stTabs [aria-selected="true"] p{color:#7ccdf8;}

/* buttons, search box, dropdown and tooltip: solid dark background, light text */
div.stButton > button{background:#142038;color:#e6edf5;}
div.stButton > button p{color:inherit !important;}
div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"]{color:#04121f;}
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div{background:#111a2b !important;}
div[data-baseweb="input"] input, div[data-baseweb="select"] :is(div,input){color:#e6edf5 !important;
  -webkit-text-fill-color:#e6edf5;}
div[data-baseweb="input"] input::placeholder{color:#9fb1ca;-webkit-text-fill-color:#9fb1ca;}
div[data-baseweb="select"] svg{fill:#e6edf5;}
div[data-baseweb="popover"] :is(ul,li,[data-testid="stTooltipContent"]){background:#111a2b !important;
  color:#e6edf5 !important;}
div[data-baseweb="popover"] li:is(:hover,[aria-selected="true"]){background:#22385c !important;}
</style>"""


# ----------------------------------------------------------------- helpers
def esc(value) -> str:
    """HTML-escape any value (names come from a CSV, so never trust them)."""
    return html.escape(str(value), quote=True)


def compact(markup: str) -> str:
    """Collapse whitespace so Markdown never mistakes our HTML for a code block."""
    return " ".join(markup.split())


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def short_number(n) -> str:
    """1500 -> '1.5K', 2000000 -> '2M'."""
    n = float(n)
    for divisor, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= divisor:
            return f"{n / divisor:.1f}".rstrip("0").rstrip(".") + suffix
    return str(int(n))


def format_price(price: float) -> str:
    return "Free" if price == 0 else f"{CURRENCY_SYMBOL}{price:,.2f}"


def similarity_color(score: float) -> str:
    """score in 0-1: green for strong matches, blue, amber, orange for weak ones."""
    if score >= 0.80:
        return GREEN
    if score >= 0.60:
        return ACCENT
    if score >= 0.40:
        return AMBER
    return ORANGE


def rating_color(pct) -> str:
    if is_missing(pct):
        return GREY
    if pct >= 80:
        return GREEN
    if pct >= 60:
        return AMBER
    return RED


def nice_platforms(platforms: str) -> str:
    return ", ".join(p.strip().capitalize() for p in str(platforms).split(";") if p.strip())


# ------------------------------------------------------------- small pieces
def pill(text: str, kind: str = "tag") -> str:
    return f'<span class="pill {kind}">{esc(text)}</span>'


def chip(label: str, value: str, color: Optional[str] = None) -> str:
    style = f' style="color:{color}"' if color else ""
    return f'<span class="chip">{esc(label)}<b{style}>{esc(value)}</b></span>'


def cover_html(appid: int, name: str, show: Optional[bool] = None, rank: Optional[int] = None) -> str:
    """Game cover: a coloured placeholder with the initial, with the Steam image on top.

    If the image cannot load (offline, delisted game) the placeholder stays visible.
    """
    show = SHOW_COVER_IMAGES if show is None else show
    hue = sum(ord(c) for c in name) % 360
    background = f"linear-gradient(135deg,hsl({hue},55%,34%),hsl({(hue + 50) % 360},60%,16%))"
    initial = esc(name[:1].upper()) if name else "?"
    image = ""
    if show:
        url = COVER_URL.format(appid=int(appid))
        image = f'<img src="{esc(url)}" alt="" loading="lazy" referrerpolicy="no-referrer" onerror="this.style.display=\'none\'">'
    badge = f'<span class="rank">#{int(rank)}</span>' if rank is not None else ""
    return compact(f'<div class="cover" style="background:{background}">'
                   f'<span class="initial">{initial}</span>{image}{badge}</div>')


def _unique(items: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _pills_html(rec: Dict, limit: int = 14) -> str:
    """Shared genres/tags first (green), then other genres, then other tags."""
    shared = list(rec.get("shared_features", []))
    ordered = [(s, "shared") for s in shared]
    ordered += [(g, "genre") for g in rec.get("genres", [])]
    ordered += [(t, "tag") for t in rec.get("tags", [])]
    seen, parts = set(), []
    for text, kind in ordered:
        if text in seen:
            continue
        seen.add(text)
        parts.append(pill(text, kind))
    return "".join(parts[:limit])


def _chips_html(rec: Dict) -> str:
    pct = rec.get("positive_pct")
    rating = "N/A" if is_missing(pct) else f"{pct:.0f}%"
    return "".join([
        chip("Price", format_price(rec["price"])),
        chip("Rating", rating, rating_color(pct)),
        chip("Reviews", short_number(rec["total_ratings"])),
        chip("Owners", f"{short_number(rec['owners_low'])}-{short_number(rec['owners_high'])}"),
    ])


def _meta(rec: Dict) -> str:
    return esc(f"{rec['developer']}  ·  {rec['release_year']}  ·  {nice_platforms(rec['platforms'])}")


# ------------------------------------------------------------------ components
def hero_html(n_games: int, n_genres: int, n_tags: int, n_features: int) -> str:
    return compact(f"""
    <div class="hero">
      <div class="hero-kicker">CONTENT-BASED RECOMMENDER</div>
      <div class="hero-title">Find your next <span>Steam</span> obsession</div>
      <div class="hero-sub">Pick a game you love. Cosine similarity over {n_features} engineered features
      (tags, genres, categories, price, ratings) finds the five closest matches.</div>
      <div class="hero-stats">
        <span class="stat"><b>{n_games:,}</b> games</span>
        <span class="stat"><b>{n_genres}</b> genres</span>
        <span class="stat"><b>{n_tags}</b> tags</span>
        <span class="stat"><b>{n_features}</b> features per game</span>
      </div>
    </div>""")


def section_html(title: str, subtitle: str = "") -> str:
    sub = f'<div class="sec-sub">{esc(subtitle)}</div>' if subtitle else ""
    return compact(f'<div class="sec">{esc(title)}</div>') + sub


def ring_html(score: float) -> str:
    pct = max(0.0, min(1.0, float(score))) * 100
    color = similarity_color(score)
    return compact(
        f'<div class="ring" style="background:conic-gradient({color} {pct:.1f}%, rgba(255,255,255,.09) 0)">'
        f'<div class="ring-in"><div class="rv" style="color:{color}">{pct:.0f}<small>%</small></div>'
        f'<div class="rl">match</div></div></div>')


def game_card_html(rec: Dict, delay_ms: int = 0, show_cover: Optional[bool] = None) -> str:
    """One recommendation card (cover, details, similarity ring)."""
    steam_url = f"https://store.steampowered.com/app/{int(rec['appid'])}"
    return compact(f"""
    <div class="gcard" style="animation-delay:{int(delay_ms)}ms">
      {cover_html(rec['appid'], rec['name'], show_cover, rank=rec['rank'])}
      <div class="gbody">
        <div class="gtitle">{esc(rec['name'])}</div>
        <div class="gmeta">{_meta(rec)}</div>
        <div class="chips">{_chips_html(rec)}</div>
        <div class="pills">{_pills_html(rec)}</div>
        <a class="steam-btn" href="{esc(steam_url)}" target="_blank" rel="noopener noreferrer">View on Steam &#8599;</a>
      </div>
      <div class="gside">{ring_html(rec['similarity'])}</div>
    </div>""")


def picked_html(info: Dict, show_cover: Optional[bool] = None) -> str:
    """Banner for the game the recommendations are based on."""
    return compact(f"""
    <div class="picked">
      {cover_html(info['appid'], info['name'], show_cover)}
      <div class="gbody">
        <div class="kicker">BECAUSE YOU PICKED</div>
        <div class="gtitle">{esc(info['name'])}</div>
        <div class="gmeta">{_meta(info)}</div>
        <div class="chips">{_chips_html(info)}</div>
        <div class="pills">{_pills_html(info)}</div>
      </div>
    </div>""")


def tiles_html(items: Sequence[tuple]) -> str:
    """Row of stat tiles: items = [(label, value), ...]."""
    tiles = "".join(
        f'<div class="tile" style="animation-delay:{i * 70}ms"><div class="tv">{esc(value)}</div>'
        f'<div class="tl">{esc(label)}</div></div>' for i, (label, value) in enumerate(items))
    return compact(f'<div class="tiles">{tiles}</div>')


def steps_html(steps: Sequence[tuple]) -> str:
    """Numbered explanation cards: steps = [(title, description), ...]."""
    cards = "".join(
        f'<div class="step"><div class="step-n">{i}</div><div class="step-t">{esc(title)}</div>'
        f'<div class="step-d">{esc(desc)}</div></div>' for i, (title, desc) in enumerate(steps, 1))
    return compact(f'<div class="steps">{cards}</div>')


def table_html(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    return compact(f'<table class="gt"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def empty_state_html() -> str:
    return compact("""
    <div class="empty"><div class="empty-ico">&#127918;</div>
    <div class="empty-t">Your recommendations will appear here</div>
    <div class="empty-s">Search for a game above, tap a popular pick, or hit Surprise me.</div></div>""")


def footer_html() -> str:
    return '<div class="foot">Built with pandas, scikit-learn &amp; Streamlit  ·  Recommendations are computed live with cosine similarity</div>'
