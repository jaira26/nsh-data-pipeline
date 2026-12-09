"""The look of the app: the NSH design concept (02-design-concept.html), light and dark.

NSH gave the platform's design as an interactive HTML concept: a top bar (role, scope, PHI-minimized, theme), a
left rail (new report, ask, saved recipes, data awareness, domains), the report in the middle (ask box, agent
pipeline with the generated query and its checks, a report composed from a widget kit) and a "Trust &
governance" panel on the right. This module carries the concept's design tokens and CSS, nearly verbatim, plus
the overrides that make Streamlit's own widgets (buttons, inputs, popovers, dialogs, toasts) match it. The
concept switches light/dark with a button; so does the app (session state), by swapping the token set.
"""
from __future__ import annotations

from html import escape

LIGHT = {
    "plane": "#f9f9f7", "surface": "#fcfcfb", "surface-2": "#ffffff", "ink": "#0b0b0b", "ink-2": "#52514e",
    "muted": "#898781", "grid": "#e1e0d9", "baseline": "#c3c2b7", "border": "rgba(11,11,11,.10)",
    "s1": "#2a78d6", "s1-soft": "#cde2fb", "s3": "#1baf7a", "good": "#0ca30c", "warning": "#fab219",
    "serious": "#ec835a", "critical": "#d03b3b", "good-ink": "#006300", "warn-ink": "#8a6100",
    "div-cool": "#2a78d6", "div-hot": "#e34948",
    "shadow": "0 1px 2px rgba(11,11,11,.04),0 4px 16px rgba(11,11,11,.05)",
    "shadow-lg": "0 8px 40px rgba(11,11,11,.18)",
}
DARK = {
    "plane": "#0d0d0d", "surface": "#1a1a19", "surface-2": "#222221", "ink": "#ffffff", "ink-2": "#c3c2b7",
    "muted": "#898781", "grid": "#2c2c2a", "baseline": "#383835", "border": "rgba(255,255,255,.10)",
    "s1": "#3987e5", "s1-soft": "#184f95", "s3": "#199e70", "good": "#0ca30c", "warning": "#fab219",
    "serious": "#ec835a", "critical": "#d03b3b", "good-ink": "#0ca30c", "warn-ink": "#fab219",
    "div-cool": "#3987e5", "div-hot": "#e66767",
    "shadow": "0 1px 2px rgba(0,0,0,.4),0 4px 20px rgba(0,0,0,.45)",
    "shadow-lg": "0 10px 46px rgba(0,0,0,.6)",
}
FONT = 'system-ui,-apple-system,"Segoe UI",sans-serif'
MONO = "ui-monospace,SFMono-Regular,Menlo,monospace"

# The concept's stylesheet (classes kept: .card .chip .navitem .step .trace .kv .checks .kpi .chart .hbar .dbar
# .donut-* .grid .tag .hazard .conf .gcard .catrow ...), then the Streamlit-specific rules.
CONCEPT_CSS = """
.tnum{font-variant-numeric:tabular-nums}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;color:var(--ink);font-size:14px;white-space:nowrap}
.brand .dot{width:26px;height:26px;border-radius:7px;background:linear-gradient(135deg,var(--s1),var(--s3));
  display:grid;place-items:center;color:#fff;font-size:13px;font-weight:800}
.brand small{font-weight:500;color:var(--muted);font-size:14px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border:1px solid var(--border);
  border-radius:999px;
  background:var(--surface-2);color:var(--ink-2);font-size:12px;font-weight:600;white-space:nowrap}
.chip .k{color:var(--muted);font-weight:500}.chip b{color:var(--ink)}
.chip.ok{color:var(--good-ink)}
.banner .b{background:linear-gradient(90deg,var(--s1-soft),transparent);border:1px solid var(--border);
  border-left:3px solid var(--s1);border-radius:10px;padding:10px 14px;font-size:13px;color:var(--ink-2)}
.banner .b b{color:var(--ink)}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}
.hd{font-weight:700;font-size:13px;color:var(--ink);display:flex;align-items:center;gap:8px}
.eyebrow{font-size:11px;font-weight:700;letter-spacing:.7px;text-transform:uppercase;color:var(--muted)}
.grp{padding:9px 6px 4px;font-size:11px;font-weight:700;letter-spacing:.5px;text-transform:uppercase;
  color:var(--muted)}
.navrow{display:flex;align-items:center;justify-content:space-between;gap:9px;padding:8px;border-radius:8px;
  color:var(--ink-2);font-size:13px}
.pill{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;font-weight:600}
.pill.phi{background:rgba(208,59,59,.12);color:var(--critical)}
.pill.nophi{background:rgba(12,163,12,.12);color:var(--good-ink)}
.railnote{color:var(--muted);font-size:12px;padding:2px 8px 6px}
.hint{color:var(--muted);font-size:12px;margin-top:2px}
.empty{padding:34px 14px;text-align:center;color:var(--muted);font-size:14px}
.empty .big{font-size:40px;color:var(--ink)}
.steps{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.step{display:flex;align-items:center;gap:7px;padding:6px 10px;border:1px solid var(--border);border-radius:999px;
  background:var(--surface-2);font-size:12px;font-weight:600;color:var(--ink-2)}
.step .tick{width:15px;height:15px;border-radius:50%;background:var(--muted);color:#fff;display:grid;
  place-items:center;
  font-size:9px;font-weight:800}
.step.done .tick{background:var(--good)}
.step.run{border-color:var(--s1);color:var(--ink)}
.step.run .tick{background:var(--s1);animation:pulse 1s ease-in-out infinite}
.step.stopped{border-color:var(--s1);color:var(--ink)}.step.stopped .tick{background:var(--s1)}
.step.failed{border-color:var(--critical);color:var(--ink)}.step.failed .tick{background:var(--critical)}
.step.skipped{opacity:.55}
.step .ms{color:var(--muted);font-weight:500}
@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.25)}}
.arw{color:var(--muted)}
.trace{margin-top:12px;border:1px solid var(--border);border-radius:10px;background:var(--surface-2);overflow:hidden}
.trace summary{cursor:pointer;padding:10px 12px;font-weight:600;font-size:13px;list-style:none;display:flex;gap:8px;
  align-items:center;color:var(--ink)}
.trace summary::-webkit-details-marker{display:none}
.trace .caret{transition:transform .15s;color:var(--muted)}
.trace[open] .caret{transform:rotate(90deg)}
.trace .inner{padding:0 12px 12px}
.story .tl{margin-top:4px}
.story .ch{position:relative;display:grid;grid-template-columns:22px 1fr;gap:0 10px;padding-bottom:12px}
.story .ch:not(:last-child)::before{content:"";position:absolute;left:10px;top:24px;bottom:2px;width:2px;
  background:var(--grid)}
.story .dot{width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:11px;font-weight:700;
  color:#fff;background:var(--good)}
.story .ch.fix .dot{background:var(--warning)}.story .ch.stop .dot{background:var(--s1)}
.story .ch.fail .dot{background:var(--critical)}
.story .ttl{font-weight:650;font-size:13px;color:var(--ink);line-height:22px}
.story .ttl .ms{color:var(--muted);font-weight:500;font-size:12px;margin-left:6px}
.story .sub{font-size:12.5px;color:var(--ink-2);margin-top:1px}
.story ul{margin:5px 0 0;padding:0;list-style:none}
.story li{font-size:12.5px;color:var(--ink-2);padding:2px 0;display:flex;gap:7px;line-height:1.5}
.story li .m{flex:none;width:12px;text-align:center;font-weight:700;color:var(--muted)}
.story li.ok .m{color:var(--good-ink)}.story li.bad .m{color:var(--critical)}
.story li.fix .m,.story li.warn .m{color:var(--warn-ink)}
.story .def{color:var(--muted)}
.kv{display:grid;grid-template-columns:110px 1fr;gap:6px 12px;font-size:12.5px;margin:8px 0;color:var(--ink)}
.kv .k{color:var(--muted)}
.kv code,.src code,.mf code,.fields code,.story code{background:var(--surface);border:1px solid var(--border);
  border-radius:5px;padding:1px 6px;font-size:12px;font-family:MONO;color:var(--ink)}
pre.code{margin:8px 0 0;padding:12px;background:var(--surface);border:1px solid var(--border);border-radius:8px;
  overflow:auto;font:12px/1.55 MONO;color:var(--ink-2);white-space:pre}
pre.code .kw{color:var(--s1);font-weight:600}pre.code .st{color:var(--s3)}pre.code .cm{color:var(--muted)}
.codewrap{position:relative}
.copysql{position:absolute;top:16px;right:8px;font:600 11.5px/1 FONT;padding:5px 9px;border-radius:6px;cursor:pointer;
  border:1px solid var(--border);background:var(--surface-2);color:var(--ink-2)}
.copysql:hover{border-color:var(--s1);color:var(--s1)}
.copysql.done{border-color:var(--good);color:var(--good-ink)}
.auditnote code{font:11px MONO;color:var(--ink-2);word-break:break-all}
.checks{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.checks .c{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:var(--good-ink);
  background:rgba(12,163,12,.10);border:1px solid rgba(12,163,12,.25);border-radius:999px;padding:3px 9px}
.checks .c.warning{color:var(--warn-ink);background:rgba(250,178,25,.12);border-color:rgba(250,178,25,.4)}
.checks .c.blocked{color:var(--critical);background:rgba(208,59,59,.10);border-color:rgba(208,59,59,.3)}
.rtitle{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.rtitle h2{margin:0;font-size:18px;font-weight:700;color:var(--ink);line-height:1.3;padding:0}
.narr{margin:8px 0 0;color:var(--ink-2);font-size:13.5px;line-height:1.5}
.narr b{color:var(--ink)}
.rowgrid{display:grid;gap:14px;margin-top:14px}
@media(max-width:900px){.rowgrid{grid-template-columns:1fr!important}}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:14px}
@media(max-width:640px){.kpis{grid-template-columns:repeat(2,1fr)!important}}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-sm);padding:12px 14px;
  min-width:0}
.kpi .lab{font-size:12px;color:var(--muted);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.kpi .val{font-size:25px;font-weight:700;margin-top:3px;letter-spacing:-.5px;color:var(--ink);white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
.kpi .delta{font-size:12px;font-weight:700;margin-top:2px;min-height:1.2em;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis}
.kpi .delta.up{color:var(--good-ink)}.kpi .delta.down{color:var(--critical)}.kpi .delta.flat{color:var(--muted)}
.chart{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-sm);padding:12px 14px;
  min-width:0}
.chart .ct{font-weight:700;font-size:13px;color:var(--ink)}
.chart .cs{font-size:12px;color:var(--muted);margin-bottom:8px}
.hbars{display:flex;flex-direction:column;gap:7px;margin-top:26px;position:relative}
.hbar{display:grid;grid-template-columns:150px 1fr var(--vv,54px);align-items:center;gap:8px;font-size:12px;
  position:relative;
  z-index:1}
.hbar .nm{color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hbar .track{position:relative;height:16px;background:var(--surface-2);border-radius:0 4px 4px 0;display:flex;
  flex-direction:column;justify-content:center;gap:2px}
.hbar .fill{height:16px;background:var(--s1);border-radius:0 4px 4px 0;min-width:3px}
.hbar.split .fill{height:7px}
.hbar .fill:hover{filter:brightness(1.1)}
.hbar .vv{text-align:right;font-variant-numeric:tabular-nums;color:var(--ink);font-weight:600;white-space:nowrap}
.avgline{position:absolute;top:-4px;bottom:0;width:0;border-left:2px dashed var(--baseline);z-index:2}
.avgtag{position:absolute;top:-19px;transform:translateX(-50%);font-size:11px;color:var(--muted);white-space:nowrap;
  background:var(--surface);padding:0 4px}
.legend{display:flex;gap:14px;align-items:center;margin-top:12px;font-size:12px;color:var(--ink-2);flex-wrap:wrap}
.legend .sw{width:10px;height:10px;border-radius:3px;display:inline-block;margin-right:6px;vertical-align:-1px}
.dbars{display:flex;flex-direction:column;gap:7px;margin-top:26px}
.dbar{display:grid;grid-template-columns:150px 1fr var(--vv,54px);gap:8px;align-items:center;font-size:12px}
.dbar .nm{color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dtrack{position:relative;height:16px;background:var(--surface-2);border-radius:4px}
.dmid{position:absolute;left:50%;top:-22px;bottom:-4px;border-left:2px dashed var(--baseline)}
.dmidtag{position:absolute;left:calc(158px + (100% - 166px - var(--vv,54px))/2);top:-21px;transform:translateX(-50%);
  font-size:11px;
  color:var(--muted);background:var(--surface);padding:0 4px;white-space:nowrap}
.dfill{position:absolute;top:0;height:16px;border-radius:4px}
.dbar .vv{text-align:right;font-variant-numeric:tabular-nums;color:var(--ink);font-weight:600;white-space:nowrap}
.donut-wrap{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:6px}
.donut-legend{flex:1;min-width:130px}
.donut-legend .dl{display:flex;align-items:center;gap:8px;font-size:12px;padding:3px 0}
.donut-legend .dl .sw{width:10px;height:10px;border-radius:3px;flex:none}
.donut-legend .dl .nm{color:var(--ink-2);flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.donut-legend .dl .vv{font-variant-numeric:tabular-nums;color:var(--ink);font-weight:600}
.donut-legend .dl .pc{color:var(--muted);width:38px;text-align:right;font-variant-numeric:tabular-nums}
.gridwrap{overflow:auto;max-height:460px}
table.grid thead th{position:sticky;top:0;z-index:1;background:var(--surface)}
table.grid .sortbtn{all:unset;cursor:pointer;font:inherit;color:inherit;text-transform:inherit;letter-spacing:inherit}
table.grid .sortbtn:hover,table.grid th[aria-sort] .sortbtn{color:var(--s1)}
table.grid th[aria-sort=ascending] .sortbtn::after{content:" ▲";font-size:8px;vertical-align:1px}
table.grid th[aria-sort=descending] .sortbtn::after{content:" ▼";font-size:8px;vertical-align:1px}
table.grid{width:100%;border-collapse:collapse;margin-top:6px;font-size:12.5px;color:var(--ink)}
table.grid th,table.grid td{padding:8px 10px;border-bottom:1px solid var(--border);white-space:nowrap}
table.grid th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.4px}
table.grid td{font-variant-numeric:tabular-nums}
table.grid tbody tr:hover{background:var(--surface-2)}
table.grid tbody tr td:first-child{font-weight:600;color:var(--ink);font-variant-numeric:normal}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;font-weight:700}
.tag.good{background:rgba(12,163,12,.12);color:var(--good-ink)}
.tag.warn{background:rgba(250,178,25,.16);color:var(--warn-ink)}
.tag.crit{background:rgba(208,59,59,.12);color:var(--critical)}
.tag.info{background:var(--s1-soft);color:var(--ink)}
.widgets{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}
.widgets .w{display:flex;align-items:center;gap:7px;border:1px dashed var(--border);border-radius:8px;
  padding:7px 11px;
  font-size:12px;color:var(--ink-2);background:var(--surface-2)}
.widgets .w.on{border-style:solid;border-color:var(--s1);color:var(--ink)}
.gov h4{margin:14px 0 6px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:var(--muted);
  font-weight:700;
  padding:0}
.gov .line{display:flex;justify-content:space-between;gap:8px;padding:5px 0;font-size:12.5px;
  border-bottom:1px dashed var(--border)}
.gov .line:last-child{border-bottom:none}
.gov .line .k{color:var(--muted)}.gov .line .v{text-align:right;color:var(--ink);font-weight:600}
.gov .line .v.ok{color:var(--good-ink)}.gov .line .v.warn{color:var(--warn-ink)}
.gov .src{display:flex;align-items:center;gap:7px;font-size:12.5px;padding:4px 0;color:var(--ink-2)}
.gov .src .n{color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.gov .muted{color:var(--muted);font-size:12.5px}
.conf{display:flex;align-items:center;gap:8px;margin-top:4px}
.conf .bar{flex:1;height:6px;border-radius:3px;background:var(--surface-2);overflow:hidden;
  border:1px solid var(--border)}
.conf .bar i{display:block;height:100%}
.confwhy{color:var(--muted);font-size:11.5px;margin-top:4px}
.hazard{margin-top:10px;font-size:12px;color:var(--ink-2);background:rgba(250,178,25,.10);border:1px solid rgba(250,
  178,25,.35);
  border-radius:8px;padding:9px 10px;line-height:1.45}
.hazard b{color:var(--warn-ink)}
.hazard.crit{background:rgba(208,59,59,.08);border-color:rgba(208,59,59,.3)}.hazard.crit b{color:var(--critical)}
.auditnote{margin-top:10px;font-size:11.5px;color:var(--muted)}
.gcard{border:1px solid var(--border);border-radius:var(--radius-sm);background:var(--surface);padding:14px;
  height:100%}
.gcard .dom{font-size:11px;font-weight:700;letter-spacing:.4px;text-transform:uppercase;color:var(--s1)}
.gcard h3{margin:6px 0 4px;font-size:15px;font-weight:700;color:var(--ink);padding:0;line-height:1.3}
.gcard p{margin:0;color:var(--ink-2);font-size:12.5px;line-height:1.45}
.gcard .meta{margin-top:10px;font-size:11.5px;color:var(--muted);display:flex;gap:10px;flex-wrap:wrap}
.catrow{border:1px solid var(--border);border-radius:9px;margin-bottom:8px;background:var(--surface-2);
  overflow:hidden}
.catrow summary{cursor:pointer;list-style:none;padding:11px 13px;display:flex;align-items:center;gap:10px;
  font-size:13.5px;
  color:var(--ink)}
.catrow summary::-webkit-details-marker{display:none}
.catrow summary .cn{font-weight:700}.catrow summary .pu{color:var(--muted);font-size:12px;font-weight:400;flex:1}
.catrow .fields{padding:0 13px 12px;font-size:12.5px;color:var(--ink-2)}
.catrow .fields .fld{padding:4px 0;border-top:1px dashed var(--border)}
.catrow .plain{padding:11px 13px;color:var(--ink)}
.gterm{border-bottom:1px solid var(--border);padding:9px 2px;font-size:13px;color:var(--ink-2)}.gterm b{
  color:var(--ink)}
.metric{display:grid;grid-template-columns:200px 1fr;gap:10px;padding:9px 2px;border-bottom:1px solid var(--border);
  font-size:13px;color:var(--ink-2)}
.metric .mn{font-weight:700;color:var(--ink)}.metric .mv{color:var(--muted);font-size:12px}
.menuitem{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--ink-2)}
.who{font-size:12.5px;color:var(--ink-2);line-height:1.6}.who b{color:var(--ink)}
.footnote{max-width:1500px;margin:8px auto 30px;padding:0 20px;color:var(--muted);font-size:11.5px}
""".replace("MONO", MONO).replace("FONT", FONT)

STREAMLIT_CSS = """
html,body,.stApp,.stApp button,.stApp input,.stApp textarea,.stApp select,[data-testid="stToast"],
[data-testid="stDialog"],[data-testid="stPopoverBody"],
.stApp [data-testid="stMarkdownContainer"]{font-family:FONT!important}
.stApp [data-testid="stMarkdownContainer"]:has(.rowgrid){font-size:14px;line-height:1.4;color:var(--ink)}
.stApp [data-testid="stMarkdownContainer"] .rowgrid svg{display:block;max-width:100%}
.stApp{background:var(--plane)!important;color:var(--ink)}
header[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],[data-testid="stDecoration"],[data-testid="stToolbar"]{display:none!important}
[data-testid="stMainBlockContainer"],.block-container{max-width:none!important;padding:0 0 24px!important}
.stApp [data-testid="stVerticalBlock"]{gap:0}
.stMarkdown p,.stApp label,.stApp [data-testid="stWidgetLabel"] p{color:var(--ink-2)}
.stApp [data-testid="stHtml"]{color:var(--ink)}
/* top bar */
.st-key-topbar{position:sticky;top:0;z-index:40;background:var(--surface);border-bottom:1px solid var(--border);
  padding:10px 20px!important;gap:12px!important;flex-wrap:nowrap!important}
.st-key-topbar [data-testid="stElementContainer"],.st-key-topbar [data-testid="stPopover"]{width:auto!important}
/* banner and shell */
.st-key-banner{max-width:1500px;margin:14px auto 0;padding:0 20px;width:100%}
.st-key-shell{max-width:1500px;margin:0 auto;padding:16px 20px!important;width:100%}
.st-key-shell>[data-testid="stHorizontalBlock"],
  .st-key-shell [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"] .st-key-rail){
  gap:16px!important;align-items:flex-start;flex-wrap:nowrap}
[data-testid="stColumn"]:has(.st-key-rail){flex:0 0 236px!important;width:236px!important;min-width:236px!important}
[data-testid="stColumn"]:has(.st-key-gov){flex:0 0 300px!important;width:300px!important;min-width:300px!important}
[data-testid="stColumn"]:has(.st-key-main){flex:1 1 0!important;min-width:0!important;width:auto!important}
@media(max-width:1180px){
  [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"] .st-key-rail){flex-wrap:wrap!important}
  [data-testid="stColumn"]:has(.st-key-rail),[data-testid="stColumn"]:has(.st-key-gov),
  [data-testid="stColumn"]:has(.st-key-main){flex:1 1 100%!important;width:100%!important;min-width:100%!important}
}
/* cards: the concept's .card on keyed containers */
.st-key-rail,.st-key-gov,[class*="st-key-card-"]{background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);box-shadow:var(--shadow)}
.st-key-rail{padding:10px!important;gap:1px!important}
.st-key-gov{padding:14px!important}
[class*="st-key-card-"]{padding:14px!important;margin-bottom:16px}
.st-key-main{gap:0!important}
/* rail buttons as nav items */
.st-key-rail .stButton button{justify-content:flex-start!important;border:none!important;
  background:transparent!important;color:var(--ink-2)!important;
  padding:8px!important;min-height:0!important;border-radius:8px!important;font-size:13px;
  font-weight:400;box-shadow:none!important;width:100%}
.st-key-rail .stButton button:hover{background:var(--surface-2)!important;color:var(--ink)!important}
.st-key-rail .stButton button>div,.st-key-rail .stButton button>div>span{width:100%;
  justify-content:flex-start!important}
.st-key-rail .stButton button [data-testid="stMarkdownContainer"]{width:100%;min-width:0}
.st-key-rail .stButton button p{font-size:13px!important;text-align:left;display:flex;justify-content:space-between;
  align-items:center;gap:9px;width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--ink-2)}
.st-key-rail .stButton button:hover p{color:var(--ink)}
.st-key-rail .stButton button p code{margin-left:auto;background:none!important;border:none;padding:0;
  color:var(--muted)!important;font:600 12px/1.4 FONT;font-variant-numeric:tabular-nums}
.st-key-rail .st-key-nav-new .stButton button{background:var(--s1)!important;color:#fff!important;
  border:1px solid var(--border)!important;
  border-radius:9px!important;padding:9px!important;font-weight:700!important;margin:2px 0 4px}
.st-key-rail .st-key-nav-new .stButton button>div,.st-key-rail .st-key-nav-new .stButton button>div>span{
  justify-content:center!important}
.st-key-rail .st-key-nav-new .stButton button p{color:#fff!important;font-weight:700!important;
  justify-content:center!important;
  font-size:13.5px!important}
.st-key-rail .st-key-nav-new .stButton button:hover{filter:brightness(1.05);background:var(--s1)!important}
.stApp button:disabled{opacity:.45;cursor:not-allowed;filter:none!important}
.st-key-sem{margin-top:6px;border-top:1px dashed var(--border);padding-top:6px}
/* chips (top bar popovers / buttons, filter row) */
.st-key-topbar .stButton button,.st-key-topbar [data-testid="stPopover"] button,[class*="st-key-chip-"] button{
  border:1px solid var(--border)!important;border-radius:999px!important;background:var(--surface-2)!important;
  color:var(--ink-2)!important;padding:5px 10px!important;min-height:0!important;font-size:12px!important;
  font-weight:600!important;box-shadow:none!important;line-height:1.2}
.st-key-topbar .stButton button p,.st-key-topbar [data-testid="stPopover"] button p,[class*="st-key-chip-"] button p{
  font-size:12px!important;font-weight:600;color:var(--muted)}
.st-key-topbar button p strong,[class*="st-key-chip-"] button p strong{color:var(--ink)}
.st-key-topbar button:hover,[class*="st-key-chip-"] button:hover{border-color:var(--s1)!important}
.st-key-theme-btn button{border-radius:8px!important;padding:6px 10px!important}
.st-key-theme-btn button p{color:var(--ink-2)!important}
/* ask card */
.st-key-askrow{gap:10px!important;align-items:stretch!important;flex-wrap:nowrap!important}
.st-key-askbox{flex:1 1 auto;background:var(--surface-2);border:1px solid var(--border);border-radius:12px;
  padding:8px 12px!important;min-width:0}
.st-key-askbox [data-baseweb="input"],.st-key-askbox [data-baseweb="base-input"],.st-key-askbox input{
  border:none!important;background:transparent!important;box-shadow:none!important;padding:0!important}
.st-key-askbox input{font-size:15px!important;color:var(--ink)!important;min-height:24px}
.st-key-askbox [data-testid="stTextInputRootElement"]{border:none!important;background:transparent!important}
.st-key-askrow [data-testid="stFormSubmitButton"],.st-key-askrow [data-testid="stElementContainer"]:has(button){
  display:flex;align-items:stretch;width:auto!important}
.st-key-askrow [data-testid="stFormSubmitButton"] button{background:var(--s1)!important;color:#fff!important;
  border:none!important;
  border-radius:10px!important;padding:0 18px!important;font-weight:700!important;height:100%;min-height:52px}
.st-key-askrow [data-testid="stFormSubmitButton"] button p{color:#fff!important;font-weight:700!important;
  font-size:14px}
[data-testid="stForm"]{border:none!important;padding:0!important;background:transparent!important}
.st-key-suggest{gap:6px!important;margin-top:10px;flex-wrap:wrap!important}
.st-key-suggest .stButton button{font-size:12px!important;color:var(--ink-2);border:1px solid var(--border);
  border-radius:999px;
  padding:4px 10px!important;background:var(--surface);min-height:0;box-shadow:none;font-weight:400}
.st-key-suggest .stButton button p{font-size:12px!important}
.st-key-suggest .stButton button:hover{border-color:var(--s1);color:var(--s1)}
.st-key-suggest .stButton button:hover p{color:var(--s1)}
/* report card pieces */
.st-key-filters{gap:8px!important;margin:14px 0 4px;flex-wrap:wrap!important}
.st-key-filters .chipf{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--border);
  background:var(--surface-2);
  border-radius:8px;padding:6px 10px;font-size:12px;color:var(--ink-2);font-weight:600}
.st-key-filters .chipf .k{color:var(--muted);font-weight:500}.st-key-filters .chipf b{color:var(--ink)}
.st-key-chip-rank button,.st-key-chip-layout button{border-radius:8px!important;padding:6px 10px!important}
/* follow-ups */
.st-key-threadrow{gap:8px!important;margin-bottom:8px;flex-wrap:wrap!important}
.thread{font-size:12px;color:var(--muted)}.thread .t{color:var(--ink-2)}.thread b{color:var(--ink)}
.thread .sep{margin:0 5px;color:var(--muted)}
.st-key-thread-back button{border-radius:8px!important;padding:3px 9px!important;min-height:0!important}
.st-key-thread-back button p{font-size:12px!important}
.st-key-followrow{gap:8px!important;align-items:stretch!important;flex-wrap:nowrap!important;margin-top:12px}
.st-key-followbox{flex:1 1 auto;min-width:0;background:var(--surface-2);border:1px dashed var(--s1);border-radius:10px;
  padding:4px 10px!important}
.st-key-followbox [data-baseweb="input"],.st-key-followbox [data-baseweb="base-input"],.st-key-followbox input,
.st-key-followbox [data-testid="stTextInputRootElement"]{border:none!important;background:transparent!important;
  box-shadow:none!important;padding:0!important}
.st-key-followbox input{font-size:13.5px!important;color:var(--ink)!important;min-height:30px}
.st-key-followrow [data-testid="stFormSubmitButton"] button{background:var(--s1)!important;border:none!important;
  border-radius:10px!important;padding:0 16px!important;height:100%;min-height:40px}
.st-key-followrow [data-testid="stFormSubmitButton"] button p{color:#fff!important;font-weight:700!important}
.st-key-followchips{gap:6px!important;margin-top:8px;flex-wrap:wrap!important}
.st-key-followchips .fq{font-size:12px;color:var(--muted)}
.st-key-followchips .stButton button{font-size:12px!important;color:var(--ink-2);border:1px solid var(--border);
  border-radius:999px;padding:3px 10px!important;background:var(--surface);min-height:0;box-shadow:none;font-weight:400}
.st-key-followchips .stButton button p{font-size:12px!important}
.st-key-followchips .stButton button:hover{border-color:var(--s1);color:var(--s1)}
.st-key-followchips .stButton button:hover p{color:var(--s1)}
.st-key-fbrow{gap:10px!important;align-items:center!important;margin-top:14px}
.st-key-fbrow .fbq{font-size:12.5px;color:var(--muted)}
/* governance actions: the concept's .actions grid */
.st-key-gov-actions{display:grid!important;grid-template-columns:1fr 1fr;gap:8px!important;margin-top:12px}
.st-key-gov-actions [data-testid="stElementContainer"]{width:100%!important}
.st-key-gov-actions .st-key-act-save,.st-key-gov-actions [data-testid="stElementContainer"]:has(.st-key-act-save){
  grid-column:1/3}
.st-key-gov-actions button{width:100%;border:1px solid var(--border)!important;background:var(--surface-2)!important;
  color:var(--ink)!important;
  border-radius:8px!important;padding:9px!important;font-size:12.5px!important;font-weight:600!important;
  min-height:0;box-shadow:none}
.st-key-gov-actions button p{font-size:12.5px!important;font-weight:600;color:var(--ink)!important}
.st-key-act-save button{background:var(--s1)!important;color:#fff!important;border-color:transparent!important}
.st-key-act-save button p{color:#fff!important}
.st-key-gov-actions button:hover{filter:brightness(1.04)}
/* tabs and gallery */
.st-key-tabs{gap:6px!important;margin:14px 0;flex-wrap:wrap!important}
.st-key-tabs .stButton button{padding:7px 13px!important;border:1px solid var(--border);border-radius:999px;
  background:var(--surface-2);
  color:var(--ink-2);font-size:12.5px;font-weight:600;min-height:0;box-shadow:none}
.st-key-tabs .stButton button p{font-size:12.5px!important;font-weight:600}
.st-key-gal,.st-key-galsaved{display:grid!important;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));
  gap:14px!important;
  margin-top:14px}
.st-key-gal>div,.st-key-galsaved>div{width:100%!important;min-width:0}
[class*="st-key-gcard-"]{position:relative;transition:.12s;border-radius:var(--radius-sm)}
[class*="st-key-gcard-"]:hover{transform:translateY(-2px)}
[class*="st-key-gcard-"] [data-testid="stElementContainer"]:has(.gcard),[class*="st-key-gcard-"] .stHtml,
[class*="st-key-saved-"] [data-testid="stElementContainer"]:has(.gcard){height:100%}
.gcard{box-sizing:border-box}
[class*="st-key-gcard-"]:hover .gcard{border-color:var(--s1);box-shadow:var(--shadow)}
/* the whole card is the Run button: its keyed element container (st-key-gal-N) covers the card */
[class*="st-key-gal-"]{position:absolute!important;inset:0;width:100%!important;height:100%!important;z-index:2}
[class*="st-key-gal-"] .stButton,[class*="st-key-gal-"] .stButton button{position:absolute!important;inset:0;
  width:100%!important;height:100%!important;opacity:0;cursor:pointer}
[class*="st-key-saved-"]{gap:8px!important}
[class*="st-key-savedacts-"]{gap:6px!important;flex-wrap:wrap!important;margin-top:-4px}
[class*="st-key-savedacts-"] button,[class*="st-key-savedacts-"] [data-testid="stPopover"] button{
  font-size:12px!important;
  padding:4px 10px!important;min-height:0!important;border-radius:8px!important}
[class*="st-key-savedacts-"] button p{font-size:12px!important}
/* Streamlit widgets in the concept's colours (both themes) */
.stApp button[data-testid^="stBaseButton-secondary"],.stApp [data-testid="stPopover"] button,
.stApp [data-testid="stDownloadButton"] button{background:var(--surface-2);color:var(--ink);
  border-color:var(--border)}
.stApp button[data-testid^="stBaseButton-secondary"] p,.stApp [data-testid="stDownloadButton"] button p{
  color:var(--ink)}
.stApp button[data-testid^="stBaseButton-primary"],
  [data-testid="stPopoverBody"] button[data-testid^="stBaseButton-primary"],
[data-testid="stDialog"] button[data-testid^="stBaseButton-primary"]{background:var(--s1);border-color:transparent;
  color:#fff}
.stApp button[data-testid^="stBaseButton-primary"] p,
  [data-testid="stPopoverBody"] button[data-testid^="stBaseButton-primary"] p,
[data-testid="stDialog"] button[data-testid^="stBaseButton-primary"] p{color:#fff!important}
.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-baseweb="select"]>div,.stApp textarea,
[data-testid="stDialog"] [data-baseweb="input"],[data-testid="stDialog"] [data-baseweb="select"]>div,
[data-testid="stDialog"] [data-baseweb="base-input"],[data-testid="stPopoverBody"] [data-baseweb="base-input"],
[data-testid="stPopoverBody"] [data-baseweb="select"]>div,
[data-testid="stPopoverBody"] [data-baseweb="input"]{background:var(--surface-2)!important;
  border-color:var(--border)!important}
.stApp input,.stApp textarea,[data-testid="stDialog"] input,[data-testid="stPopoverBody"] input,
.stApp [data-baseweb="select"] div,[data-testid="stDialog"] [data-baseweb="select"] div,
[data-testid="stPopoverBody"] [data-baseweb="select"] div{color:var(--ink)!important;
  -webkit-text-fill-color:var(--ink)}
[data-baseweb="select"] svg,[data-testid="stDialog"] [data-baseweb="select"] svg{color:var(--muted)}
[data-testid="stSelectbox"]>div>div,[data-testid="stMultiSelect"]>div>div{background:var(--surface-2)!important;
  border-color:var(--border)!important}
[data-testid="stSelectbox"] button,[data-testid="stMultiSelect"] button{color:var(--muted)!important}
[role="listbox"]{background:var(--surface)!important;color:var(--ink)!important;border-color:var(--border)!important}
[role="option"]{color:var(--ink-2)!important;background:transparent}
[role="option"]:hover,[role="option"][aria-selected="true"]{background:var(--surface-2)!important;
  color:var(--ink)!important}
.stApp input::placeholder{color:var(--muted)!important;-webkit-text-fill-color:var(--muted)}
[data-testid="stPopoverBody"],[data-baseweb="popover"]>div,[data-baseweb="menu"],[data-baseweb="popover"] ul{
  background:var(--surface)!important;color:var(--ink)!important;border-color:var(--border)!important}
[data-baseweb="popover"] li{color:var(--ink-2)!important}
[data-baseweb="popover"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{
  background:var(--surface-2)!important}
[data-testid="stPopoverBody"]{border:1px solid var(--border)!important;border-radius:10px!important;
  box-shadow:var(--shadow-lg)!important}
[data-testid="stPopoverBody"] p,[data-testid="stPopoverBody"] label,[data-testid="stDialog"] p,
[data-testid="stDialog"] label{color:var(--ink-2)}
[data-testid="stDialog"]{background:rgba(11,11,11,.45)!important}
[data-testid="stDialog"]>div{background:var(--surface)!important;border:1px solid var(--border)!important;
  border-radius:14px!important;box-shadow:var(--shadow-lg)!important;color:var(--ink)}
[data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],[data-testid="stTextAreaRootElement"]{
  background:var(--surface-2)!important;border-color:var(--border)!important}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"],[data-testid="stSlider"] [data-testid^="stSliderTick"]{
  color:var(--ink-2)!important}
[data-testid="stDialog"] h2,[data-testid="stDialog"] [data-testid="stHeading"] *{color:var(--ink)!important;
  font-size:16px!important}
[data-testid="stToast"]{background:var(--ink)!important;color:var(--plane)!important;border-radius:9px!important;
  box-shadow:var(--shadow-lg)!important}
[data-testid="stToast"] p,[data-testid="stToast"] *{color:var(--plane)!important;font-weight:600;font-size:13px}
.stApp [data-testid="stFileUploaderDropzone"]{background:var(--surface-2);border:1px dashed var(--border)}
.stApp [data-testid="stFileUploaderDropzone"] *{color:var(--ink-2)}
.stApp [data-testid="stNumberInputContainer"] button,
  [data-testid="stDialog"] [data-testid="stNumberInputContainer"] button{
  background:var(--surface-2);color:var(--ink-2)}
[data-testid="stDialog"] [data-testid="stSliderThumbValue"],[data-testid="stDialog"] [data-testid="stSliderTickBar"]{
  color:var(--ink-2)}
[data-testid="stDialog"] button[data-testid^="stBaseButton-secondary"]{background:var(--surface-2);color:var(--ink);
  border-color:var(--border)}
[data-testid="stDialog"] button[data-testid^="stBaseButton-secondary"] p{color:var(--ink)}
[data-testid="stDialog"] button[aria-label="Close"]{color:var(--muted)}
.stApp [data-testid="stFeedback"] button,.stApp [data-testid="stFeedback"] span{color:var(--muted)}
.stApp [data-testid="stCheckbox"] p{color:var(--ink-2)}
.stApp [data-testid="stSpinner"] *{color:var(--muted)}
@media (prefers-reduced-motion: reduce){.step.run .tick{animation:none}[class*="st-key-gcard-"]{transition:none}}
""".replace("FONT", FONT)


def css(mode: str = "light", active_keys: tuple[str, ...] = ()) -> str:
    """The stylesheet for one run: the token set for ``mode`` (and the active rail / tab items, see active_css)."""
    tokens = DARK if mode == "dark" else LIGHT
    root = "".join(f"--{name}:{value};" for name, value in tokens.items())
    scheme = "dark" if mode == "dark" else "light"
    return (f"<style>:root{{color-scheme:{scheme};{root}--radius:12px;--radius-sm:8px}}"
            f"{CONCEPT_CSS}{STREAMLIT_CSS}{_active_rules(active_keys)}</style>")


def active_css(active_keys: tuple[str, ...]) -> str:
    """The active rail and tab items highlighted, drawn after the page (a new answer joins Recent while it runs)."""
    return f"<style>{_active_rules(active_keys)}</style>"


def _active_rules(active_keys: tuple[str, ...]) -> str:
    active = "".join(
        f".st-key-rail .st-key-{key} .stButton button{{background:var(--s1-soft)!important;color:var(--ink)!important}}"
        f".st-key-rail .st-key-{key} .stButton button p{{color:var(--ink)!important;font-weight:600!important}}"
        for key in active_keys if key.startswith("nav-") and not key.startswith("nav-recent-"))
    active += "".join(  # the answer on screen, in Recent: marked without a second highlighted row
        f".st-key-rail .st-key-{key} .stButton button p{{color:var(--s1)!important;font-weight:600!important}}"
        for key in active_keys if key.startswith("nav-recent-"))
    active += "".join(
        f".st-key-tabs .st-key-{key} .stButton button{{background:var(--s1)!important;"
        f"border-color:transparent!important}}"
        f".st-key-tabs .st-key-{key} .stButton button p{{color:#fff!important}}"
        for key in active_keys if key.startswith("tab-"))
    return active


def _e(text) -> str:
    return escape(str(text), quote=True)


# --- top bar, banner, rail ---------------------------------------------------------------------------

def brand() -> str:
    return '<div class="brand"><span class="dot">N</span> NSH&nbsp;Reporting <small>· agentic</small></div>'


def phi_chip() -> str:
    return '<span class="chip ok">● PHI-minimized</span>'


def banner(html: str) -> str:
    return f'<div class="banner"><div class="b">{html}</div></div>'


def grp(title: str) -> str:
    return f'<div class="grp">{_e(title)}</div>'


def rail_note(text: str) -> str:
    return f'<div class="railnote">{_e(text)}</div>'


def phi_row() -> str:
    return '<div class="navrow"><span>PHI fields</span><span class="pill phi">masked</span></div>'


def hint(text: str) -> str:
    return f'<div class="hint">{text}</div>'


def empty_state(title: str, sub: str) -> str:
    return (f'<div class="empty"><div class="big">✦</div><div style="margin-top:8px;font-size:15px;color:var(--ink)">'
            f'{_e(title)}</div><div style="margin-top:4px">{sub}</div></div>')


def chip(key: str, value: str) -> str:
    return f'<span class="chipf"><span class="k">{_e(key)}</span> <b>{_e(value)}</b></span>'


# --- pipeline strip and trace ------------------------------------------------------------------------

TICKS = {"done": "✓", "stopped": "?", "failed": "✕"}


def steps(items: list[dict], running: int | None = None) -> str:
    """The agent pipeline: one pill per step. ``running`` marks the step in progress (pulsing tick)."""
    out = []
    for i, step in enumerate(items):
        state = "run" if running is not None and i == running else step.get("status", "skipped")
        if running is not None and i < running:
            state = "done"
        if running is not None and i > running:
            state = "skipped"
        tick = TICKS.get(state, str(i + 1))
        ms = step.get("ms")
        extra = f' <span class="ms">{ms:,.0f} ms</span>' if (ms and state == "done" and ms >= 1) else ""
        out.append(f'<span class="step {state}"><span class="tick">{tick}</span> {_e(step["name"])}{extra}</span>')
    return '<div class="steps">' + '<span class="arw">›</span>'.join(out) + "</div>"


_SQL_WORDS = ("SELECT", "FROM", "WHERE", "GROUP", "BY", "ORDER", "JOIN", "LEFT", "INNER", "ON", "AS", "AND", "OR",
              "CASE", "WHEN", "THEN", "ELSE", "END", "WITH", "LIMIT", "IN", "NOT", "NULL", "IS", "DATE", "SUM", "AVG",
              "COUNT", "NULLIF", "DISTINCT", "HAVING", "DESC", "ASC", "MIN", "MAX", "ROUND", "CAST", "COALESCE",
              "OVER", "PARTITION", "BETWEEN", "LIKE", "UNION", "ALL", "INTERVAL", "EXTRACT", "DATE_TRUNC")


def pretty_sql(sql: str) -> str:
    try:
        import sqlglot
        return sqlglot.transpile(sql, read="duckdb", write="duckdb", pretty=True)[0]
    except Exception:  # noqa: BLE001 - show the SQL as it ran when it cannot be pretty-printed
        return sql


def highlight_sql(sql: str, comment: str | None = None) -> str:
    """SQL as the concept's code block: keywords blue, strings aqua, the comment muted."""
    import re

    text = _e(pretty_sql(sql))
    text = re.sub(r"(&#x27;[^&]*?&#x27;)", r'<span class="st">\1</span>', text)
    words = "|".join(_SQL_WORDS)
    text = re.sub(rf"(?<![\w.])({words})(?![\w])", r'<span class="kw">\1</span>', text, flags=re.I)
    head = f'<span class="cm">-- {_e(comment)}</span>\n' if comment else ""
    return f'<pre class="code">{head}{text}</pre>'


def check_pills(checks: list[dict]) -> str:
    mark = {"passed": "✓", "applied": "✓", "warning": "!", "blocked": "✕"}
    pills = "".join(f'<span class="c {_e(c["status"])}" title="{_e(c.get("detail") or "")}">'
                    f'{mark.get(c["status"], "✓")} {_e(c["label"])}</span>' for c in checks)
    return f'<div class="checks">{pills}</div>' if pills else ""


def trace(rows: list[tuple[str, str]], sql: str | None, comment: str | None, checks: list[dict],
          summary: str = "Reasoning &amp; generated query",
          aside: str = "(what the platform decided — reviewable)") -> str:
    """The expandable "Reasoning & generated query": key-value lines, the SQL, the check pills."""
    kv = "".join(f'<span class="k">{_e(k)}</span><span class="v">{v}</span>' for k, v in rows)
    code = ""
    if sql:
        pretty = pretty_sql(sql)
        code = (f'<div class="codewrap"><button class="copysql" type="button" data-sql="{_e(pretty)}" '
                f'title="Copy the SQL">⧉ Copy SQL</button>{highlight_sql(pretty, comment)}</div>')
    return (f'<details class="trace" open><summary><span class="caret">▸</span> {summary} '
            f'<span style="color:var(--muted);font-weight:500">{aside}</span></summary><div class="inner">'
            f'<div class="kv">{kv}</div>{code}{check_pills(checks)}</div></details>')


def thread(questions: list[str]) -> str:
    """A follow-up's breadcrumb: the first question, the earlier follow-ups, then this one in bold."""
    *before, now = questions
    parts = [f'<span class="t">{_e(q)}</span>' for q in before] + [f"<b>{_e(now)}</b>"]
    return '<div class="thread"><span>Follow-up of </span>' + '<span class="sep">›</span>'.join(parts) + "</div>"


STORY_MARKS = {"ok": "✓", "bad": "✕", "fix": "↻", "warn": "!", "info": "•"}


def story(chapters: list[dict], summary: str = "How it got here",
          aside: str = "(each step it took, from the engine's own log)") -> str:
    """The expandable "How it got here": a numbered timeline of chapters, each with a title, a line and items.
    A chapter is {title, tone (ok | fix | stop | fail), ms, sub (HTML), items [(ok | bad | fix | warn | info,
    HTML)]}; the HTML is escaped by the caller (ui/story.py)."""
    out = []
    for i, chapter in enumerate(chapters, 1):
        ms = chapter.get("ms")
        took = (f'<span class="ms">{ms / 1000:.1f} s</span>' if ms and ms >= 1000
                else f'<span class="ms">{ms:,.0f} ms</span>' if ms and ms >= 1 else "")
        sub = f'<div class="sub">{chapter["sub"]}</div>' if chapter.get("sub") else ""
        items = "".join(f'<li class="{tone}"><span class="m">{STORY_MARKS.get(tone, "•")}</span><span>{html}</span>'
                        f"</li>" for tone, html in chapter.get("items") or [])
        out.append(f'<div class="ch {chapter.get("tone", "ok")}"><span class="dot">{i}</span><div>'
                   f'<div class="ttl">{_e(chapter["title"])}{took}</div>{sub}'
                   f'{f"<ul>{items}</ul>" if items else ""}</div></div>')
    return (f'<details class="trace story" open><summary><span class="caret">▸</span> {summary} '
            f'<span style="color:var(--muted);font-weight:500">{aside}</span></summary><div class="inner">'
            f'<div class="tl">{"".join(out)}</div></div></details>')


def code(text: str) -> str:
    return f"<code>{_e(text)}</code>"


# --- report head and widget kit ----------------------------------------------------------------------

def report_head(title: str, seconds: float | None, cached: bool, narrative_html: str) -> str:
    chips = ""
    if seconds is not None:
        chips += f'<span class="chip"><span class="k">Generated</span> in {seconds:.1f}s</span>'
    if cached:
        chips += '<span class="chip"><span class="k">From</span> cache</span>'
    narr = f'<p class="narr">{narrative_html}</p>' if narrative_html else ""
    return f'<div class="rtitle"><h2>{_e(title)}</h2>{chips}</div>{narr}'


KIT = (("kpi tiles", "▦ KPI tile"), ("ranked bar", "▬ Ranked / grouped bar"), ("trend line", "╱ Trend line"),
       ("donut", "◐ Donut"), ("diverging bar", "⇄ Diverging bar"), ("scatter", "⁘ Scatter / bubble"),
       ("grid", "▤ Data grid"), ("export", "⇲ Export"))


def widget_kit(used: list[str]) -> str:
    used_set = {u.split(" (")[0] for u in used} | {"export"}
    if "split bar" in used_set:
        used_set.add("ranked bar")
    items = "".join(f'<span class="w{" on" if key in used_set else ""}">{_e(text)}</span>' for key, text in KIT)
    return (f'<div style="margin-top:16px"><div class="eyebrow" style="margin-bottom:8px">Widget kit the report '
            f'composes from</div><div class="widgets">{items}</div></div>')


def status_card(title: str, lines: list[str], tone: str = "crit") -> str:
    body = "".join(f"<div>— {_e(line)}</div>" for line in lines)
    return (f'<div class="rtitle"><h2>{_e(title)}</h2></div>'
            f'<div class="hazard {tone}" style="margin-top:10px">{body}</div>')


# --- governance panel --------------------------------------------------------------------------------

def gov_section(title: str, body: str) -> str:
    return f"<h4>{_e(title)}</h4>{body}"


def gov_line(key: str, value: str, tone: str = "") -> str:
    return f'<div class="line"><span class="k">{_e(key)}</span><span class="v {tone}">{value}</span></div>'


def gov_source(name: str, note: str = "") -> str:
    return f'<div class="src">◆ <code>{_e(name)}</code> <span class="n">{_e(note)}</span></div>'


def confidence_bar(level: str | None, reasons: list[str]) -> str:
    if not level:
        return '<div class="muted">—</div>'
    width, color, text = {"high": (86, "var(--good)", "High"), "medium": (55, "var(--warning)", "Medium"),
                          "low": (22, "var(--critical)", "Low")}[level]
    tone = {"high": "var(--good-ink)", "medium": "var(--warn-ink)", "low": "var(--critical)"}[level]
    why = f'<div class="confwhy">{_e("; ".join(reasons))}</div>' if reasons else ""
    return (f'<div class="conf"><span class="bar"><i style="width:{width}%;background:{color}"></i></span>'
            f'<span style="font-weight:700;color:{tone}">{text}</span></div>{why}')


def hazard(html: str, tone: str = "") -> str:
    return f'<div class="hazard {tone}">{html}</div>'


def gov_panel(sections: str) -> str:
    return (f'<div class="gov"><div class="hd" style="padding:0 0 10px;border-bottom:1px solid var(--border);'
            f'margin:-2px 0 8px">Trust &amp; governance</div>{sections}</div>')


def audit_note(request_id: str | None = None) -> str:
    rid = (f" This answer's request ID is <code>{_e(request_id)}</code>: quote it when reporting a problem."
           if request_id else "")
    return ('<div class="auditnote">Audit: the question, generated SQL, user and row count are logged for every '
            f'answer; row values never are.{rid}</div>')


# Sort the detail grid and copy the SQL. st.html runs it (unsafe_allow_javascript) inside the element that holds
# the table or the code block, so it only listens there; no f-string, the braces are JavaScript.
INTERACTIONS_JS = """<script>
(function () {
  var root = document.currentScript && document.currentScript.parentNode;
  if (!root || root.dataset.nshBound) return;
  root.dataset.nshBound = "1";
  function fallbackCopy(text) {
    var area = document.createElement("textarea");
    area.value = text; area.style.position = "fixed"; area.style.opacity = "0";
    document.body.appendChild(area); area.select();
    try { document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(area);
  }
  function copied(button) {
    var label = button.textContent;
    button.textContent = "✓ Copied"; button.classList.add("done");
    setTimeout(function () { button.textContent = label; button.classList.remove("done"); }, 1500);
  }
  function key(cell, numeric) {
    var v = cell.getAttribute("data-v");
    if (v === null) v = cell.textContent.trim();
    if (v === "" || v === "—") return null;
    if (!numeric) return v;
    var n = parseFloat(String(v).replace(/[^0-9eE+.-]/g, ""));
    return isNaN(n) ? null : n;
  }
  function sortBy(th) {
    var body = th.closest("table").tBodies[0], heads = th.parentNode.children;
    var index = Array.prototype.indexOf.call(heads, th), numeric = th.getAttribute("data-num") === "1";
    var dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    var sign = dir === "ascending" ? 1 : -1;
    Array.prototype.forEach.call(heads, function (h) { h.removeAttribute("aria-sort"); });
    th.setAttribute("aria-sort", dir);
    var rows = Array.prototype.map.call(body.rows, function (row) { return [key(row.cells[index], numeric), row]; });
    rows.sort(function (a, b) {
      if (a[0] === null || b[0] === null) return (a[0] === null) - (b[0] === null);
      if (numeric) return sign * (a[0] - b[0]);
      return sign * String(a[0]).localeCompare(String(b[0]), undefined, {numeric: true, sensitivity: "base"});
    });
    rows.forEach(function (pair) { body.appendChild(pair[1]); });
  }
  root.addEventListener("click", function (event) {
    var copy = event.target.closest("button.copysql");
    if (copy) {
      var text = copy.getAttribute("data-sql") || "";
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(function () { copied(copy); },
                                                 function () { fallbackCopy(text); copied(copy); });
      } else { fallbackCopy(text); copied(copy); }
      return;
    }
    var sort = event.target.closest("table.grid[data-sortable] th");
    if (sort) sortBy(sort);
  });
})();
</script>"""


# --- gallery and catalog -----------------------------------------------------------------------------

def gcard(domain: str, title: str, blurb: str, meta: list[str]) -> str:
    spans = "".join(f"<span>{_e(m)}</span>" for m in meta)
    return (f'<div class="gcard"><div class="dom">{_e(domain)}</div><h3>{_e(title)}</h3><p>{_e(blurb)}</p>'
            f'<div class="meta">{spans}</div></div>')


def section_head(title: str, narr: str) -> str:
    return f'<div class="rtitle"><h2>{_e(title)}</h2></div><p class="narr">{narr}</p>'


def view_row(view: dict) -> str:
    phi = view.get("phi_columns") or []
    pill = '<span class="pill phi">PHI</span>' if phi else '<span class="pill nophi">non-PHI</span>'
    fields = "".join(
        f'<div class="fld"><code>{_e(c["name"])}</code> {_e(c.get("description") or "")}'
        + (' <span class="pill phi">PHI</span>' if c.get("phi") else "") + "</div>" for c in view.get("columns") or [])
    meta = f'{_e(view.get("domain") or "")} · {_e(view.get("grain") or "")}'
    about = view.get("description") or ""
    about = about if len(about) <= 140 else about[:137].rstrip() + "…"
    return (f'<details class="catrow"><summary><span class="cn">{_e(view["name"])}</span><span class="pu">'
            f'{_e(about)}</span>{pill}<span class="caret" style="color:var(--muted)">▸'
            f'</span></summary><div class="fields"><div class="fld" style="border-top:none;color:var(--muted)">{meta}'
            f'</div>{fields}</div></details>')


def source_row(source: dict) -> str:
    return (f'<div class="catrow"><div class="plain"><b>{_e(source["name"])}</b> <span style="color:var(--muted);'
            f'font-size:12px">· base table · {int(source.get("rows") or 0):,} rows</span></div></div>')


def metric_row(metric: dict) -> str:
    return (f'<div class="metric"><div><div class="mn">{_e(metric.get("label") or metric["name"])}</div>'
            f'<div class="mv">{_e(metric["name"])} · {_e(metric.get("view") or "")}</div></div>'
            f'<div class="mf"><code>{_e(metric.get("sql") or "")}</code> '
            f'<span class="mv">{_e(metric.get("description") or "")}</span></div></div>')


def term_row(term: dict) -> str:
    return f'<div class="gterm"><b>{_e(term["term"])}</b> — {_e(term["definition"])}</div>'


def who(user: dict, role_text: str) -> str:
    scope = ", ".join(user.get("client_ids") or []) or "all clients"
    return (f'<div class="who">Signed in as <b>{_e(user["user_id"])}</b><br>Role <b>{_e(role_text)}</b><br>'
            f'Client scope <b>{_e(scope)}</b></div>')
