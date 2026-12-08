"""SkyGuard AI monitoring UI. All detection and replay remain in FastAPI."""
import os
import sys
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard.charts import SENSORS, reading_chart, gauge, drift_chart, alert_rows, sparkline, shap_chart


def favicon():
    image=Image.new('RGBA',(64,64),'#0B111B')
    d=ImageDraw.Draw(image)
    d.line([(32,7),(53,15),(53,32),(46,46),(32,56),(18,46),(11,32),(11,15),(32,7)],fill='#39BDF8',width=4,joint='curve')
    d.line([(19,31),(28,40),(44,22)],fill='#39BDF8',width=4,joint='curve')
    return image


st.set_page_config(page_title='SkyGuard AI',page_icon=favicon(),layout='wide',initial_sidebar_state='collapsed')
PAGES=['Live Monitor','Alerts','Station Health','Demo Controls']
UI_THEMES={
    'dark':dict(page='#0B111B',card='#141E2B',text='#FFFFFF',muted='#B6C5D8',border='#2A3648',heading='#39BDF8',input='#111A27',hover='#1B2A3C',shadow='rgba(0,0,0,.15)',good='#37D8A0',bad='#FF647C',progress_track='#2A3648',progress_fill='#39BDF8',progress_glow='0 0 5px rgba(57,189,248,.45), inset 0 0 0 1px rgba(255,255,255,.15)'),
    'light':dict(page='#EEF3F8',card='#FFFFFF',text='#142235',muted='#46586D',border='#C7D3E1',heading='#0879AD',input='#F7FAFD',hover='#E8F1F8',shadow='rgba(23,45,70,.07)',good='#087A55',bad='#B42340',progress_track='#E5E7EB',progress_fill='#2563EB',progress_glow='none'),
}
ICONS={
    'shield':'<path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11z"/><path d="m9 12 2 2 4-4"/>',
    'temperature_c':'<path d="M14 14.8V5a2 2 0 0 0-4 0v9.8a4 4 0 1 0 4 0z"/><path d="M12 9v8"/>',
    'pressure_hpa':'<path d="M4.9 19a10 10 0 1 1 14.2 0"/><path d="m12 14 4-5M4 12h2m12 0h2M12 4v2"/><circle cx="12" cy="14" r="1.5"/>',
    'humidity_pct':'<path d="M12 3C9 7 5 11 5 15a7 7 0 0 0 14 0c0-4-4-8-7-12z"/><path d="M8 15a4 4 0 0 0 4 4"/>',
    'latency_ms':'<path d="m13 2-9 12h7l-1 8 10-12h-8l1-8z"/>',
    'spike':'<path d="M3 16h5l3-12 4 16 3-4h3"/>',
    'frozen':'<path d="M12 2v20M3.3 7l17.4 10M3.3 17 20.7 7M9 4l3 3 3-3M9 20l3-3 3 3"/>',
    'heatwave':'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l2 2m10 10 2 2M19 5l-2 2M7 17l-2 2"/>',
    'baseline':'<path d="M3 12a9 9 0 1 1 3 6.7M3 5v7h7"/>',
}


def icon(name):
    return '<svg class="sg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+ICONS[name]+'</svg>'


def h(value):
    return escape(str(value),quote=True)


def html(content):
    st.markdown(content,unsafe_allow_html=True)


def apply_theme(theme):
    variables=';'.join('--sg-'+k.replace('_','-')+':'+v for k,v in UI_THEMES[theme].items())
    html('<style>@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap");:root{'+variables+'}'+"""
    .stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--sg-page);color:var(--sg-text);color-scheme:SCHEME}
    .stApp, .stApp button,.stApp input,.stApp select,.stApp textarea,.stApp label,.stApp p,.stApp h1,.stApp h2,.stApp h3,.stApp [data-baseweb]{font-family:Inter,system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
    #MainMenu,footer,[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],
    [data-testid="stDeployButton"],.stDeployButton,[data-testid="stStatusWidget"],
    [data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none!important}
    .block-container{max-width:1600px;padding:1rem 2rem 3rem}
    .stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stText"],.stApp [data-testid="stWidgetLabel"] p,.stApp [data-testid="stCaptionContainer"] p,.stApp .stCaption{color:var(--sg-text)}
    .stApp [data-testid="stCaptionContainer"] p,.stApp .stCaption{color:var(--sg-muted)!important;font-size:.8rem;opacity:1;line-height:1.45}
    .stApp h1,.stApp h2,.stApp h3{color:var(--sg-text);font-weight:700;letter-spacing:-.035em}
    .stApp h1{font-size:1.7rem}.stApp h2{font-size:1.2rem}.stApp h3{font-size:1rem}
    .sg-icon{width:21px;height:21px;flex:none;color:var(--sg-heading)}
    .sg-wordmark{display:flex;align-items:center;gap:9px;white-space:nowrap;font-size:1.12rem;font-weight:800;letter-spacing:-.045em;color:var(--sg-text)}
    .sg-wordmark .sg-icon{width:29px;height:29px}.sg-wordmark b{color:var(--sg-heading)}
    .st-key-sg_nav{background:var(--sg-card);border:1px solid var(--sg-border);border-radius:12px;padding:.65rem .8rem;box-shadow:0 3px 12px var(--sg-shadow)}
    .st-key-sg_nav [data-testid="stHorizontalBlock"]{align-items:center;gap:.45rem}
    .st-key-sg_nav [data-testid="stVerticalBlock"]{gap:.2rem}
    .st-key-sg_nav .stButton button{background:transparent!important;border:0!important;border-bottom:2px solid transparent!important;border-radius:0!important;min-height:40px;padding:.25rem .12rem;box-shadow:none!important;color:var(--sg-muted)!important}
    .st-key-sg_nav .stButton button p{color:inherit!important;font-size:.8rem;line-height:1.2;font-weight:600;white-space:normal}
    .st-key-sg_nav .stButton button[kind="primary"]{border-bottom-color:#39BDF8!important;color:var(--sg-heading)!important;background:transparent!important}
    .st-key-sg_nav .stButton button:hover{background:var(--sg-hover)!important;color:var(--sg-text)!important}
    .sg-status{display:flex;align-items:center;gap:6px;font-size:.68rem;letter-spacing:.05em;font-weight:700;color:var(--sg-text);white-space:nowrap}
    .sg-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--sg-good);flex:none}.sg-dot.off{background:var(--sg-bad)}
    .sg-section{font-size:.68rem;text-transform:uppercase;letter-spacing:.12em;font-weight:700;color:var(--sg-heading);margin:0 0 .2rem}
    .sg-title{font-size:1.65rem;line-height:1.25;font-weight:750;letter-spacing:-.045em;color:var(--sg-text);margin:0}
    .sg-sub,.sg-meta{font-size:.78rem;color:var(--sg-muted);line-height:1.5;overflow-wrap:anywhere}
    .sg-context{display:flex;align-items:center;flex-wrap:wrap;gap:.35rem 1.1rem;padding:.55rem .8rem;border:1px solid var(--sg-border);border-radius:12px;background:var(--sg-card);font-size:.75rem;color:var(--sg-text)}
    [class*="st-key-sg_panel"],[class*="st-key-sg_kpi"]{background:var(--sg-card);border:1px solid var(--sg-border);border-radius:12px;padding:.85rem 1rem;box-shadow:0 3px 12px var(--sg-shadow)}
    [class*="st-key-sg_panel"] [data-testid="stVerticalBlock"],[class*="st-key-sg_kpi"] [data-testid="stVerticalBlock"]{gap:.4rem}
    .sg-kpi-label{display:flex;align-items:center;gap:.55rem;color:var(--sg-text);font-size:.78rem;font-weight:600;white-space:normal}
    .sg-kpi-label .sg-icon{width:19px;height:19px}.sg-number{font-size:clamp(1.45rem,2.15vw,2.15rem);line-height:1.25;color:var(--sg-text);font-weight:750;letter-spacing:-.045em;font-variant-numeric:tabular-nums;white-space:nowrap}
    .sg-number small{font-size:.78rem;font-weight:500;color:var(--sg-muted);letter-spacing:0}
    .sg-trend{font-size:.72rem;color:var(--sg-muted);font-variant-numeric:tabular-nums;min-height:1.2rem}.sg-trend b{color:var(--sg-heading);font-weight:600}
    .stButton button,.stDownloadButton button{border-radius:8px;border:1px solid var(--sg-border);background:var(--sg-input);color:var(--sg-text)!important;min-height:37px;font-weight:600}
    .stButton button p,.stDownloadButton button p{color:inherit!important;font-size:.82rem;font-weight:600}
    .stButton button[kind="primary"]{background:#39BDF8;border-color:#39BDF8;color:#0B111B!important}
    .stButton button:hover,.stDownloadButton button:hover{border-color:#39BDF8;color:var(--sg-heading)!important}.stButton button[kind="primary"]:hover{color:#0B111B!important;background:#79D5FF}
    .stButton button:disabled{opacity:.55}.stButton button:focus-visible{outline:2px solid #39BDF8;outline-offset:2px}
    [data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:var(--sg-input)!important;border-color:var(--sg-border)!important;color:var(--sg-text)!important;border-radius:8px}
    [data-baseweb="select"] span,[data-baseweb="select"] input,[data-baseweb="input"] input,[data-baseweb="textarea"] textarea{color:var(--sg-text)!important;-webkit-text-fill-color:var(--sg-text);font-size:.82rem}
    [data-baseweb="select"] svg,[data-baseweb="input"] svg{color:var(--sg-text)!important}
    [data-baseweb="popover"],[data-baseweb="menu"],[role="listbox"],[role="option"],[data-baseweb="calendar"]{background:var(--sg-card)!important;color:var(--sg-text)!important}
    [role="option"]:hover,[aria-selected="true"][role="option"]{background:var(--sg-hover)!important}
    [data-testid="stExpander"] details{background:var(--sg-card);border:1px solid var(--sg-border);border-radius:12px}
    [data-testid="stExpander"] summary,[data-testid="stExpander"] summary p{color:var(--sg-text)!important}
    .sg-playback-progress{width:100%;height:8px;background:var(--sg-progress-track);border-radius:999px;position:relative;box-sizing:border-box}
    .sg-playback-progress-fill{height:8px;background:var(--sg-progress-fill);border-radius:999px;box-shadow:var(--sg-progress-glow);max-width:100%;box-sizing:border-box}
    .sg-playback-progress-fill[style="width:0.000000%"]{box-shadow:none}
    [data-testid="stPlotlyChart"]{border-radius:12px;overflow:hidden;background:var(--sg-card)}
    .sg-decision{padding:.8rem 1rem;border:1px solid var(--sg-border);border-left:3px solid var(--sg-tone);border-radius:12px;background:var(--sg-card);color:var(--sg-text)}
    .sg-decision strong{font-size:.9rem;color:var(--sg-tone)}.sg-decision p{font-size:.8rem;line-height:1.5;white-space:pre-line;margin:.3rem 0 0;color:var(--sg-text)}
    .sg-pill{display:inline-block;border:1px solid var(--pill);border-radius:999px;padding:2px 7px;color:var(--sg-text);font-size:.65rem;font-weight:700;white-space:nowrap;line-height:1.45}
    .sg-pill:before{content:'';display:inline-block;width:6px;height:6px;background:var(--pill);border-radius:50%;margin-right:5px;vertical-align:1px}
    .sg-cell{font-size:.75rem;color:var(--sg-text);overflow-wrap:anywhere;line-height:1.4;padding:.15rem 0}.sg-th{font-size:.63rem;text-transform:uppercase;letter-spacing:.07em;color:var(--sg-muted);font-weight:700}
    [class*="st-key-sg_row_"]{border-bottom:1px solid var(--sg-border);padding:.3rem .2rem;border-radius:7px;transition:background .12s}
    [class*="st-key-sg_row_"]:hover{background:var(--sg-hover)}
    [class*="st-key-sg_row_"] [data-testid="stHorizontalBlock"]{gap:.4rem;align-items:center}
    [class*="st-key-sg_row_"] .stButton button{padding:.15rem .25rem;min-height:29px;border-color:transparent;background:transparent;justify-content:flex-start;text-align:left}
    [class*="st-key-sg_row_"] .stButton button p{font-size:.73rem;line-height:1.25;white-space:normal}
    [class*="st-key-sg_row_"] .stButton button[kind="primary"]{background:var(--sg-hover);color:var(--sg-heading)!important;border-color:#39BDF8}
    .sg-health-bar{height:6px;background:var(--sg-border);border-radius:8px;overflow:hidden;margin:.55rem 0}.sg-health-bar span{display:block;height:100%;background:#39BDF8;border-radius:8px}
    .sg-kv{display:flex;justify-content:space-between;gap:.5rem;color:var(--sg-muted);font-size:.78rem;padding:.25rem 0;border-bottom:1px solid var(--sg-border)}.sg-kv b{color:var(--sg-text);font-weight:600;text-align:right;overflow-wrap:anywhere}
    @media(max-width:1050px){.block-container{padding:1rem}.st-key-sg_nav [data-testid="stHorizontalBlock"]{flex-wrap:wrap}.sg-wordmark{font-size:1rem}.sg-number{font-size:1.45rem}}
    """.replace('SCHEME',theme)+('''
    .stApp hr,[data-testid="stDivider"] hr{border:0!important;border-top:1px solid #2A3648!important;opacity:1!important}
    .stApp table,.stApp th,.stApp td,[data-testid="stDataFrame"],[data-testid="stTable"]{border-color:#2A3648!important}
    .stApp [data-testid="stExpander"] details,[data-testid="stVerticalBlockBorderWrapper"]{border-color:#2A3648!important}
    .sg-health-bar{background:#2A3648;height:8px;border-radius:999px;overflow:visible}
    .sg-health-bar span{height:8px;border-radius:999px;background:#39BDF8;box-shadow:0 0 5px rgba(57,189,248,.45),inset 0 0 0 1px rgba(255,255,255,.15)}
    .sg-health-bar span[style="width:0.0%"],.sg-health-bar span[style="width:0%"]{box-shadow:none}
    ''' if theme=='dark' else '')+'</style>')


def playback_progress(fraction):
    percent = max(0., min(1., float(fraction))) * 100
    html(f'<div class="sg-playback-progress" role="progressbar" aria-label="Replay progress" '
         f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent:.6f}">'
         f'<div class="sg-playback-progress-fill" style="width:{percent:.6f}%"></div></div>')


def section(text):
    html(f'<div class="sg-section">{h(text)}</div>')


def decision(title,detail,accent):
    html(f'<div class="sg-decision" style="--sg-tone:{accent}"><strong>{h(title)}</strong><p>{h(detail)}</p></div>')


def show_chart(fig,key,compact=False):
    st.plotly_chart(fig,use_container_width=True,key=key,theme=None,
                    config={'displaylogo':False,'displayModeBar':not compact,'scrollZoom':False})


def delta_text(rows,key,unit):
    if len(rows)<2: return 'Awaiting comparison'
    def val(row): return row.get('latency_ms') if key=='latency_ms' else row.get('original_values',{}).get(key)
    current,previous=val(rows[-1]),val(rows[-2])
    if current is None or previous is None: return 'Change unavailable'
    delta=float(current)-float(previous)
    arrow='↑' if delta>0 else '↓' if delta<0 else '—'
    return f'<b>{arrow} {delta:+.2f} {h(unit)}</b> vs prior reading'


def metric_cards(rows,theme):
    cols=st.columns(4,gap='small'); latest=rows[-1] if rows else None
    items=[(k,n,u) for k,(n,u,_) in SENSORS.items()]+[('latency_ms','Inference latency','ms')]
    for col,(key,label,unit) in zip(cols,items):
        value=(latest.get('latency_ms') if key=='latency_ms' else latest['original_values'].get(key)) if latest else None
        number='—' if value is None else f'{value:.1f}' if key=='latency_ms' else f'{value:.2f}'
        with col:
            with st.container(key='sg_kpi_'+key):
                html(f'<div class="sg-kpi-label">{icon(key)}{h(label)}</div><div class="sg-number">{number} <small>{h(unit)}</small></div><div class="sg-trend">{delta_text(rows,key,unit)}</div>')
                show_chart(sparkline(rows[-24:],key,theme),'spark_'+key,compact=True)


DEFAULT_URL=os.getenv('SKYGUARD_API_URL','http://127.0.0.1:8000').rstrip('/')
for k,v in {'api_url':DEFAULT_URL,'demo_id':None,'demo_active':False,'demo_position':0,'demo_total':0,
            'demo_scenario':'baseline','demo_source':'','demo_error':None,'auto_started':False,
            'page':'Live Monitor','station_target':'__demo__','light_mode':False,'chart_range':'Last 120 readings'}.items():
    if k not in st.session_state: st.session_state[k]=v
S=st.session_state


def api(method,path,**kwargs):
    try:
        response=requests.request(method,S.api_url.rstrip('/')+path,timeout=(3,8),**kwargs)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        detail=''
        if exc.response is not None:
            try: detail=str(exc.response.json().get('detail',''))
            except ValueError: pass
        raise RuntimeError(detail or str(exc)) from exc


def start(scenario):
    try:
        session=api('POST','/demo/start',json={'scenario':scenario})
    except RuntimeError as exc:
        S.demo_error=str(exc); return
    S.demo_id=session['station_id']; S.demo_active=True; S.demo_position=0
    S.demo_total=session['total']; S.demo_scenario=scenario; S.demo_source=session['source']; S.demo_error=None


def switch_api():
    S.demo_id=None; S.demo_active=False; S.auto_started=False; S.demo_error=None


def select_page(page):
    S.page=page


def select_station():
    S.station_target=S.station_picker


def navbar(online,stations):
    # A single native selectbox switches between isolated demo and actual live stations.
    options=['__demo__','__live__']+list(stations)
    if S.station_target not in options: options.append(S.station_target)
    def station_label(value):
        if value=='__demo__': return 'Demo replay'
        if value=='__live__': return 'Live station'
        return value
    with st.container(key='sg_nav'):
        brand,tabs,status,station,window=st.columns([1.32,3.7,.78,1.35,1.32],gap='small',vertical_alignment='center')
        with brand: html(f'<div class="sg-wordmark">{icon("shield")}<span>SkyGuard <b>AI</b></span></div>')
        with tabs:
            for col,page in zip(st.columns([1.1,.72,1.15,1.16],gap='small'),PAGES):
                col.button(page,key='nav_'+page.replace(' ','_'),type='primary' if S.page==page else 'secondary',
                           use_container_width=True,on_click=select_page,args=(page,))
        with status:
            html(f'<div class="sg-status"><span class="sg-dot {"" if online else "off"}"></span>{"ONLINE" if online else "OFFLINE"}</div>')
        with station:
            st.selectbox('Station',options,index=options.index(S.station_target),format_func=station_label,key='station_picker',on_change=select_station,label_visibility='collapsed',help='Select a live station or demo replay.')
        with window:
            st.selectbox('Chart range',['Last 120 readings','Last 6 hours','Last 24 hours','Last 72 hours'],key='chart_range',label_visibility='collapsed',help='Filter charts relative to the latest measurement timestamp.')
    with st.expander('Connection & appearance',expanded=False):
        a,b=st.columns([3,1]); a.text_input('FastAPI endpoint',key='api_url',on_change=switch_api)
        b.toggle('Light mode',key='light_mode',help='Switch between light and dark appearance.')
    target=S.station_target
    return ('Demo replay',None) if target=='__demo__' else ('Live station', (stations[0] if stations else None) if target=='__live__' else target)


def range_rows(rows):
    hours={'Last 6 hours':6,'Last 24 hours':24,'Last 72 hours':72}.get(S.chart_range)
    if hours is None or not rows: return rows
    latest=pd.Timestamp(rows[-1]['timestamp']); cutoff=latest-pd.Timedelta(hours=hours)
    return [r for r in rows if pd.Timestamp(r['timestamp'])>cutoff]


def select_alert(key):
    S.selected_alert=key


SEVERITY_COLORS={'critical':'#FF647C','high':'#F3A35C','medium':'#E7C75B','low':'#B6C5D8','none':'#B6C5D8'}


def pill(value):
    color=SEVERITY_COLORS.get(str(value).lower(),'#B6C5D8')
    return f'<span class="sg-pill" style="--pill:{color}">{h(value)}</span>'


def kv(label,value):
    html(f'<div class="sg-kv"><span>{h(label)}</span><b>{h(value)}</b></div>')


def alerts_page(alerts,theme,current_id):
    table=pd.DataFrame(alert_rows(alerts),columns=['Time','Station','Parameter','Fault Type','Severity','Confidence','Explanation','Corrected Value'])
    if table.empty: st.info('No sensor fault alerts for this station.'); return
    keys=[str(a.get('anomaly_id') or f"{a['station_id']}:{a['timestamp']}") for a in alerts]
    if S.get('selected_alert') not in keys: S.selected_alert=keys[0]
    left,right=st.columns([1.65,1],gap='medium')
    with left:
        with st.container(key='sg_panel_alerts'):
            section(f'Alert queue / {len(alerts)} cached alerts')
            widths=[1.5,1.05,.85,.65]
            for col,label in zip(st.columns(widths,gap='small'),['Time / Fault','Parameter','Severity','Confidence']):
                with col: html(f'<div class="sg-th">{label}</div>')
            for i,row in enumerate(table.to_dict('records')):
                with st.container(key=f'sg_row_{i}'):
                    a,b,c,d=st.columns(widths,gap='small',vertical_alignment='center')
                    stamp=str(row['Time']).replace('T',' ')
                    a.button(f"{row['Fault Type']} · {stamp}",key=f'open_alert_{keys[i]}',type='primary' if keys[i]==S.selected_alert else 'secondary',use_container_width=True,on_click=select_alert,args=(keys[i],))
                    with b: html(f'<div class="sg-cell">{h(row["Parameter"])}</div>')
                    with c: html(pill(row['Severity']))
                    with d: html(f'<div class="sg-cell">{row["Confidence"]:.1f}%</div>' if row['Confidence'] is not None else '<div class="sg-cell">—</div>')
            with st.expander('View all alerts as a table'):
                colors=UI_THEMES[theme]
                styled=table.style.set_properties(**{'background-color':colors['card'],'color':colors['text']})
                st.dataframe(styled,use_container_width=True,hide_index=True,column_config={'Confidence':st.column_config.NumberColumn(format='%.1f%%'),'Explanation':st.column_config.TextColumn(width='large'),'Corrected Value':st.column_config.TextColumn(width='medium')})
            st.download_button('Export displayed alerts',table.to_csv(index=False),'skyguard_alerts.csv','text/csv')
    with right:
        alert=alerts[keys.index(S.selected_alert)]; row=table.iloc[keys.index(S.selected_alert)]
        with st.container(key='sg_panel_investigation'):
            section('Investigation details')
            html(f'<div class="sg-title">{h(alert["fault_type"])}</div>{pill(alert["severity"])}<div class="sg-meta">{h(alert["timestamp"])}</div>')
            kv('Station',current_id); kv('Parameter',row['Parameter']); kv('Estimated confidence',f"{alert['confidence']:.1f}%")
            kv('Suggested correction',row['Corrected Value'])
            section('Feature contributions')
            show_chart(shap_chart(alert,theme),'alert_shap',compact=True)
            st.caption('Absolute SHAP shares; hover to see signed values. Cyan raises the score; neutral lowers it. Scope: '+str(alert.get('shap_scope') or 'Unavailable'))
            section('Model explanation')
            decision(alert['fault_type'],alert['explanation'],UI_THEMES[theme]['bad'])
            with st.expander('Original readings & attribution details'):
                st.json({'original':alert['original_values'],'suggested_correction':alert.get('corrected_value'),'top_features':alert.get('top_features',[])})


def health_page(health,current_id,theme):
    left,right=st.columns([1,1.65],gap='medium')
    with left:
        with st.container(key='sg_panel_health'):
            section('Overall station health'); show_chart(gauge(health.get('health_score'),theme),'health_gauge',compact=True)
            kv('Communication',health.get('communication_status','Unknown'))
    with right:
        with st.container(key='sg_panel_maintenance'):
            section('Maintenance outlook'); html(f'<div class="sg-title">{h(health["maintenance_prediction"])}</div>')
            age=health.get('days_since_calibration'); kv('Days since calibration','Unknown' if age is None else age)
            st.caption('Rule-based recommendation, not a trained failure forecast.')
            with st.expander('Record calibration date'):
                calibration=st.date_input('Last calibration date',value=None,key='calibration_date')
                if st.button('Save calibration date',disabled=calibration is None):
                    try: api('POST',f'/stations/{current_id}/calibration',json={'calibrated_on':calibration.isoformat()}); st.success('Calibration date recorded.')
                    except RuntimeError as exc: st.error(str(exc))
    section('Sensor condition')
    for col,(key,(name,unit,_)) in zip(st.columns(3,gap='small'),SENSORS.items()):
        sensor=health['sensor_health'][key]; score=sensor['health_score']; slope=sensor['residual_slope_per_day']
        with col:
            with st.container(key='sg_panel_sensor_'+key):
                html(f'<div class="sg-kpi-label">{icon(key)}{h(name)}</div><div class="sg-number">{"—" if score is None else f"{score:.1f}"} <small>/ 100</small></div>')
                if score is not None: html(f'<div class="sg-health-bar"><span style="width:{max(0,min(100,float(score)))}%"></span></div>')
                kv('Condition',sensor['status']); kv('Drift',sensor['drift_trend'])
                if slope is not None: kv('Residual slope',f'{slope:+.3f} {unit}/day')
    with st.container(key='sg_panel_drift'):
        section('Calibration drift / seasonal residuals')
        key=st.selectbox('Residual trend parameter',list(SENSORS),format_func=lambda k:SENSORS[k][0],key='drift_sensor')
        show_chart(drift_chart(health.get('residual_history',[]),key,theme),'drift_chart')
        st.caption('Residual = observed minus seasonal expectation. Gaps represent excluded or missing readings; no fabricated drift trend.')


@st.fragment(run_every='2s')
def workspace():
    theme='light' if S.light_mode else 'dark'; apply_theme(theme)
    try: ready=api('GET','/health'); online=True; error=None
    except RuntimeError as exc: ready={}; online=False; error=str(exc)
    try: stations=api('GET','/stations') if online else []
    except RuntimeError: stations=[]
    mode,station=navbar(online,stations); page=S.page
    subtitles={'Live Monitor':'Raw weather observations and model-generated decisions.',
               'Alerts':'Inspect sensor faults, feature attributions and suggested corrections.',
               'Station Health':'Sensor reliability, seasonal residual trends and calibration.',
               'Demo Controls':'Run isolated replay scenarios through the actual detector.'}
    html(f'<div class="sg-section">Operations / {h(page)}</div><div class="sg-title">{h(page)}</div><div class="sg-sub">{h(subtitles[page])}</div>')
    if not online:
        st.error('Backend unavailable. Start FastAPI and confirm its address.'); st.caption(error); return
    if mode=='Demo replay' and not S.auto_started:
        S.auto_started=True; start('baseline')
    if mode=='Demo replay':
        if S.demo_error: st.error(S.demo_error)
        if page=='Demo Controls':
            section('Scenario laboratory')
            for col,label,scenario in zip(st.columns(4,gap='small'),['Inject Spike','Inject Frozen Sensor','Play Heatwave','Reset'],['spike','frozen','heatwave','baseline']):
                with col:
                    with st.container(key='sg_panel_scenario_'+scenario):
                        html(icon(scenario))
                        if st.button(label,key='scenario_'+scenario,use_container_width=True,type='primary' if scenario=='heatwave' else 'secondary'): start(scenario)
            st.caption('Fault buttons replay annotated injected CSV windows, not prewritten predictions. The detector decides every outcome. Reset opens a fresh baseline session.')
        if S.demo_id is None:
            if st.button('Start demo',key='start_baseline'): start('baseline')
            if S.demo_id is None: return
        if S.demo_active:
            try:
                step=api('POST',f'/demo/{S.demo_id}/step')
                S.demo_position=step['position']; S.demo_total=step['total']; S.demo_active=not step['done']
            except RuntimeError as exc:
                S.demo_active=False; st.error(f'Replay stopped: {exc}')
        with st.container(key='sg_panel_playback'):
            a,b,c=st.columns([3,1,1],gap='small',vertical_alignment='center')
            with a: html(f'<div class="sg-kpi-label">{h(S.demo_scenario.replace("_"," ").title())} <span class="sg-meta">{S.demo_position}/{S.demo_total} readings</span></div>')
            if b.button('Pause' if S.demo_active else 'Resume',key='pause_resume',disabled=S.demo_position>=S.demo_total,use_container_width=True): S.demo_active=not S.demo_active
            if c.button('Restart',key='restart',use_container_width=True): start(S.demo_scenario)
            playback_progress(min(1.,S.demo_position/max(1,S.demo_total)))
        synthetic=('synthetic' in str(ready.get('model_source','')).lower() or 'synthetic' in S.demo_source.lower())
        if synthetic: st.caption('Synthetic demonstration fixture / model. Not verified historical observations.')
        elif S.demo_scenario=='heatwave': st.caption('Historical replay selected by annotation; event classification is determined by the model.')
        current_id=S.demo_id
    else:
        if page=='Demo Controls': st.info('Select Demo replay in the station selector to use the scenario controls.'); return
        if not station: st.info('No live station yet. Submit readings to POST /ingest, then select the station.'); return
        current_id=station
    try:
        rows=api('GET',f'/stations/{current_id}/readings',params={'limit':120})
        health=api('GET',f'/stations/{current_id}/health')
        alerts=api('GET','/alerts',params={'station_id':current_id})
    except RuntimeError as exc: st.error(str(exc)); return
    latest=rows[-1] if rows else None; visible=range_rows(rows)
    html(f'<div class="sg-context"><b>{h(current_id)}</b><span>{h(mode)}</span><span>Latest: {h(latest["timestamp"] if latest else "Awaiting readings")}</span><span>Sampling: {h(ready.get("sampling_interval_minutes",60))} min</span><span>Refresh: 2 sec</span><span>IST</span></div>')
    if page in ('Live Monitor','Demo Controls'):
        metric_cards(rows,theme)
        if latest:
            if latest['is_anomaly']: decision(f"{latest['fault_type']} · {latest['severity']} · {latest['confidence']:.1f}% estimated confidence",latest['explanation'],UI_THEMES[theme]['bad'])
            elif latest['fault_type']=='Genuine Event': decision('Genuine Event - Passed',latest['explanation'],UI_THEMES[theme]['good'])
            else: decision('Latest reading: normal','No actionable fault detected.',UI_THEMES[theme]['heading'])
        if not rows: st.info('Waiting for the first reading.')
        if page=='Live Monitor':
            section('Weather telemetry / '+S.chart_range)
            for key,(name,unit,_) in SENSORS.items():
                with st.container(key='sg_panel_live_'+key):
                    section(name+' / '+unit)
                    fig=reading_chart(visible,key,theme); fig.update_layout(uirevision=f'{current_id}:{key}:{S.chart_range}')
                    show_chart(fig,'live_'+key)
        else:
            with st.container(key='sg_panel_demo_chart'):
                section('Live scenario result')
                key='humidity_pct' if S.demo_scenario=='frozen' else 'temperature_c'
                if latest and isinstance(latest.get('parameter'),str) and latest['parameter'] in SENSORS: key=latest['parameter']
                fig=reading_chart(visible,key,theme); fig.update_layout(uirevision=f'{current_id}:{key}:{S.chart_range}')
                show_chart(fig,'demo_chart')
                st.caption(f'{sum(r["is_anomaly"] for r in visible)} flagged readings · {sum(r["fault_type"]=="Genuine Event" and not r["is_anomaly"] for r in visible)} accepted extreme readings in displayed window')
    elif page=='Alerts': alerts_page(alerts,theme,current_id)
    elif page=='Station Health': health_page(health,current_id,theme)
    st.caption('Corrections are estimates. Confidence is heuristic. Chart range applies to weather charts; alerts and health retain their backend history windows.')


workspace()
