"""SkyGuard monitoring figures. All series are derived from API responses."""
import math
import plotly.graph_objects as go

CYAN, RED, GREEN = '#39BDF8', '#FF647C', '#37D8A0'
SENSORS = {
    'temperature_c': ('Temperature', '°C', CYAN),
    'pressure_hpa': ('Atmospheric pressure', 'hPa', CYAN),
    'humidity_pct': ('Relative humidity', '%', CYAN),
}
PALETTES = {
    'dark': dict(bg='#141E2B', text='#FFFFFF', muted='#B6C5D8', grid='#2A3648',
                 border='#2A3648', cyan=CYAN, fault_text=RED, event_text=GREEN,
                 correction='#E6EDF5', fill='rgba(57,189,248,0.13)'),
    'light': dict(bg='#FFFFFF', text='#142235', muted='#46586D', grid='#DCE5EF',
                  border='#C7D3E1', cyan='#0879AD', fault_text='#B42340', event_text='#087A55',
                  correction='#46586D', fill='rgba(57,189,248,0.16)'),
}
DARK_SENSOR_COLORS = {'temperature_c': '#39BDF8', 'pressure_hpa': '#A5A9FF',
                      'humidity_pct': '#37D8A0'}
FEATURE_NAMES = {'temperature_c':'Temperature','pressure_hpa':'Pressure','humidity_pct':'Humidity',
                 'hour_of_day':'Hour of day','residual_temp':'Temperature residual',
                 'residual_pressure':'Pressure residual','residual_humidity':'Humidity residual',
                 'communication_timeout':'Communication timeout'}


def palette(theme='dark'):
    return PALETTES.get(theme, PALETTES['dark'])


def sensor_color(key, theme='dark'):
    if theme == 'dark':
        return DARK_SENSOR_COLORS.get(key, CYAN)
    return palette(theme)['cyan']


def sensor_fill(key, theme='dark'):
    if theme != 'dark':
        return palette(theme)['fill']
    color = sensor_color(key, theme).lstrip('#')
    r, g, b = (int(color[i:i+2], 16) for i in (0, 2, 4))
    return f'rgba({r},{g},{b},0.13)'


def style(fig, height=290, theme='dark'):
    p = palette(theme)
    axis = dict(gridcolor=p['grid'], zeroline=False, showline=False,
                tickfont=dict(color=p['muted'], size=11), automargin=True,
                title_font=dict(color=p['muted'],size=12))
    if theme == 'dark':
        axis.update(showgrid=True, gridwidth=1, showline=True,
                    linecolor=p['border'], linewidth=1)
    fig.update_layout(template='plotly_white' if theme=='light' else 'plotly_dark',
        paper_bgcolor=p['bg'], plot_bgcolor=p['bg'],
        font=dict(family='Inter, system-ui, Arial, sans-serif', color=p['text'], size=12),
        margin=dict(l=48,r=22,t=43,b=36), height=height, hovermode='closest',
        hoverlabel=dict(bgcolor=p['bg'],bordercolor=p['border'],font=dict(color=p['text'],size=12)),
        legend=dict(orientation='h',yanchor='bottom',y=1.03,x=0,font=dict(color=p['muted'],size=11)),
        xaxis=axis, yaxis=axis)
    return fig


def affected(row, key):
    parameter = row.get('parameter')
    if isinstance(parameter, list):
        return key in parameter or 'ALL' in parameter
    if isinstance(parameter, str):
        return parameter in ('ALL','all') or key in parameter.split(';')
    return key in (row.get('corrected_value') or {}) or row.get('is_anomaly',False)


def finite_values(values):
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def reading_chart(rows,key,theme='dark'):
    name,unit,_=SENSORS[key]; p=palette(theme)
    times=[r['timestamp'] for r in rows]
    values=[r['original_values'].get(key) for r in rows]
    fig=go.Figure(go.Scatter(x=times,y=values,name='Raw reading',mode='lines+markers',
        line=dict(color=sensor_color(key,theme),width=3.5 if theme=='dark' else 3),marker=dict(size=4,color=sensor_color(key,theme)),
        fill='tozeroy',fillcolor=sensor_fill(key,theme),connectgaps=False,
        hovertemplate='%{x}<br>'+name+': %{y:.3f} '+unit+'<extra>Raw reading</extra>'))
    faults=[r for r in rows if r['is_anomaly'] and affected(r,key)]
    observed=[r for r in faults if r['original_values'].get(key) is not None]
    if observed:
        fig.add_trace(go.Scatter(x=[r['timestamp'] for r in observed],y=[r['original_values'][key] for r in observed],
            mode='markers+text',name='Sensor fault',marker=dict(color=RED,size=15,symbol='x',line=dict(color=p['bg'],width=1)),
            text=[r['fault_type'] for r in observed],textposition='top center',
            textfont=dict(color=p['fault_text'],size=12,weight='bold'),cliponaxis=False,
            customdata=[r['explanation'] for r in observed],
            hovertemplate='%{x}<br>%{text}: %{y:.3f} '+unit+'<br>%{customdata}<extra></extra>'))
    missing=[r for r in faults if r['original_values'].get(key) is None]
    for r in missing:
        fig.add_vline(x=r['timestamp'],line_color=RED,line_dash='dot',line_width=2)
        fig.add_annotation(x=r['timestamp'],y=1,yref='paper',text='Dropout',showarrow=False,
                           yshift=7,font=dict(color=p['fault_text'],size=11))
    estimates=[r for r in faults if (r.get('corrected_value') or {}).get(key) is not None]
    if estimates:
        fig.add_trace(go.Scatter(x=[r['timestamp'] for r in estimates],y=[r['corrected_value'][key] for r in estimates],
            mode='markers',name='Suggested correction',marker=dict(color=p['correction'],symbol='diamond-open',size=11,line=dict(width=2)),
            hovertemplate='%{x}<br>Estimated correction: %{y:.3f} '+unit+'<extra></extra>'))
    passed=[r for r in rows if not r['is_anomaly'] and r['fault_type']=='Genuine Event' and r['original_values'].get(key) is not None]
    if passed:
        fig.add_trace(go.Scatter(x=[r['timestamp'] for r in passed],y=[r['original_values'][key] for r in passed],
            mode='markers+text',name='Genuine Event - Passed',marker=dict(color=GREEN,size=10,symbol='circle',line=dict(color=p['bg'],width=1)),
            text=['Genuine Event - Passed']+['']*(len(passed)-1),textposition='top center',
            textfont=dict(color=p['event_text'],size=12,weight='bold'),cliponaxis=False,
            hovertemplate='%{x}<br>Genuine Event - Passed<br>%{y:.3f} '+unit+'<extra></extra>'))
    style(fig,theme=theme)
    # Explicit range prevents the area fill from pulling pressure down to zero.
    visible=finite_values(values+[r['corrected_value'][key] for r in estimates])
    if visible:
        low,high=min(visible),max(visible)
        pad=max((high-low)*.18, .25 if key!='humidity_pct' else 1.)
        fig.update_yaxes(range=[low-pad,high+pad])
    fig.update_layout(yaxis_title=unit,xaxis_title=None,uirevision=key)
    return fig


def sparkline(rows, key, theme='dark', height=58):
    p=palette(theme)
    values=[r.get('latency_ms') if key=='latency_ms' else r.get('original_values',{}).get(key) for r in rows]
    unit='ms' if key=='latency_ms' else SENSORS[key][1]
    fig=go.Figure(go.Scatter(x=[r['timestamp'] for r in rows],y=values,mode='lines',
        line=dict(color=sensor_color(key,theme),width=2.8 if theme=='dark' else 2),fill='tozeroy',fillcolor=sensor_fill(key,theme),connectgaps=False,
        hovertemplate='%{x}<br>%{y:.3f} '+unit+'<extra></extra>'))
    style(fig,height,theme)
    fig.update_layout(margin=dict(l=0,r=0,t=4,b=3),showlegend=False)
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    valid=finite_values(values)
    if valid:
        lo,hi=min(valid),max(valid); pad=max((hi-lo)*.15,.05)
        fig.update_yaxes(range=[lo-pad,hi+pad])
    return fig


def gauge(score,theme='dark'):
    p=palette(theme); fig=go.Figure()
    if score is not None:
        score=max(0.,min(100.,float(score)))
        fig.add_trace(go.Pie(values=[score,100-score],labels=['Health score','Remaining'],hole=.82,
            sort=False,direction='clockwise',rotation=0,textinfo='none',hoverinfo='skip',
            marker=dict(colors=[p['cyan'],p['grid']],line=dict(width=0)),showlegend=False))
        fig.add_annotation(x=.5,y=.53,text=f'<b>{score:.0f}</b>',showarrow=False,font=dict(size=48,color=p['text']))
        fig.add_annotation(x=.5,y=.34,text='/ 100',showarrow=False,font=dict(size=13,color=p['muted']))
    else:
        fig.add_annotation(x=.5,y=.5,text='Awaiting readings',showarrow=False,font=dict(size=14,color=p['muted']))
    style(fig,228,theme); fig.update_layout(margin=dict(l=10,r=10,t=10,b=10),showlegend=False)
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return fig


def drift_chart(rows,key,theme='dark'):
    _,unit,_=SENSORS[key]; p=palette(theme)
    fig=go.Figure(go.Scatter(x=[r['timestamp'] for r in rows],y=[r.get(key) for r in rows],mode='lines+markers',
        name='Seasonal residual',line=dict(color=sensor_color(key,theme),width=3.2 if theme=='dark' else 2.7),marker=dict(size=4,color=sensor_color(key,theme)),
        fill='tozeroy',fillcolor=sensor_fill(key,theme),connectgaps=False,
        hovertemplate='%{x}<br>Residual: %{y:.3f} '+unit+'<extra></extra>'))
    fig.add_hline(y=0,line_dash='dash',line_color=p['muted'],line_width=1)
    style(fig,245,theme); fig.update_layout(yaxis_title=f'Residual ({unit})',showlegend=False)
    return fig


def shap_chart(alert,theme='dark'):
    """Signed SHAP values from the backend, not inferred feature importance."""
    p=palette(theme); vals=alert.get('shap_values') or {}
    pairs=sorted(((str(k),float(v)) for k,v in vals.items() if v is not None and math.isfinite(float(v))),key=lambda x:abs(x[1]),reverse=True)
    fig=go.Figure()
    if pairs:
        total=sum(abs(v) for _,v in pairs)
        pairs=pairs[:7][::-1]
        labels=[FEATURE_NAMES.get(k,k.replace('_',' ').capitalize()) for k,_ in pairs]
        shares=[abs(v)/total*100 if total else 0 for _,v in pairs]
        fig.add_trace(go.Bar(x=shares,y=labels,orientation='h',marker=dict(color=[p['cyan'] if v>=0 else p['muted'] for _,v in pairs]),
            text=[f'{v:.1f}%' for v in shares],textposition='outside',cliponaxis=False,
            customdata=[v for _,v in pairs],hovertemplate='%{y}<br>Absolute share: %{x:.2f}%<br>Signed SHAP: %{customdata:+.4f}<extra></extra>'))
    else:
        fig.add_annotation(x=.5,y=.5,text='No SHAP values returned',showarrow=False,font=dict(color=p['muted']))
    style(fig,max(140,65+len(pairs)*26),theme)
    fig.update_layout(margin=dict(l=5,r=37,t=8,b=25),showlegend=False)
    fig.update_xaxes(range=[0,112],ticksuffix='%',showgrid=True,visible=bool(pairs))
    fig.update_yaxes(showgrid=False,visible=bool(pairs),tickfont=dict(size=10,color=p['text']))
    return fig


def alert_rows(alerts):
    result=[]
    for a in alerts:
        p=a.get('parameter'); p=p if isinstance(p,list) else ([p] if p else [])
        correction=a.get('corrected_value') or {}
        result.append({'Time':a['timestamp'],'Station':a['station_id'],
            'Parameter':', '.join(SENSORS.get(x,(x,))[0] for x in p) or 'Uncertain',
            'Fault Type':a['fault_type'],'Severity':a['severity'],'Confidence':a['confidence'],
            'Explanation':a['explanation'],'Corrected Value':'; '.join(f'{SENSORS.get(k,(k,""))[0]}: {v:.2f} {SENSORS.get(k,(k,""))[1]}' for k,v in correction.items()) or '—'})
    return result
