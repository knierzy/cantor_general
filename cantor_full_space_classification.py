
# CANTOR DIAGRAM – RULE-BASED COMPOSITIONAL CLASSIFICATION
# This script implements the Pettijohn sandstone classification
# within the Cantor diagram framework, visualizing the four
# compositional parameters quartz (Q), feldspar (F), lithic
# fragments (L), and matrix (M) in a two-dimensional space.
#
# Classification domains are generated using predefined rules
# and visualized as a color-coded raster, allowing individual
# samples to be plotted and classified directly.
#
# The underlying logic can be adapted to visualize other
# four-component compositional systems with rule-based
# classification schemes across their compositional space.

import os
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

# Settings
M_ARENITE_MAX = 15.0
M_MUDROCK_MIN = 75.0
Q_QUARTZ_LIMIT = 95.0
Q_SUB_LIMIT = 75.0
Y_STEP = 0.5
SAMPLE_POINT_SIZE = 24
SAMPLE_CENTER_SIZE = 5
SAMPLE_POINT_OUTLINE = 2.2
QUARTZ_OUTLINE_COLOR = 'rgba(255,106,0,1.0)'
QUARTZ_OUTLINE_WIDTH = 2.8
QUARTZ_WACKE_OUTLINE_COLOR = 'rgba(208,0,128,1.0)'
QUARTZ_WACKE_OUTLINE_WIDTH = 2.8
AB_BOUNDARY_COLOR = 'rgba(55,55,55,0.75)'
AB_BOUNDARY_WIDTH = 0.95
OPEN_IN_BROWSER = True
EXPORT_HTML = True

ordered_classes = [
    'Quartz arenite', 'Subarkose', 'Sublitharenite',
    'Arkosic arenite', 'Lithic arenite', 'Quartz wacke',
    'Feldspathic wacke', 'Lithic wacke', 'Mudrock'
]
class_to_code = {name: i for i, name in enumerate(ordered_classes)}
class_colors = {
    'Quartz arenite': 'rgba(255,106,0,1.0)',
    'Subarkose': 'rgba(0,191,165,0.75)',
    'Sublitharenite': 'rgba(34,139,34,0.70)',
    'Arkosic arenite': 'rgba(220,190,0,0.30)',
    'Lithic arenite': 'rgba(139,69,19,0.38)',
    'Quartz wacke': 'rgba(208,0,128,1.0)',
    'Feldspathic wacke': 'rgba(25,135,210,0.43)',
    'Lithic wacke': 'rgba(235,145,145,0.45)',
    'Mudrock': 'rgba(105,105,105,0.30)',
}
example_sandstones = [
    {'name':'Sandstone 1','Q':84,'F':1,'L':2,'M':13,'expected_class':'Quartz arenite'},
    {'name':'Sandstone 2','Q':48,'F':32,'L':12,'M':8,'expected_class':'Arkosic arenite'},
]

# Generate AB slices (AB99–AB1).
rechtecke = []
x_start = 0
for AB in range(99, 0, -1):
    width = AB + 1
    rechtecke.append((x_start, width, f'AB{AB}'))
    x_start += width
TOTAL_WIDTH = x_start
assert TOTAL_WIDTH == 5049


def start_x_for_ab(ab_value):
    ab_value = int(ab_value)
    if not 1 <= ab_value <= 99:
        raise ValueError('AB must be between 1 and 99')
    return rechtecke[99 - ab_value][0]


def classify_pettijohn(Q, F, L, M):
    if M >= M_MUDROCK_MIN:
        return 'Mudrock'
    framework = Q + F + L
    if framework <= 0:
        return 'Mudrock'
    q = 100.0 * Q / framework
    if M < M_ARENITE_MAX:
        if q >= Q_QUARTZ_LIMIT:
            return 'Quartz arenite'
        if q >= Q_SUB_LIMIT:
            return 'Subarkose' if F >= L else 'Sublitharenite'
        return 'Arkosic arenite' if F >= L else 'Lithic arenite'
    if q >= Q_QUARTZ_LIMIT:
        return 'Quartz wacke'
    return 'Feldspathic wacke' if F >= L else 'Lithic wacke'


def cantor_position(Q, F, L, M):
    values = (Q, F, L, M)
    if not all(isinstance(v, (int, np.integer)) for v in values):
        raise ValueError('Integer compositions required')
    if any(v < 0 for v in values) or sum(values) != 100:
        raise ValueError('Four nonnegative percentages must sum to 100')
    AB = Q + F
    CD = M + L
    return start_x_for_ab(AB) + F, M, AB, CD

# Classification raster sampled at vertical cell centers.
y_values = np.arange(Y_STEP / 2, 100.0, Y_STEP)
N_Y = len(y_values)
z = np.full((N_Y, TOTAL_WIDTH), np.nan)
q_grid = np.full_like(z, np.nan)
f_grid = np.full_like(z, np.nan)
l_grid = np.full_like(z, np.nan)
m_grid = np.full_like(z, np.nan)
class_counts = {cls: 0 for cls in ordered_classes}

for i, (left, width, label) in enumerate(rechtecke):
    AB = 99 - i
    CD = 100 - AB
    for F in range(AB + 1):
        x = left + F
        Q = AB - F
        for iy, M in enumerate(y_values):
            if M >= CD:
                break
            L = CD - M
            cls = classify_pettijohn(Q, F, L, M)
            z[iy, x] = class_to_code[cls]
            q_grid[iy, x] = Q
            f_grid[iy, x] = F
            l_grid[iy, x] = L
            m_grid[iy, x] = M
            class_counts[cls] += 1

n_classes = len(ordered_classes)
colorscale = []
for i, cls in enumerate(ordered_classes):
    lo = i / n_classes
    hi = (i + 1) / n_classes
    colorscale.extend([(lo, class_colors[cls]), (hi, class_colors[cls])])

fig = go.Figure()
fig.add_trace(go.Heatmap(
    z=z, x=np.arange(TOTAL_WIDTH), y=y_values,
    zmin=-0.5, zmax=n_classes - 0.5,
    colorscale=colorscale, showscale=False,
    customdata=np.dstack((q_grid, f_grid, l_grid, m_grid)),
    hovertemplate=(
        '<b>Pettijohn composition</b><br>'
        'Q: %{customdata[0]:.1f}%<br>'
        'F: %{customdata[1]:.1f}%<br>'
        'L: %{customdata[2]:.1f}%<br>'
        'M: %{customdata[3]:.1f}%<extra></extra>'
    ), xgap=0, ygap=0
))

# Opaque quartz wacke overlay to avoid rendering artifacts.
quartz_wacke_mask = np.isfinite(z) & (z == class_to_code['Quartz wacke'])
quartz_wacke_overlay = np.where(quartz_wacke_mask, 1.0, np.nan)
fig.add_trace(go.Heatmap(
    z=quartz_wacke_overlay,
    x=np.arange(TOTAL_WIDTH),
    y=y_values,
    zmin=0, zmax=1,
    colorscale=[[0, 'rgb(208,0,128)'], [1, 'rgb(208,0,128)']],
    showscale=False,
    hoverinfo='skip',
    xgap=0, ygap=0,
    opacity=1.0,
    zsmooth=False,
))


# Outline exposed cell edges without changing classification.

def add_class_outline(class_name, outline_color, outline_width):
    class_mask = np.isfinite(z) & (z == class_to_code[class_name])
    edge_x, edge_y = [], []

    def add_edge(x0, y0, x1, y1):
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    for iy in range(N_Y):
        y_bottom = y_values[iy] - Y_STEP / 2
        y_top = y_bottom + Y_STEP
        for ix in np.flatnonzero(class_mask[iy]):
            xl, xr = ix - 0.5, ix + 0.5
            if ix == 0 or not class_mask[iy, ix - 1]:
                add_edge(xl, y_bottom, xl, y_top)
            if ix == TOTAL_WIDTH - 1 or not class_mask[iy, ix + 1]:
                add_edge(xr, y_bottom, xr, y_top)
            if iy == 0 or not class_mask[iy - 1, ix]:
                add_edge(xl, y_bottom, xr, y_bottom)
            if iy == N_Y - 1 or not class_mask[iy + 1, ix]:
                add_edge(xl, y_top, xr, y_top)

    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode='lines',
        line=dict(color=outline_color, width=outline_width),
        hoverinfo='skip', showlegend=False, connectgaps=False
    ))


add_class_outline('Quartz arenite', QUARTZ_OUTLINE_COLOR, QUARTZ_OUTLINE_WIDTH)
add_class_outline('Quartz wacke', QUARTZ_WACKE_OUTLINE_COLOR, QUARTZ_WACKE_OUTLINE_WIDTH)


# AB slice boundaries
for i, (left, width, label) in enumerate(rechtecke):
    AB = 99 - i
    CD = 100 - AB
    fig.add_shape(
        type='line', x0=left - 0.5, x1=left + width - 0.5,
        y0=CD, y1=CD,
        line=dict(color='rgba(65,65,65,0.40)', width=0.55),
        layer='above'
    )
    if i < len(rechtecke) - 1:
        fig.add_shape(
            type='line', x0=left + width - 0.5,
            x1=left + width - 0.5,
            y0=0, y1=CD + 1,
            line=dict(color=AB_BOUNDARY_COLOR,
                      width=AB_BOUNDARY_WIDTH, dash='dot'),
            layer='above'
        )

# Matrix classification boundaries
x_m15 = start_x_for_ab(85)
x_m75 = start_x_for_ab(25)
for x_start, y in [(x_m15, 15), (x_m75, 75)]:
    fig.add_shape(type='line', x0=x_start - 0.5,
                  x1=TOTAL_WIDTH - 0.5, y0=y, y1=y,
                  line=dict(color='black', width=3, dash='dash'),
                  layer='above')

for x, y, txt in [
    (x_m15 - 85, 17, '<b>15% Matrix</b><br>Arenite / Wacke'),
    (x_m75 - 85, 78, '<b>75% Matrix</b><br>Wacke / Mudrock')
]:
    fig.add_annotation(
        x=x, y=y, text=txt, showarrow=False,
        font=dict(size=20, color='black'),
        bgcolor='rgba(255,255,255,0.92)',
        bordercolor='rgba(0,0,0,0.60)', borderwidth=1,
        borderpad=4, xanchor='right', align='left'
    )

# Reference grid clipped around the inset.
inset_main_x0, inset_main_x1 = [-10 + 5070 * p for p in (0.35, 0.70)]
inset_main_y0, inset_main_y1 = 60, 94
for y_ref in range(5, 101, 5):
    segments = [(0, TOTAL_WIDTH)]
    if inset_main_y0 <= y_ref <= inset_main_y1:
        segments = [(0, inset_main_x0), (inset_main_x1, TOTAL_WIDTH)]
    for xa, xb in segments:
        fig.add_shape(type='line', x0=xa, x1=xb, y0=y_ref, y1=y_ref,
                      line=dict(color='rgba(0,0,0,0.25)', width=0.7, dash='dash'), layer='above')

reference_abs = list(range(99, 0, -1))
for ab in reference_abs:
    x_ref = start_x_for_ab(ab) + ab / 2
    segments = [(0, 100)]
    if inset_main_x0 <= x_ref <= inset_main_x1:
        segments = [(0, inset_main_y0), (inset_main_y1, 100)]
    for ya, yb in segments:
        fig.add_shape(type='line', x0=x_ref, x1=x_ref, y0=ya, y1=yb,
                      line=dict(color='rgba(0,0,0,0.24)', width=0.65, dash='dash'), layer='above')

# Axis labels and legend
x_labels = {
    50:'AB99', 440:'AB95', 915:'AB90', 1350:'AB85',
    1760:'AB80', 2162:'AB75', 2529:'AB70', 2872:'AB65',
    3189:'AB60', 3482:'AB55', 3749:'AB50', 3992:'AB45',
    4209:'AB40', 4402:'AB35', 4569:'AB30', 4712:'AB25',
    4850:'AB20'
}
ticktext = [
    f'{ab}<br>CD{str(100-int(ab[2:])).zfill(2)}'
    for ab in x_labels.values()
]
legend_text = (
    "<span style='font-size:32px; font-weight:bold;'>"
    'Pettijohn sandstone classes</span><br><br>'
)
for cls in ordered_classes:
    legend_text += (
        f"<span style='color:{class_colors[cls]};font-size:48px;'>■</span> "
        f"<span style='font-size:23px;font-weight:600;'>{cls}</span>"
        "<br><span style='font-size:7px;'>&nbsp;</span><br>"
    )
legend_text += (
    "<br><span style='font-size:20px;'>"
    '<b>A = </b> Quartz&nbsp;&nbsp;&nbsp;<b>B = </b> Feldspar<br>'
    '<b>C = </b> Matrix&nbsp;&nbsp;&nbsp;<b>D = </b> Lithic fragments'
    '</span>'
)
fig.add_annotation(
    x=0.012, y=0.985, xref='paper', yref='paper',
    text=legend_text, showarrow=False,
    font=dict(size=20, color='black'),
    bgcolor='rgba(255,255,255,0.95)',
    bordercolor='black', borderwidth=2,
    xanchor='left', yanchor='top', align='left'
)

# Example compositions
example_box_positions = {
    'Sandstone 1': {'ax': 130, 'ay': -250},
    'Sandstone 2': {'ax': 0, 'ay': -290}
}
for sample in example_sandstones:
    Q, F, L, M = (sample[k] for k in ('Q', 'F', 'L', 'M'))
    cls = classify_pettijohn(Q, F, L, M)
    if cls != sample['expected_class']:
        raise ValueError(f"Incorrect class for {sample['name']}: {cls}")
    x, y, AB, CD = cantor_position(Q, F, L, M)
    color = class_colors[cls]
    fig.add_trace(go.Scatter(
        x=[x], y=[y], mode='markers',
        marker=dict(size=SAMPLE_POINT_SIZE, color=color,
                    symbol='circle', line=dict(
                        color='black', width=SAMPLE_POINT_OUTLINE)),
        customdata=[[Q,F,L,M]],
        hovertemplate=(
            f"<b>{sample['name']}</b><br><b>{cls}</b><br><br>"
            'Quartz: %{customdata[0]:.0f}%<br>'
            'Feldspar: %{customdata[1]:.0f}%<br>'
            'Lithic fragments: %{customdata[2]:.0f}%<br>'
            'Matrix: %{customdata[3]:.0f}%<extra></extra>'
        ), showlegend=False, cliponaxis=False
    ))
    fig.add_trace(go.Scatter(
        x=[x], y=[y], mode='markers',
        marker=dict(size=SAMPLE_CENTER_SIZE, color='black'),
        hoverinfo='skip', showlegend=False, cliponaxis=False
    ))
    composition_text = (
        f"<b>{sample['name']}</b><br><b>{cls}</b><br><br>"
        f'Quartz (Q): {Q}%<br>'
        f'Feldspar (F): {F}%<br>'
        f'Lithic fragments (L): {L}%<br>'
        f'Matrix (M): {M}%'
    )
# Figure layout
fig.update_layout(
    title=dict(
        text='<b>Pettijohn Q–F–L–M sandstone classification - Cantor diagram</b>',
        x=0.5, xanchor='center',
        font=dict(size=30, color='rgb(35,55,85)')
    ),
    plot_bgcolor='white', paper_bgcolor='white',
    xaxis=dict(
        title=dict(text='Quartz + Feldspar /// Matrix + Lithic Fragments (%)',
                   font=dict(size=30, color='black', family='Arial Black')),
        range=[-10, 5060], tickvals=list(x_labels.keys()),
        ticktext=ticktext, tickangle=0,
        tickfont=dict(size=19, color='black'),
        showgrid=False, zeroline=False
    ),
    yaxis=dict(
        title=dict(text='Matrix (%) /// Lithic fragments (%) = height rectangle − Matrix (%)',
                   font=dict(size=28, color='black', family='Arial Black')),
        range=[0, 100], tickmode='array',
        tickvals=list(range(0, 101, 5)),
        tickfont=dict(size=20, color='black'),
        showgrid=False, zeroline=False
    ),
    autosize=False, width=2260, height=1210,
    margin=dict(l=90, r=40, t=85, b=90),
    hoverlabel=dict(font_size=18, font_family='Arial'),
    showlegend=False
)

# Zoom inset (AB86–AB75)
ZOOM_AB_MAX, ZOOM_AB_MIN = 86, 75
ZOOM_Y_MIN = 2
ZOOM_Y_MAX = 20
INSET_X_DOMAIN = [0.35, 0.70]
INSET_Y_DOMAIN = [0.60, 0.94]
left = start_x_for_ab(ZOOM_AB_MAX)
right = start_x_for_ab(ZOOM_AB_MIN - 1)
x0, x1 = left - 0.5, right - 0.5
# Blend inset colors against white for an opaque background.
rows = (y_values >= ZOOM_Y_MIN) & (y_values < ZOOM_Y_MAX)
inset_z = z[rows, left:right].copy()
inset_z[~np.isfinite(inset_z)] = n_classes
inset_colors = []
for i, cls in enumerate(ordered_classes):
    r, g, b, alpha = map(float, class_colors[cls][5:-1].split(','))
    rgb = [round(v * alpha + 255 * (1-alpha)) for v in (r,g,b)]
    inset_colors.append(f'rgb({rgb[0]},{rgb[1]},{rgb[2]})')
inset_colors.append('rgb(255,255,255)')
inset_scale = []
for i, color in enumerate(inset_colors):
    inset_scale.extend([(i/(n_classes+1), color), ((i+1)/(n_classes+1), color)])
fig.add_trace(go.Heatmap(z=inset_z, x=np.arange(left,right),
    y=y_values[rows], xaxis='x2', yaxis='y2', zmin=-0.5,
    zmax=n_classes+0.5, colorscale=inset_scale, showscale=False,
    zsmooth=False, customdata=np.dstack((q_grid[rows,left:right],f_grid[rows,left:right],l_grid[rows,left:right],m_grid[rows,left:right])),
    hovertemplate='Q: %{customdata[0]:.1f}%<br>F: %{customdata[1]:.1f}%<br>L: %{customdata[2]:.1f}%<br>M: %{customdata[3]:.1f}%<extra></extra>'))
fig.add_trace(go.Heatmap(z=quartz_wacke_overlay[rows,left:right], x=np.arange(left,right),
    y=y_values[rows], xaxis='x2', yaxis='y2', zmin=0,zmax=1,
    colorscale=[[0,'rgb(208,0,128)'],[1,'rgb(208,0,128)']],
    showscale=False, hoverinfo='skip', zsmooth=False))
for trace in list(fig.data):
    if trace.type == 'scatter' and trace.mode == 'lines' and trace.xaxis in (None,'x'):
        fig.add_trace(go.Scatter(x=trace.x,y=trace.y,mode='lines',line=trace.line,
            xaxis='x2',yaxis='y2',hoverinfo='skip',showlegend=False))
for ab in range(ZOOM_AB_MAX, ZOOM_AB_MIN-1,-1):
    l = start_x_for_ab(ab)-0.5
    r = l+ab+1
    fig.add_shape(type='line',xref='x2',yref='y2',x0=l,x1=l,y0=0,y1=100-ab,
        line=dict(color=AB_BOUNDARY_COLOR,width=1,dash='dot'))
    fig.add_shape(type='line',xref='x2',yref='y2',x0=l,x1=r,y0=100-ab,y1=100-ab,
        line=dict(color=AB_BOUNDARY_COLOR,width=1))
for ab in range(ZOOM_AB_MAX, ZOOM_AB_MIN - 1, -1):
    xc = start_x_for_ab(ab) + ab / 2
    fig.add_shape(type='line', xref='x2', yref='y2', x0=xc, x1=xc,
                  y0=ZOOM_Y_MIN, y1=ZOOM_Y_MAX,
                  line=dict(color='rgba(0,0,0,0.40)', width=1.7, dash='dash'), layer='above')
for yy in (5, 10, 20):
    fig.add_shape(type='line', xref='x2', yref='y2', x0=x0, x1=x1,
                  y0=yy, y1=yy,
                  line=dict(color='rgba(0,0,0,0.40)', width=1.7, dash='dash'), layer='above')
fig.add_shape(type='line',xref='x2',yref='y2',x0=x0,x1=x1,y0=15,y1=15,
    line=dict(color='black',width=2,dash='dash'))
for i,sample in enumerate(example_sandstones):
    Q,F,L,M = (sample[k] for k in ('Q','F','L','M'))
    x,y,ab,cd = cantor_position(Q,F,L,M)
    cls = classify_pettijohn(Q,F,L,M)
    assert ZOOM_AB_MIN <= ab <= ZOOM_AB_MAX and ZOOM_Y_MIN <= y <= ZOOM_Y_MAX
    color = class_colors[cls]
    fig.add_trace(go.Scatter(x=[x],y=[y],xaxis='x2',yaxis='y2',mode='markers',
        marker=dict(size=28,color=color,line=dict(color='black',width=2.4)),
        showlegend=False,hovertemplate=f'{cls}<br>Q={Q}, F={F}, L={L}, M={M}<extra></extra>'))
    fig.add_trace(go.Scatter(x=[x],y=[y],xaxis='x2',yaxis='y2',mode='markers',
        marker=dict(size=6,color='black'),showlegend=False,hoverinfo='skip'))
    fig.add_annotation(x=x,y=y,xref='x2',yref='y2',text=f'<b>{cls}</b><br>Q {Q}% | F {F}%<br>L {L}% | M {M}%',
        showarrow=True,arrowhead=0,arrowwidth=1.5,standoff=15,
        ax=120 if i==0 else 130,ay=-55 if i==0 else 55,
        bgcolor='white',bordercolor=color,borderwidth=2,borderpad=5,font=dict(size=21),align='left')
fig.update_layout(xaxis2=dict(domain=INSET_X_DOMAIN,anchor='y2',range=[x0,x1],
    tickvals=[start_x_for_ab(ab)+ab/2 for ab in range(ZOOM_AB_MAX, ZOOM_AB_MIN-1,-1)],
    ticktext=[f'AB{ab}' for ab in range(ZOOM_AB_MAX, ZOOM_AB_MIN-1,-1)],tickfont=dict(size=19),
    showgrid=False,zeroline=False,showline=True,mirror=True,linecolor='black',linewidth=3),
    yaxis2=dict(domain=INSET_Y_DOMAIN,anchor='x2',range=[ZOOM_Y_MIN,ZOOM_Y_MAX],dtick=5,
    title=dict(text='Matrix (%)',font=dict(size=16)),tickfont=dict(size=14),
    showgrid=False,zeroline=False,showline=True,mirror=True,linecolor='black',linewidth=3))
fig.add_shape(type='rect',xref='x',yref='y',x0=x0,x1=x1,y0=ZOOM_Y_MIN,y1=ZOOM_Y_MAX,
    line=dict(color='black',width=3.5))
# Connect the overview region to the inset.
for xx,px in [(x0,INSET_X_DOMAIN[0]),(x1,INSET_X_DOMAIN[1])]:
    fig.add_shape(type='line',xref='paper',yref='paper',x0=(xx+10)/5070,
        y0=ZOOM_Y_MAX/100,x1=px,y1=INSET_Y_DOMAIN[0],
        line=dict(color='black',width=1.2,dash='dot'),layer='below')

print('\n=== Pettijohn class raster counts ===')
for cls in ordered_classes:
    print(f'{cls:22s}: {class_counts[cls]:8d}')
print('\nClassification: M < 15 arenite; 15 <= M < 75 wacke; M >= 75 mudrock')
print('Exact matrix boundaries: y=15 and y=75')
print('Vertical raster resolution:', Y_STEP)
for sample in example_sandstones:
    x, y, AB, CD = cantor_position(*(sample[k] for k in ('Q','F','L','M')))
    print(f"{sample['name']}: {sample['expected_class']}, AB={AB}, CD={CD}, x={x}, y={y}")

# Export and display
base_dir = os.path.dirname(os.path.abspath(__file__))
export_dir = os.path.join(base_dir, 'exports')
os.makedirs(export_dir, exist_ok=True)
html_output = os.path.join(export_dir, 'cantor_pettijohn_zoom_AB86_AB75_v3.html')
if EXPORT_HTML:
    fig.write_html(html_output, include_plotlyjs='cdn', full_html=True)
    print('\nHTML saved to:', html_output)
if OPEN_IN_BROWSER:
    pio.renderers.default = 'browser'
    fig.show(renderer='browser')
else:
    fig.show()

