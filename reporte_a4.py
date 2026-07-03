"""
Reporte Estático A4 — Migración del Dashboard Entrega 3
Genera un PDF/PNG con los 7 gráficos del dashboard en formato A4 (fondo blanco).
Uso: python reporte_a4.py
"""

import pandas as pd, numpy as np, os, requests, json
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import Normalize
from matplotlib import cm

# ═══════════════════════════════════════════
# CONFIGURACIÓN GLOBAL
# ═══════════════════════════════════════════
REGION_SEL = "Nacional"
ZONA_SEL   = "Todo"          # "Todo", "Urbano" o "Rural"

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.weight': 'bold',
    'font.sans-serif': ['Inter','Segoe UI','Helvetica','Arial'],
    'font.size': 8,
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'axes.edgecolor': '#CBD5E1',
    'axes.labelcolor': '#000000',
    'xtick.color': '#000000',
    'ytick.color': '#000000',
    'axes.grid': False,
    'grid.color': '#E2E8F0',
    'grid.linewidth': 0.5,
    'axes.titlesize': 9,
    'axes.titleweight': 'bold',
    'axes.labelweight': 'bold',
    'axes.labelsize': 7,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
})

CH, CM = '#4FC3F7', '#E8537A'

RAMA = {1:'Agricultura',2:'Minería',3:'Manufactura',4:'Electricidad/Agua',5:'Agua/Residuos',
        6:'Construcción',7:'Comercio',8:'Transporte',9:'Alojamiento',10:'Información',
        11:'Finanzas',12:'Inmobiliario',13:'Profesional/\nCientífico',14:'Serv. Administrativos',
        15:'Adm. Pública',16:'Educación',17:'Salud'}
OFICIO = {1:'Directivos',2:'Profesionales',3:'Técnicos',4:'Administrativos',
          5:'Servicios/\nVentas',6:'Agropecuario',7:'Oficios/\nArtesanía',
          8:'Operadores\nde maquinaria',9:'Ocupaciones\nElementales'}
EDU_ORDER = ['Sin\neducación','Básica\nIncompleta','Básica\nCompleta','Media\nIncompleta','Media\nCompleta','Superior\nIncompleta','Superior\nCompleta']

def wavg(df, val, w="expr"):
    d = df.dropna(subset=[val, w])
    if d.empty: return np.nan
    return np.average(d[val], weights=d[w])

def make_bars_rounded(ax, height):
    import matplotlib.path as mpath
    import matplotlib.patches as mpatches
    import matplotlib.patches as patches
    
    trans = ax.transData
    inv_trans = trans.inverted()
    
    for patch in list(ax.patches):
        if isinstance(patch, patches.Rectangle) and not isinstance(patch, mpatches.PathPatch):
            if np.isclose(patch.get_height(), height):
                x, y = patch.get_xy()
                w = patch.get_width()
                h = patch.get_height()
                color = patch.get_facecolor()
                edgecolor = patch.get_edgecolor()
                linewidth = patch.get_linewidth()
                
                # Calcular r_x y r_y en coordenadas de datos basados en transData
                p0 = trans.transform((x, y))
                p1 = trans.transform((x, y + h))
                dy_pixels = abs(p1[1] - p0[1])
                
                # El radio en pixeles debe ser la mitad de la altura de la barra para ser semicircular
                r_pixels = dy_pixels * 0.5
                r_y = h * 0.5
                
                # Evitar desbordamiento en barras extremadamente cortas
                x_end_pix = trans.transform((x + w, y))[0]
                w_pixels = abs(x_end_pix - trans.transform((x, y))[0])
                if r_pixels > w_pixels * 0.5:
                    r_pixels = w_pixels * 0.5
                    r_y = h * (r_pixels / dy_pixels)
                    
                if w >= 0:
                    x_rounded_pix = x_end_pix - r_pixels
                else:
                    x_rounded_pix = x_end_pix + r_pixels
                    
                x_rounded_data = inv_trans.transform((x_rounded_pix, p0[1]))[0]
                r_x = abs((x + w) - x_rounded_data)
                
                patch.remove()
                
                if w >= 0:
                    verts = [
                        (x, y),
                        (x + w - r_x, y),
                        (x + w, y),
                        (x + w, y + r_y),
                        (x + w, y + h - r_y),
                        (x + w, y + h),
                        (x + w - r_x, y + h),
                        (x, y + h),
                        (x, y)
                    ]
                else:
                    verts = [
                        (x, y),
                        (x + w + r_x, y),
                        (x + w, y),
                        (x + w, y + r_y),
                        (x + w, y + h - r_y),
                        (x + w, y + h),
                        (x + w + r_x, y + h),
                        (x, y + h),
                        (x, y)
                    ]
                codes = [
                    mpath.Path.MOVETO,
                    mpath.Path.LINETO,
                    mpath.Path.CURVE3,
                    mpath.Path.CURVE3,
                    mpath.Path.LINETO,
                    mpath.Path.CURVE3,
                    mpath.Path.CURVE3,
                    mpath.Path.LINETO,
                    mpath.Path.CLOSEPOLY
                ]
                path = mpath.Path(verts, codes)
                box = mpatches.PathPatch(path, facecolor=color, edgecolor=edgecolor, linewidth=linewidth)
                ax.add_patch(box)



# ═══════════════════════════════════════════
# CARGA DE DATOS (idéntica al dashboard)
# ═══════════════════════════════════════════
def load_geo():
    geo = requests.get('https://raw.githubusercontent.com/caracena/chile-geojson/master/regiones.json').json()
    for f in geo['features']:
        f['id'] = str(int(f['properties']['codregion']))
    return geo

def load_data():
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    d_mapa = pd.read_parquet(os.path.join(base, 'casen_mapa.parquet'))
    d_ing = pd.read_parquet(os.path.join(base, 'casen_ingreso_edu.parquet'))
    d_emp = pd.read_parquet(os.path.join(base, 'casen_empleo_edu.parquet'))
    d_sec = pd.read_parquet(os.path.join(base, 'casen_brecha_sector.parquet'))
    d_ofi = pd.read_parquet(os.path.join(base, 'casen_brecha_oficio.parquet'))
    
    rm = {1:'Tarapacá',2:'Antofagasta',3:'Atacama',4:'Coquimbo',5:'Valparaíso',
          6:"O'Higgins",7:'Maule',8:'Biobío',9:'La Araucanía',10:'Los Lagos',
          11:'Aysén',12:'Magallanes',13:'Metropolitana',14:'Los Ríos',
          15:'Arica y Parinacota',16:'Ñuble'}
    em = {0:'Sin\neducación',1:'Básica\nIncompleta',2:'Básica\nCompleta',3:'Media\nIncompleta',4:'Media\nCompleta',5:'Superior\nIncompleta',6:'Superior\nCompleta'}
    
    nom_a_cod = {v: k for k, v in rm.items()}
    cod_sel = nom_a_cod.get(REGION_SEL, None)
    
    def apply_filters(df_temp):
        if ZONA_SEL != "Todo":
            area_code = 1 if ZONA_SEL == "Urbano" else 2
            if "area" in df_temp.columns:
                df_temp = df_temp[df_temp["area"] == area_code]
        return df_temp

    d_mapa_b = apply_filters(d_mapa)
    d_ing_b = apply_filters(d_ing)
    d_emp_b = apply_filters(d_emp)
    d_sec_b = apply_filters(d_sec)
    d_ofi_b = apply_filters(d_ofi)

    if cod_sel is not None:
        d_mapa_f = d_mapa_b[d_mapa_b['region'] == cod_sel].copy()
        d_ing_f = d_ing_b[d_ing_b['region'] == cod_sel].copy()
        d_emp_f = d_emp_b[d_emp_b['region'] == cod_sel].copy()
        d_sec_f = d_sec_b[d_sec_b['region'] == cod_sel].copy()
        d_ofi_f = d_ofi_b[d_ofi_b['region'] == cod_sel].copy()
    else:
        d_mapa_f = d_mapa_b.copy()
        d_ing_f = d_ing_b.copy()
        d_emp_f = d_emp_b.copy()
        d_sec_f = d_sec_b.copy()
        d_ofi_f = d_ofi_b.copy()

    for df_temp in [d_mapa_f, d_ing_f, d_emp_f, d_sec_f, d_ofi_f]:
        if 'region' in df_temp.columns:
            df_temp['region_nombre'] = df_temp['region'].map(rm).astype('category')
            df_temp['codregion'] = df_temp['region'].fillna(0).astype(int).astype(str)
        if 'sexo' in df_temp.columns:
            df_temp['sexo_str'] = df_temp['sexo'].map({1:'Hombre',2:'Mujer'}).astype('category')
        if 'educc' in df_temp.columns:
            df_temp['educc_nombre'] = df_temp['educc'].map(em).astype('category')
        if 'area' in df_temp.columns:
            df_temp['area_str'] = df_temp['area'].map({1:'Urbano',2:'Rural'}).astype('category')
        if 'rama1' in df_temp.columns:
            df_temp['rama_nombre'] = df_temp['rama1'].map(RAMA).astype('category')
        if 'oficio1_08' in df_temp.columns:
            df_temp['oficio_nombre'] = df_temp['oficio1_08'].map(OFICIO).astype('category')
        if 'ypchtotcor' in df_temp.columns:
            df_temp['ypchtotcor'] = df_temp['ypchtotcor'] / 1000.0

    d_ing_nac = d_ing_b.copy()
    d_ing_nac['region_nombre'] = d_ing_nac['region'].map(rm).astype('category')
    d_ing_nac['codregion'] = d_ing_nac['region'].fillna(0).astype(int).astype(str)
    d_ing_nac['sexo_str'] = d_ing_nac['sexo'].map({1:'Hombre',2:'Mujer'}).astype('category')
    d_ing_nac['educc_nombre'] = d_ing_nac['educc'].map(em).astype('category')
    d_ing_nac['ypchtotcor'] = d_ing_nac['ypchtotcor'] / 1000.0

    rows = []
    for rid, g in d_mapa_b.groupby('region'):
        rid_int = int(rid)
        if rid_int not in rm: continue
        gp = g.dropna(subset=['pobreza'])
        pob = g['expr'].sum()
        pob2 = (gp[gp['pobreza'].isin([1.0,2.0])]['expr'].sum()/gp['expr'].sum())*100 if gp['expr'].sum() > 0 else 0
        db = g[g['activ'].isin([1.0,2.0])]
        desemp = (db[db['activ']==2.0]['expr'].sum()/db['expr'].sum())*100 if db['expr'].sum() > 0 else 0
        
        rows.append({
            'codregion': str(rid_int),
            'region_nombre': rm[rid_int],
            'Ingreso medio': wavg(g, 'ypchtotcor') / 1000.0,
            'Población': pob,
            'Tasa pobreza': pob2,
            'Tasa desempleo': desemp,
            'Brecha salarial': 0.0
        })
    df_reg = pd.DataFrame(rows)

    return d_mapa_f, d_ing_f, d_emp_f, d_sec_f, d_ofi_f, d_ing_nac, df_reg

def build_hist():
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    rm = {1:'Tarapacá',2:'Antofagasta',3:'Atacama',4:'Coquimbo',5:'Valparaíso',
          6:"O'Higgins",7:'Maule',8:'Biobío',9:'La Araucanía',10:'Los Lagos',
          11:'Aysén',12:'Magallanes',13:'Metropolitana',14:'Los Ríos',
          15:'Arica y Parinacota',16:'Ñuble'}
    nom_a_cod = {v: k for k, v in rm.items()}
    cod_sel = nom_a_cod.get(REGION_SEL, None)
    
    def filter_evo(df_temp):
        if ZONA_SEL != "Todo":
            area_code = 1 if ZONA_SEL == "Urbano" else 2
            if "area" in df_temp.columns:
                df_temp = df_temp[df_temp["area"] == area_code]
        if cod_sel is not None:
            if "region" in df_temp.columns:
                df_temp = df_temp[df_temp["region"] == cod_sel]
        return df_temp
        
    df20 = filter_evo(pd.read_parquet(os.path.join(base, 'casen_evolucion_20.parquet')))
    df22 = filter_evo(pd.read_parquet(os.path.join(base, 'casen_evolucion_22.parquet')))
    df24 = filter_evo(pd.read_parquet(os.path.join(base, 'casen_evolucion_24.parquet')))
    
    inc20 = wavg(df20, 'ypchtotcor') / 1000.0 if not df20.empty else 0
    inc22 = wavg(df22, 'ypchtotcor') / 1000.0 if not df22.empty else 0
    inc24 = wavg(df24, 'ypchtotcor') / 1000.0 if not df24.empty else 0
    
    dfh = pd.DataFrame({
        'Año': [2020, 2022, 2024],
        'Ingreso medio': [inc20, inc22, inc24]
    })
    dfh['Crecimiento (%)'] = dfh['Ingreso medio'].pct_change() * 100
    return dfh

print("Cargando datos...")
geo = load_geo()
df_map_f, df_ing_f, df_emp_f, df_sec_f, df_ofi_f, df_ing_nac, df_reg = load_data()
df_hist = build_hist()
print(f"Generando reporte para: {REGION_SEL} ({ZONA_SEL})...")

# ═══════════════════════════════════════════
# FIGURA A4
# ═══════════════════════════════════════════
fig = plt.figure(figsize=(8.27, 11.69), dpi=200)

# Título principal
fig.text(0.50, 0.975, 'Análisis multidimensional de brechas socioeconómicas y dinámicas',
         ha='center', va='top', fontsize=14, fontweight='bold', color='#000000')
fig.text(0.50, 0.955, 'Fuente: CASEN 2024  |  Autores: Carla Maureira Venegas, Constanza Luarte Salazar',
         ha='center', va='top', fontsize=9, color='#000000')

# Layout: Bloques Horizontales (3 filas x 8 columnas)
gs = gridspec.GridSpec(3, 8, figure=fig,
                       height_ratios=[1, 1, 1.4], # Cambia el 1.2 para hacer toda la fila del scatter más alta o más baja
                       left=0.06, right=0.96, top=0.85, bottom=0.12,
                       hspace=0.5, wspace=10)

# ─── GRÁFICO 1: MAPA COROPLÉTICO (Fila 0, Col 0 - 25%) ───
ax_map = fig.add_subplot(gs[0:2, 0:2])
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import shape

norm_map = Normalize(vmin=df_reg['Ingreso medio'].min(), vmax=df_reg['Ingreso medio'].max())
from matplotlib.colors import LinearSegmentedColormap
sunset_colors = [
    (252/255, 222/255, 156/255),
    (250/255, 164/255, 118/255),
    (240/255, 116/255, 110/255),
    (227/255, 79/255, 111/255),
    (220/255, 57/255, 119/255),
    (185/255, 37/255, 122/255),
    (124/255, 29/255, 111/255),
    (73/255, 39/255, 112/255),
    (36/255, 37/255, 101/255)
]
cmap_map = LinearSegmentedColormap.from_list("sunset_custom", sunset_colors)

for feat in geo['features']:
    rid = feat['id']
    row_match = df_reg[df_reg['codregion']==rid]
    color_val = cmap_map(norm_map(row_match['Ingreso medio'].iloc[0])) if not row_match.empty else '#CCCCCC'
    geom = shape(feat['geometry'])
    if geom.geom_type == 'Polygon':
        polys = [geom]
    elif geom.geom_type == 'MultiPolygon':
        polys = list(geom.geoms)
    else:
        continue
    for poly in polys:
        x, y = poly.exterior.xy
        if rid == '8': # Biobío: Delineado celeste de LISA
            ax_map.fill(x, y, facecolor=color_val, edgecolor='#0EA5E9', linewidth=1.8, zorder=5)
        else:
            ax_map.fill(x, y, facecolor=color_val, edgecolor='#94A3B8', linewidth=0.3, zorder=1)


ax_map.set_xlim(-80, -64)
ax_map.set_ylim(-58, -15)

# --- Anotaciones de mapa ---
ann_data = []
for feat in geo['features']:
    rid = feat['id']
    row_match = df_reg[df_reg['codregion']==rid]
    if not row_match.empty:
        geom = shape(feat['geometry'])
        pt = geom.representative_point()
        val = row_match['Ingreso medio'].iloc[0]
        name = row_match['region_nombre'].iloc[0]
        ann_data.append((pt.y, pt.x, val, name, rid))

ann_data.sort(key=lambda x: x[0], reverse=True) # sort by Y descending
y_pos = np.linspace(-18.5, -54.5, len(ann_data))

for i, (y_coord, x_coord, val, name, rid) in enumerate(ann_data):
    text_str = f"${val:,.0f}K".replace(',', '.')
    box_style = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8)
    
    ax_map.annotate(text=text_str, 
                    xy=(x_coord, y_coord), xytext=(-79.5, y_pos[i]),
                    ha='left', va='center', fontsize=5.5, weight='bold', color='#000000',
                    arrowprops=dict(arrowstyle="-", color='#94A3B8', lw=0.4, alpha=0.8),
                    bbox=box_style)

ax_map.set_aspect('auto')

ax_map.set_title('Distribución del ingreso\nmedio regional', fontsize=8, fontweight='bold', color='#000000', pad=32)
ax_map.axis('off')

sm_map = cm.ScalarMappable(cmap=cmap_map, norm=norm_map)
sm_map.set_array([])
cbar = fig.colorbar(sm_map, ax=ax_map, orientation='horizontal', fraction=0.035, pad=0.02, shrink=0.7)
cbar.set_label('Ingreso per cápita (Miles $)', fontsize=5.5, color='#000000')
cbar.ax.tick_params(labelsize=5, colors='#000000')

# ─── GRÁFICO 2: RADAR — Ingreso por sexo y educación (fila 0, col 1) ───
ax_radar = fig.add_subplot(gs[0, 2:5], projection='polar')
rdf = df_ing_f.groupby(['educc_nombre','sexo_str'])['ypchtotcor'].mean().reset_index().dropna()
angles = np.linspace(0, 2*np.pi, len(EDU_ORDER), endpoint=False).tolist()
angles += angles[:1]

rdf_nac = df_ing_nac.groupby('educc_nombre')['ypchtotcor'].mean().reset_index().dropna()

for sx, col in [('Hombre', CH), ('Mujer', CM)]:
    s = rdf[rdf['sexo_str']==sx].set_index('educc_nombre')['ypchtotcor']
    s = s.reindex(EDU_ORDER).fillna(0)
    vals = s.values.tolist() + [s.values[0]]
    ax_radar.fill(angles, vals, alpha=0.15, color=col)
    ax_radar.plot(angles, vals, color=col, linewidth=1.2, label=sx)

s_nac = rdf_nac.set_index('educc_nombre')['ypchtotcor'].reindex(EDU_ORDER).fillna(0)
vals_nac = s_nac.values.tolist() + [s_nac.values[0]]
ax_radar.plot(angles, vals_nac, color='#94A3B8', linewidth=1.5, linestyle=':', label='Nacional')

ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(EDU_ORDER, fontsize=5.5, color='#000000')
ax_radar.tick_params(axis='y', labelsize=4.5, colors='#94A3B8')
ax_radar.set_rlabel_position(90)
ax_radar.set_title('Ingreso per cápita del hogar promedio\npor sexo y nivel educativo (Miles $)', fontsize=8, fontweight='bold', color='#000000', pad=10, y=1.20)
ax_radar.legend(loc='lower center', bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=5.5,
               frameon=False, labelcolor='#000000')
ax_radar.grid(False)
ax_radar.spines['polar'].set_color('#CBD5E1')

# --- SHRINK RADAR ---
box = ax_radar.get_position()
scale = 0.82
new_w = box.width * scale
new_h = box.height * scale
new_x = box.x0 + (box.width - new_w)/2
new_y = box.y0 + (box.height - new_h)/2
ax_radar.set_position([new_x, new_y, new_w, new_h])


# ─── GRÁFICO 3: MANCUERNA — Tasa empleo (fila 0, col 2) ───
ax_heat = fig.add_subplot(gs[0, 5:8])
df_emp = df_emp_f[df_emp_f['educc_nombre'].notna() & df_emp_f['sexo_str'].notna() & df_emp_f['activ'].notna()]
emp_rate = df_emp.groupby(['educc_nombre','sexo_str'])['activ'].apply(
    lambda x: (x==1.0).sum()/len(x)*100
).unstack(fill_value=np.nan).reindex(EDU_ORDER)

for i, edu in enumerate(EDU_ORDER):
    if edu in emp_rate.index:
        male_val = emp_rate.loc[edu, 'Hombre']
        fem_val = emp_rate.loc[edu, 'Mujer']
        if pd.notna(male_val) and pd.notna(fem_val):
            ax_heat.plot([fem_val, male_val], [i, i], color='#94A3B8', linewidth=1.5, zorder=1)

ax_heat.scatter(emp_rate['Mujer'], range(len(EDU_ORDER)), color=CM, s=40, edgecolor='white', linewidth=0.5, zorder=2, label='Mujer')
ax_heat.scatter(emp_rate['Hombre'], range(len(EDU_ORDER)), color=CH, s=40, edgecolor='white', linewidth=0.5, zorder=2, label='Hombre')

ax_heat.set_yticks(range(len(EDU_ORDER)))
ax_heat.set_yticklabels(EDU_ORDER, fontsize=5.5, color='#000000')
ax_heat.set_title('Tasa de empleo por\neducación y sexo', fontsize=8, fontweight='bold', color='#000000', pad=28)
ax_heat.set_xlabel('Tasa de empleo (%)', fontsize=6, color='#000000')
ax_heat.set_xlim(0, 100)
ax_heat.tick_params(axis='x', labelsize=5, colors='#000000')
ax_heat.legend(loc='lower center', bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=5, frameon=False)
ax_heat.set_box_aspect(1)

# ─── GRÁFICO 4: SCATTER — Pobreza vs ingreso (fila 1, col 1) ───
ax_sc = fig.add_subplot(gs[2, 0:5]) # Cambia el 5 por 6 para hacerlo más ancho (y recuerda cambiar el gráfico de al lado)
sizes = (df_reg['Población']/df_reg['Población'].max()*200).clip(lower=15)
sc = ax_sc.scatter(df_reg['Tasa pobreza'], df_reg['Ingreso medio'],
                   s=sizes, c=df_reg['Ingreso medio'], cmap='flare',
                   edgecolors='#94A3B8', linewidth=0.4, alpha=0.85, zorder=3)

# Tendencia OLS
z = np.polyfit(df_reg['Tasa pobreza'], df_reg['Ingreso medio'], 1)
p = np.poly1d(z)
x_line = np.linspace(df_reg['Tasa pobreza'].min(), df_reg['Tasa pobreza'].max(), 100)
ax_sc.plot(x_line, p(x_line), color='#F43F5E', linewidth=1, linestyle='--', alpha=0.7, zorder=2)

# Etiquetas de regiones
from adjustText import adjust_text
texts = []
for _, row in df_reg.iterrows():
    texts.append(ax_sc.text(row['Tasa pobreza'], row['Ingreso medio'], row['region_nombre'], fontsize=4.5, color='#000000', fontweight='bold'))
adjust_text(texts, ax=ax_sc, arrowprops=dict(arrowstyle="-", color='#94A3B8', lw=0.4, alpha=0.6))
ax_sc.set_title('Pobreza vs. ingreso\npor región', fontsize=8, fontweight='bold', color='#000000', pad=28)
ax_sc.set_xlabel('Tasa de pobreza (%)', fontsize=6, color='#000000')
ax_sc.set_ylabel('Ingreso per cápita (Miles $)', fontsize=6, color='#000000')

# ─── GRÁFICO 5: BARRAS HORIZONTALES — Brecha por sector (fila 1, col 2) ───
ax_sect = fig.add_subplot(gs[1, 5:8])
rama_df = df_sec_f[df_sec_f['rama_nombre'].notna() & df_sec_f['sexo_str'].notna()]
valid_ramas = []
for r_name, r_grp in rama_df.groupby('rama_nombre', observed=False):
    n_h = (r_grp['sexo_str'] == 'Hombre').sum()
    n_m = (r_grp['sexo_str'] == 'Mujer').sum()
    if min(n_h, n_m) >= 30:
        valid_ramas.append(r_name)
rama_df = rama_df[rama_df['rama_nombre'].isin(valid_ramas)]
bdf_rama = rama_df.groupby(['rama_nombre','sexo_str'], observed=False)['ypchtotcor'].mean().unstack(fill_value=0).reset_index()
if 'Hombre' in bdf_rama.columns and 'Mujer' in bdf_rama.columns:
    bdf_rama['Brecha'] = bdf_rama['Hombre'] - bdf_rama['Mujer']
    bdf_rama = bdf_rama.sort_values('Brecha', ascending=True)
    top3_m = bdf_rama.head(3)
    top3_h = bdf_rama.tail(3)
    remaining_r = bdf_rama.iloc[3:-3]
    if len(remaining_r) > 0:
        mid1_r = remaining_r.iloc[(remaining_r['Brecha'].abs()).argsort()[:1]]
        bdf_rama = pd.concat([top3_m, mid1_r, top3_h]).sort_values('Brecha', ascending=False)
    else:
        bdf_rama = pd.concat([top3_m, top3_h]).sort_values('Brecha', ascending=False)
    
    colors_rama = [CH if v >= 0 else CM for v in bdf_rama['Brecha']]
    ax_sect.barh(bdf_rama['rama_nombre'], bdf_rama['Brecha'], color=colors_rama,
                edgecolor='white', linewidth=0.3, height=0.7)
    ax_sect.axvline(x=0, color='#94A3B8', linestyle=':', linewidth=0.7)

ax_sect.set_title('Brecha en ingresos por\nsector económico', fontsize=8, fontweight='bold', color='#000000', pad=28)
ax_sect.set_xlabel('Diferencia de ingreso per cápita (Miles $)', fontsize=6, color='#000000')
ax_sect.tick_params(axis='y', labelsize=5)
ax_sect.set_box_aspect(1)

# ─── GRÁFICO 6: LÍNEA — Evolución del ingreso y crecimiento (fila 2, col 1) ───
ax_line = fig.add_subplot(gs[2, 5:8])
hist_r = df_hist.copy()

# Graficamos el Ingreso Medio en el eje Y
ax_line.plot(hist_r['Año'], hist_r['Ingreso medio'], color=CH, linewidth=1.5,
             marker='o', markersize=4, markerfacecolor=CH, markeredgecolor='white',
             markeredgewidth=0.5, zorder=3)

# Anotar la tasa de crecimiento sobre las líneas y el ingreso en los puntos
for i in range(len(hist_r)):
    row = hist_r.iloc[i]
    # Anotar el ingreso
    ax_line.text(row['Año'], row['Ingreso medio'] + 15, f"${row['Ingreso medio']:.0f}", 
                 fontsize=5.5, ha='center', color='#000000', fontweight='bold')
    # Anotar el crecimiento si no es el primer año
    if i > 0:
        prev_row = hist_r.iloc[i-1]
        mid_x = (row['Año'] + prev_row['Año']) / 2
        mid_y = (row['Ingreso medio'] + prev_row['Ingreso medio']) / 2
        growth = row['Crecimiento (%)']
        color_g = '#10B981' if growth > 0 else '#EF4444' # Verde si crece, rojo si baja
        ax_line.text(mid_x, mid_y - 25, f"{growth:+.1f}%", 
                     fontsize=5.5, ha='center', color=color_g, fontweight='bold',
                     bbox=dict(facecolor='white', edgecolor=color_g, boxstyle='round,pad=0.2', linewidth=0.5))

ax_line.set_ylim(hist_r['Ingreso medio'].min() - 50, hist_r['Ingreso medio'].max() + 60)

ax_line.set_title('Evolución del ingreso medio\ny tasa de crecimiento', fontsize=8, fontweight='bold', color='#000000', pad=28)
ax_line.set_xlabel('Año', fontsize=6, color='#000000')
ax_line.set_ylabel('Ingreso per cápita (Miles $)', fontsize=6, color='#000000')
ax_line.set_xticks([2020, 2022, 2024])
ax_line.set_xticklabels([2020, 2022, 2024], fontsize=6)
ax_line.set_xlim(2019.5, 2024.5)
ax_line.set_box_aspect(1)

# ─── GRÁFICO 7: BARRAS BRECHA — Brecha salarial por ocupación (fila 2, col 2) ───
ax_gap = fig.add_subplot(gs[1, 2:5])
ofi = df_ofi_f[df_ofi_f['oficio_nombre'].notna() & df_ofi_f['sexo_str'].notna()]
valid_oficios = []
for o_name, o_grp in ofi.groupby('oficio_nombre', observed=False):
    n_h = (o_grp['sexo_str'] == 'Hombre').sum()
    n_m = (o_grp['sexo_str'] == 'Mujer').sum()
    if min(n_h, n_m) >= 30:
        valid_oficios.append(o_name)
ofi = ofi[ofi['oficio_nombre'].isin(valid_oficios)]
bdf = ofi.groupby(['oficio_nombre','sexo_str'], observed=False)['ypchtotcor'].mean().unstack(fill_value=0).reset_index()
if 'Hombre' in bdf.columns and 'Mujer' in bdf.columns:
    bdf['Brecha'] = bdf['Hombre'] - bdf['Mujer']
    bdf = bdf.sort_values('Brecha', ascending=True)
    top3_m = bdf.head(3)
    top3_h = bdf.tail(3)
    remaining = bdf.iloc[3:-3]
    if len(remaining) > 0:
        mid1 = remaining.iloc[(remaining['Brecha'].abs()).argsort()[:1]]
        bdf = pd.concat([top3_m, mid1, top3_h]).sort_values('Brecha', ascending=False)
    else:
        bdf = pd.concat([top3_m, top3_h]).sort_values('Brecha', ascending=False)
    
    colors_gap = [CH if v >= 0 else CM for v in bdf['Brecha']]
    ax_gap.barh(bdf['oficio_nombre'], bdf['Brecha'], color=colors_gap,
                edgecolor='white', linewidth=0.3, height=0.65)
    ax_gap.axvline(x=0, color='#94A3B8', linestyle=':', linewidth=0.7)

ax_gap.set_title('Brecha salarial de género\npor ocupación', fontsize=8, fontweight='bold', color='#000000', pad=28)
ax_gap.set_xlabel('Diferencia de ingreso per cápita (Miles $)', fontsize=6, color='#000000')
ax_gap.set_ylabel('Tipo de ocupación', fontsize=6, color='#000000')
ax_gap.tick_params(axis='y', labelsize=5.5)
ax_gap.set_box_aspect(1)

# LEYENDA UNIFICADA AL FINAL DE LA PÁGINA
legend_text = fig.text(0.50, 0.05, 
         "Este análisis revela la profunda desigualdad estructural en Chile (CASEN 2024). Geográficamente, la riqueza se concentra formando clústeres\n"
         "que perpetúan las brechas regionales de ingreso y pobreza. A nivel individual, la inequidad de género es transversal: las mujeres (tonos rosa/rojo)\n"
         "enfrentan consistentemente menores ingresos y menor participación laboral que los hombres (tonos celeste), independientemente de su nivel educativo\n"
         "o sector económico. Aunque el período 2020-2024 muestra un crecimiento generalizado, las oportunidades del mercado laboral siguen siendo altamente asimétricas.",
         ha='center', va='center', fontsize=6, color='#000000', weight='bold',
         bbox=dict(facecolor='#F8FAFC', edgecolor='#E2E8F0', boxstyle='round,pad=0.8', linewidth=0.5))

del df_map_f, df_ing_f, df_emp_f, df_sec_f, df_ofi_f, df_ing_nac # Liberar memoria RAM pesada antes de renderizar PDF/PNG

# ═══════════════════════════════════════════
# GUARDAR
# ═══════════════════════════════════════════
fig.canvas.draw()
make_bars_rounded(ax_sect, 0.7)
make_bars_rounded(ax_gap, 0.65)

out_dir = os.path.dirname(os.path.abspath(__file__))
out_pdf = os.path.join(out_dir, 'reporte_a4.pdf')
out_svg = os.path.join(out_dir, 'reporte_a4.svg')

fig.savefig(out_pdf, format='pdf', bbox_inches='tight', facecolor='white')
fig.savefig(out_svg, format='svg', bbox_inches='tight', facecolor='white')

print("[OK] Reporte guardado:")
print(f"   PDF -> {out_pdf}")
print(f"   SVG -> {out_svg}")

# ═══════════════════════════════════════════
# GUARDAR GRÁFICOS INDIVIDUALES EN ALTA CALIDAD
# ═══════════════════════════════════════════
out_graphs_dir = os.path.join(out_dir, 'graficos_alta_calidad')
os.makedirs(out_graphs_dir, exist_ok=True)

axes_dict = {
    '1_mapa': ax_map,
    '2_radar': ax_radar,
    '3_mancuerna': ax_heat,
    '4_scatter': ax_sc,
    '5_barras': ax_sect,
    '6_linea': ax_line,
    '7_moran': ax_gap
}

# Ocultar todos los textos a nivel de figura (títulos principales y pie de página)
for t in fig.texts:
    t.set_visible(False)

# Ocultar los títulos de todos los gráficos individuales
for name, ax in axes_dict.items():
    ax.title.set_visible(False)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
from matplotlib.transforms import Bbox

for name, ax in axes_dict.items():
    leg = ax.get_legend()
    if leg is not None:
        # Guardar la leyenda usando una nueva figura limpia en blanco para evitar solapamientos (ej. el texto 'Básica')
        fig_leg = plt.figure(figsize=(3.5, 0.4))
        ax_leg = fig_leg.add_subplot(111)
        ax_leg.axis('off')
        
        handles = getattr(leg, 'legend_handles', getattr(leg, 'legendHandles', None))
        labels = [text.get_text() for text in leg.get_texts()]
        
        ncol = leg._ncol if hasattr(leg, '_ncol') else 3
        new_leg = ax_leg.legend(handles, labels, loc='center', ncol=ncol, frameon=False, fontsize=5.5)
        
        fig_leg.canvas.draw()
        bbox_leg = new_leg.get_window_extent().transformed(fig_leg.dpi_scale_trans.inverted())
        bbox_leg = bbox_leg.expanded(1.1, 1.1)
        
        out_leg = os.path.join(out_graphs_dir, f'{name}_leyenda.svg')
        fig_leg.savefig(out_leg, format='svg', bbox_inches=bbox_leg, transparent=True)
        plt.close(fig_leg)
        
        # Ocultar la leyenda del gráfico principal
        leg.set_visible(False)

# Bucle para guardar cada gráfico individualmente aislando su visibilidad
for name, ax in axes_dict.items():
    # 1. Ocultar todos los otros gráficos
    for other_name, other_ax in axes_dict.items():
        if other_ax != ax:
            other_ax.set_visible(False)
            
    # Para el mapa, guardar el colorbar (leyenda) por separado y luego ocultarlo
    if name == '1_mapa':
        fig.canvas.draw()
        cbar_bbox = cbar.ax.get_tightbbox(renderer)
        cbar_bbox_inches = cbar_bbox.transformed(fig.dpi_scale_trans.inverted())
        cbar_bbox_inches = cbar_bbox_inches.expanded(1.08, 1.08)
        out_cbar = os.path.join(out_graphs_dir, '1_mapa_leyenda.svg')
        fig.savefig(out_cbar, format='svg', bbox_inches=cbar_bbox_inches, facecolor='white')
        cbar.ax.set_visible(False)
    else:
        cbar.ax.set_visible(False)
        
    # Guardar etiquetas y títulos originales
    orig_xlabel = ax.get_xlabel()
    orig_ylabel = ax.get_ylabel()
    orig_title_visible = ax.title.get_visible() if ax.title else False
    
    # Ocultar título en la exportación individual
    if ax.title:
        ax.title.set_visible(False)
    
    # Aplicar restricciones de visualización de etiquetas del usuario para individuales
    if name == '3_mancuerna':
        ax.set_xlabel('')
    elif name == '4_scatter':
        ax.set_xlabel('')
        ax.set_ylabel('')
    elif name == '5_barras':
        ax.set_xlabel('')
    elif name == '7_moran':
        ax.set_xlabel('')
        ax.set_ylabel('')
        
    out_img = os.path.join(out_graphs_dir, f'{name}.svg')
    # bbox_inches='tight' calcula el bounding box solo de los elementos visibles,
    # evitando atrapar restos del gráfico de al lado.
    fig.savefig(out_img, format='svg', bbox_inches='tight', pad_inches=0.2, facecolor='white')
    
    # Restaurar etiquetas y títulos originales
    ax.set_xlabel(orig_xlabel)
    ax.set_ylabel(orig_ylabel)
    if ax.title:
        ax.title.set_visible(orig_title_visible)
    
    # 2. Restaurar la visibilidad de todos para el siguiente ciclo
    for other_name, other_ax in axes_dict.items():
        other_ax.set_visible(True)

print(f"[OK] Gráficos individuales guardados en: {out_graphs_dir}")

plt.close(fig)

import qrcode
import qrcode.image.svg

# El enlace de tu dashboard alojado en GitHub
url_dashboard = "https://dashboardbrechas.streamlit.app"
factory = qrcode.image.svg.SvgPathImage
qr = qrcode.QRCode(
    version=1,  
    error_correction=qrcode.constants.ERROR_CORRECT_H, 
    box_size=10,
    border=4,
    image_factory=factory
)
qr.add_data(url_dashboard)
qr.make(fit=True)
img = qr.make_image(fill_color="white", back_color="transparent")
img.save("qr_streamlit_dashboard.svg")