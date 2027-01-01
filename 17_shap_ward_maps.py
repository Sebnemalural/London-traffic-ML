"""
17_shap_ward_maps.py
Two ward maps (Figure 9): mean KSI density, and ward-level mean |SHAP| of
pedal cycles for the Serious class.
Wards with fewer than 20 test collisions are shown in grey.
The colour scale of the pedal cycle map ends at the 95th percentile of the ward values.

The same results are also exported for QGIS: one GeoPackage layer with all 704 wards
(EPSG:27700): ward_code, ward_name, n_test_collisions, ksi_per_km2 (KSI collisions per km2,
2021-2025) and the ward mean |SHAP| of all 32 variables, as fatal_<variable> and
serious_<variable> (empty for wards with fewer than 20 test collisions). Three QGIS styles are
written with the same colour maps as Figure 9. In QGIS: Layer Properties > Symbology > Style > Load Style.

Input : work/wards_bng.gpkg, output/ward_ksi_density_stats.csv, output/id_test.csv,
        output/collision_ward_lookup.csv, output/shap_ward_fatal_mean_abs.csv,
        output/shap_ward_serious_mean_abs.csv
Output: output/shap_ward_maps.png, output/ward_shap_results.gpkg (layer wards_shap),
        output/style_ksi_per_km2.qml, output/style_serious_n_pedal_cycles.qml,
        output/style_fatal_n_pedal_cycles.qml
"""
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from xml.sax.saxutils import quoteattr

OUT_DIR, WORK_DIR = "output", "work"
N_KSI = 18366
wards = gpd.read_file(f"{WORK_DIR}/wards_bng.gpkg", layer="wards", engine="pyogrio")[["ward_code", "geometry"]]
dens = pd.read_csv(f"{OUT_DIR}/ward_ksi_density_stats.csv")[["ward_code", "ksi_density_mean"]]
shap = pd.read_csv(f"{OUT_DIR}/shap_ward_serious_mean_abs.csv")[
    ["ward_code", "n_pedal_cycles"]]
g = wards.merge(dens, on="ward_code", how="left").merge(shap, on="ward_code", how="left")
g["ksi_per_km2"] = g["ksi_density_mean"] * N_KSI * 1_000_000

panels = [("ksi_per_km2", "(a) Mean KSI density (KDE, 250 m)", "YlOrRd", None),
          ("n_pedal_cycles", "(b) Serious class: mean |SHAP|, pedal cycles", "Purples", g["n_pedal_cycles"].quantile(0.95))]
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
for ax, (col, title, cmap, vmax) in zip(axes, panels):
    g.plot(column=col, cmap=cmap, vmax=vmax, ax=ax, linewidth=0, legend=True,
           legend_kwds={"shrink": 0.7}, missing_kwds={"color": "#dddddd"})
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()
axes[0].text(0.0, 0.0, "KSI collisions per km\u00b2, 2021\u20132025", transform=axes[0].transAxes, fontsize=8)
fig.text(0.5, 0.02, "Grey = wards with fewer than 20 test-set collisions (not reported). Wards n = 704. In (b), the colour scale ends at the 95th percentile of the ward values.",
         ha="center", fontsize=9)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(f"{OUT_DIR}/shap_ward_maps.png", dpi=200)
print("saved")


ids = pd.read_csv(f"{OUT_DIR}/id_test.csv")[["collision_index"]]
lookup = pd.read_csv(f"{OUT_DIR}/collision_ward_lookup.csv")[["collision_index", "ward_code"]]
n_test = ids.merge(lookup, on="collision_index", how="left").groupby("ward_code").size().rename("n_test_collisions").reset_index()
names = gpd.read_file(f"{WORK_DIR}/wards_bng.gpkg", layer="wards", engine="pyogrio")[["ward_code", "ward_name"]]

gq = wards.merge(names, on="ward_code", how="left").merge(g[["ward_code", "ksi_per_km2"]], on="ward_code", how="left").merge(n_test, on="ward_code", how="left")
gq["n_test_collisions"] = gq["n_test_collisions"].fillna(0).astype(int)
for cls in ["fatal", "serious"]:
    sq = pd.read_csv(f"{OUT_DIR}/shap_ward_{cls}_mean_abs.csv").drop(columns=["ward_name", "n_test_collisions", "ksi_density_mean"])
    sq = sq.rename(columns={c: f"{cls}_{c}" for c in sq.columns if c != "ward_code"})
    gq = gq.merge(sq, on="ward_code", how="left")
gq.to_file(f"{OUT_DIR}/ward_shap_results.gpkg", layer="wards_shap", driver="GPKG")
print(f"saved ward_shap_results.gpkg: {len(gq)} wards, {len(gq.columns) - 1} attribute columns")


def fill_symbol(index, rgb):
    return (f'<symbol type="fill" name="{index}" alpha="1" force_rhr="0" clip_to_extent="1">'
            '<data_defined_properties><Option type="Map"><Option type="QString" name="name" value=""/>'
            '<Option name="properties"/><Option type="QString" name="type" value="collection"/></Option></data_defined_properties>'
            '<layer class="SimpleFill" pass="0" enabled="1" locked="0"><Option type="Map">'
            f'<Option type="QString" name="color" value="{rgb[0]},{rgb[1]},{rgb[2]},255"/>'
            '<Option type="QString" name="joinstyle" value="bevel"/>'
            '<Option type="QString" name="outline_style" value="no"/>'
            '<Option type="QString" name="style" value="solid"/>'
            '</Option></layer></symbol>')


def write_style(field, cmap_name, cap, path, n_classes=8):
    values = gq[field].dropna()
    lo, top = float(values.min()), float(values.max())
    hi = float(values.quantile(0.95)) if cap else top
    cmap = matplotlib.colormaps[cmap_name]
    step = (hi - lo) / n_classes
    ranges, symbols = [], []
    for i in range(n_classes):
        a, b = lo + i * step, lo + (i + 1) * step
        upper = top + 1e-9 if i == n_classes - 1 else b
        label = f"{a:.3g} and above" if (i == n_classes - 1 and cap) else f"{a:.3g} to {b:.3g}"
        rgb = [round(255 * c) for c in cmap((i + 0.5) / n_classes)[:3]]
        ranges.append(f'<range render="true" symbol="{i}" lower="{a}" upper="{upper}" label={quoteattr(label)}/>')
        symbols.append(fill_symbol(i, rgb))
    xml = ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
           '<qgis version="3.28.0" styleCategories="Symbology">\n'
           f'<renderer-v2 type="graduatedSymbol" attr="{field}" graduatedMethod="GraduatedColor" '
           'symbollevels="0" forceraster="0" enableorderby="0">\n'
           f'<ranges>{"".join(ranges)}</ranges>\n<symbols>{"".join(symbols)}</symbols>\n'
           '</renderer-v2>\n</qgis>\n')
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"saved {path} (scale {lo:.3g} to {hi:.3g})")


write_style("ksi_per_km2", "YlOrRd", False, f"{OUT_DIR}/style_ksi_per_km2.qml")
write_style("serious_n_pedal_cycles", "Purples", True, f"{OUT_DIR}/style_serious_n_pedal_cycles.qml")
write_style("fatal_n_pedal_cycles", "Purples", True, f"{OUT_DIR}/style_fatal_n_pedal_cycles.qml")
