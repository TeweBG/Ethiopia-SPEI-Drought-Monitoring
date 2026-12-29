from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
import xarray as xr
import geopandas as gpd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Ethiopia Drought Monitoring", page_icon="🌍", layout="wide")


# ---------------- Top horizontal navigation bar ----------------
st.markdown("""
<style>
.navbar {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 12px;
    background-color: #FDE8C8;
    padding: 14px 20px;
    border-radius: 8px;
    margin-bottom: 24px;
    flex-wrap: wrap;
}
.navbar a {
    text-decoration: none;
    font-weight: 700;
    font-size: 18px;
    color: #5E1266;
    padding: 12px 26px;
    border-radius: 10px;
    transition: background-color 0.2s ease;
}
.navbar a:hover {
    background-color: #F9D6A6;
}
.navbar a.active {
    background-color: #FF8243;
    color: #5E1266;
}
</style>
""", unsafe_allow_html=True)

PAGES = ["Home", "About Me", "Concept", "Monitor", "Data", "Prediction", "Pubs"]
current_page = st.query_params.get("page", "Home")
if current_page not in PAGES:
    current_page = "Home"

nav_links = "".join(
    f'<a class="{"active" if p == current_page else ""}" '
    f'href="?page={quote(p)}" target="_self">{p}</a>'
    for p in PAGES
)
st.markdown(f'<div class="navbar">{nav_links}</div>', unsafe_allow_html=True)


# ---------------- Data paths ----------------
DATA_DIR = Path(__file__).parent / "data"
SHAPEFILE = DATA_DIR / "shapefiles" / "Ethiopian_admin.shp"

SPEI_FILES = {
    "SPEI-3": ("spei3_Ethiopia_1901_2025.nc", "spei3"),
    "SPEI-4": ("spei4_Ethiopia_1901_2025.nc", "spei4"),
    "SPEI-6": ("spei6_Ethiopia_1901_2025.nc", "spei6"),
    "SPEI-12": ("spei12_Ethiopia_1901_2025.nc", "spei12"),
}

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


# ---------------- Loaders ----------------
@st.cache_data
def load_boundaries():
    return gpd.read_file(SHAPEFILE).to_crs(epsg=4326)


@st.cache_data
def load_spei(timescale, year, month_number):
    filename, variable = SPEI_FILES[timescale]
    with xr.open_dataset(DATA_DIR / "SPEI" / filename) as ds:
        data = ds[variable]
        selected = data.sel(time=(data.time.dt.year == year)
                                 & (data.time.dt.month == month_number))
        if selected.sizes["time"] == 0:
            raise ValueError(f"No data available for {month_number}/{year}.")
        return selected.isel(time=0).load()


@st.cache_data
def load_national_spei_timeseries():
    scales = [3, 4, 6, 12]
    series = {}

    for scale in scales:
        files = sorted((DATA_DIR / "SPEI").glob(f"spei{scale}_Ethiopia_*.nc"))
        if not files:
            continue

        with xr.open_dataset(files[-1]) as ds:
            var = f"spei{scale}"
            if var not in ds:
                continue
            da = ds[var]
            weights = np.cos(np.deg2rad(da["lat"]))
            mean_ts = da.weighted(weights).mean(dim=("lat", "lon"), skipna=True)
            series[f"spei{scale}"] = mean_ts.to_pandas()

    df = pd.DataFrame(series)
    df.index.name = "time"
    return df.reset_index()


# ---------------- Page content ----------------
if current_page == "Home":
    st.title("🌍 Ethiopia Drought Monitoring Platform")
    st.subheader("Historical SPEI Monitoring and Geospatial Analytics")
    st.markdown("---")

    st.header("Historical Drought Monitoring")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Start Year", "1901")
    col2.metric("End Year", "2025")
    col3.metric("Temporal Resolution", "Monthly")
    col4.metric("Total Months", "1,500")

    st.markdown("---")
    st.header("About the Monitoring Platform")
    st.write(
        """
        This platform provides an interactive environment for examining the
        historical spatial and temporal characteristics of drought over Ethiopia
        using the Standardized Precipitation Evapotranspiration Index (SPEI).

        Users can explore drought conditions across four accumulation timescales:
        SPEI-3, SPEI-4, SPEI-6 and SPEI-12.

        The platform provides historical drought monitoring and geospatial
        visualization. It does not currently provide real-time monitoring or
        drought forecasts.
        """
    )

elif current_page == "About Me":
    st.title("👤 About Me")
    st.subheader("Tewelde Berihu")
    st.markdown("---")

    col_img, col_bio = st.columns([1, 3])

    with col_img:
        st.image("profile.png", width=220)

    with col_bio:
        st.write(
            """
            I am an **Assistant Professor, meteorologist, atmospheric scientist, and hydrologist**
            with academic and research experience in meteorology, climate variability, climate change,
            hydrology, and water resources. I currently work at the **Faculty of Meteorology and Hydrology,
            Institute of Water Technology, Arba Minch University, Ethiopia**.

            My research focuses on understanding the physical mechanisms driving rainfall variability,
            extreme climate events, drought, and atmospheric and hydrological processes, particularly in
            Ethiopia and East Africa. I am also interested in developing climate information services,
            geospatial analysis tools, and data-driven decision-support platforms to strengthen drought
            monitoring, climate adaptation, and water resources management.

            I have experience in university teaching, scientific research, climate data analysis, and
            the application of Python, remote sensing, GIS, statistical methods, and machine learning
            to meteorological and hydrological problems.
            """
        )

    st.subheader("🎓 Educational Background")
    st.markdown(
        """
        - **PhD in Meteorology – 2026**  
          University of Chinese Academy of Sciences (UCAS), in association with the Institute of Atmospheric Physics (IAP), Chinese Academy of Sciences, China.  
          *Dissertation:* Precipitation Variability at Interannual to Sub-Seasonal Scales in East Africa and Its Driving Factors.
        - **MSc in Meteorology – 2019**  
          Nanjing University of Information Science and Technology (NUIST), China.
        - **BSc in Meteorology and Hydrology – 2012**  
          Arba Minch University, Ethiopia.
        """
    )

    st.subheader("🔬 Research Areas")
    st.markdown(
        """
        - **Climate variability and climate change:** Long-term trends, seasonal variability, extreme climate events, and climate change impacts.
        - **Drought monitoring and prediction:** Meteorological, agricultural, and hydrological drought assessment using SPI, SPEI, climate datasets, and geospatial techniques.
        - **Atmospheric dynamics and climate drivers:** The influence of ENSO, the Indian Ocean Dipole (IOD), and the Madden–Julian Oscillation (MJO) on East African rainfall.
        - **Hydrology and water resources:** Evapotranspiration, basin-scale water balance, atmospheric moisture transport, and climate impacts on water availability.
        - **Evapotranspiration and agricultural meteorology:** Reference evapotranspiration, meteorological driver attribution, crop water requirements, and climate-sensitive agriculture.
        - **Climate extremes and risk assessment:** Droughts, rainfall extremes, climate hazards, vulnerability, and adaptation strategies.
        - **Climate data science and artificial intelligence:** Python-based climate analysis, machine learning, sensitivity analysis, and explainable models such as SHAP.
        - **Geospatial climate information systems:** Remote sensing, GIS, satellite and reanalysis datasets, interactive dashboards, and web-based drought monitoring and early-warning platforms.
        """
    )

    st.subheader("🌍 Research Vision")
    st.write(
        """
        My long-term research vision is to bridge the gap between atmospheric science,
        hydrology, and practical climate services by integrating physical and statistical
        approaches with explainable and interpretable machine learning (XML). I aim to
        develop scientifically robust, transparent, and accessible models that not only
        improve the prediction of climate and hydrological extremes but also reveal the
        underlying physical mechanisms and dominant environmental drivers.

        Through the integration of satellite observations, reanalysis datasets, geospatial
        technologies, and explainable machine learning techniques such as SHAP, I seek to
        develop intelligent drought monitoring, early-warning, and decision-support platforms
        that support climate-resilient agriculture, sustainable water resources management,
        climate adaptation, and evidence-based decision-making in Ethiopia and the wider
        East African region.
        """
    )

elif current_page == "Concept":
    st.title("📘 Concept")
    st.markdown("---")
    st.write(
        """
        The **Standardized Precipitation Evapotranspiration Index (SPEI)** is a
        multiscalar drought index based on climatic data. It combines precipitation
        and potential evapotranspiration (PET) to identify drought severity across
        different accumulation timescales:

        - **SPEI-3**: 3-month drought conditions (short-term / seasonal)
        - **SPEI-4**: 4-month drought conditions
        - **SPEI-6**: 6-month drought conditions (agricultural / seasonal)
        - **SPEI-12**: 12-month drought conditions (hydrological / annual)

        Negative SPEI values indicate drier-than-normal conditions (red shades),
        while positive values indicate wetter-than-normal conditions (blue shades).
        """
    )

elif current_page == "Monitor":
    st.title("🗺️ Ethiopia Drought Monitoring")
    st.subheader("Historical SPEI Monitoring and Geospatial Analytics")
    st.markdown("---")

    st.sidebar.title("Monitoring Options")
    timescale = st.sidebar.selectbox("Select SPEI Timescale", list(SPEI_FILES))
    year = st.sidebar.selectbox("Select Year", list(range(2025, 1900, -1)))
    month = st.sidebar.selectbox("Select Month", MONTHS)
    month_number = MONTHS.index(month) + 1

    st.subheader("Selected Monitoring Period")
    col1, col2 = st.columns(2)
    col1.metric("Selected SPEI Index", timescale)
    col2.metric("Selected Date", f"{month} {year}")

    st.markdown("---")
    st.header("Ethiopia SPEI Spatial Distribution")
    st.write(f"Historical drought conditions for **{month} {year}**, using **{timescale}**.")

    try:
        selected = load_spei(timescale, year, month_number).transpose("lat", "lon")
        regions = load_boundaries()

        fig = go.Figure(go.Heatmap(
            x=selected.lon.values,
            y=selected.lat.values,
            z=selected.values,
            zmin=-3,
            zmax=3,
            colorscale="RdBu",
            colorbar=dict(title="SPEI"),
            hovertemplate=("Longitude: %{x:.2f}<br>Latitude: %{y:.2f}<br>"
                           "SPEI: %{z:.2f}<extra></extra>"),
        ))

        for geometry in regions.geometry:
            if geometry is None or geometry.is_empty:
                continue
            for polygon in getattr(geometry, "geoms", [geometry]):
                if polygon.geom_type != "Polygon":
                    continue
                for ring in [polygon.exterior, *polygon.interiors]:
                    lon, lat = ring.xy
                    fig.add_trace(go.Scatter(
                        x=list(lon), y=list(lat), mode="lines",
                        line=dict(color="black", width=1),
                        hoverinfo="skip", showlegend=False))

        fig.update_layout(title=f"{timescale} – {month} {year}",
                          xaxis_title="Longitude", yaxis_title="Latitude",
                          height=650, margin=dict(l=20, r=20, t=60, b=20))
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Could not display the map: {e}")

    # ---------------- 4x1 SPEI Time Series ----------------
    st.markdown("---")
    st.header("Ethiopia Mean SPEI Time Series (SPEI-3, 4, 6, 12)")

    try:
        ts_df = load_national_spei_timeseries()
        scales = ["spei3", "spei4", "spei6", "spei12"]

        fig_ts = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            subplot_titles=("SPEI-3", "SPEI-4", "SPEI-6", "SPEI-12"),
        )

        for i, col in enumerate(scales, start=1):
            if col not in ts_df.columns:
                continue

            x = ts_df["time"]
            y = ts_df[col].values.astype(float)

            y_pos = np.where(y >= 0, y, 0.0)
            y_pos = np.where(np.isnan(y), np.nan, y_pos)

            y_neg = np.where(y < 0, y, 0.0)
            y_neg = np.where(np.isnan(y), np.nan, y_neg)

            fig_ts.add_trace(
                go.Scatter(
                    x=x, y=y_pos, mode="lines",
                    line=dict(color="#1f77b4", width=0.8),
                    fill="tozeroy", fillcolor="#1f77b4",
                    name=f"{col.upper()} (Wet)",
                    hovertemplate="%{x|%Y-%m}<br>Wet SPEI: %{y:.2f}<extra></extra>",
                ),
                row=i, col=1,
            )

            fig_ts.add_trace(
                go.Scatter(
                    x=x, y=y_neg, mode="lines",
                    line=dict(color="#d62728", width=0.8),
                    fill="tozeroy", fillcolor="#d62728",
                    name=f"{col.upper()} (Dry)",
                    showlegend=False,
                    hovertemplate="%{x|%Y-%m}<br>Dry SPEI: %{y:.2f}<extra></extra>",
                ),
                row=i, col=1,
            )

            fig_ts.add_hline(y=0, line_color="black", line_width=1, row=i, col=1)
            fig_ts.add_hline(
                y=-1.5, line_color="gray", line_dash="dash",
                line_width=1, row=i, col=1,
            )

            fig_ts.update_yaxes(
                range=[-2.5, 2.5],
                tickvals=[-2, -1, 0, 1, 2],
                title_text="SPEI",
                showgrid=False,
                showline=True,
                linecolor="black",
                linewidth=1,
                mirror=True,
                row=i, col=1,
            )

            fig_ts.update_xaxes(
                showgrid=False,
                showline=True,
                linecolor="black",
                linewidth=1,
                mirror=True,
                showspikes=True,
                spikemode="across",
                spikesnap="cursor",
                spikecolor="black",
                spikethickness=1,
                row=i, col=1,
            )

        for ann in fig_ts.layout.annotations:
            ann.update(x=0.01, xanchor="left", font=dict(size=13, color="black"))

        fig_ts.update_xaxes(title_text="Year", row=4, col=1)
        fig_ts.update_layout(
            height=1000,
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            hovermode="x unified",
            margin=dict(l=60, r=30, t=40, b=50),
            font=dict(color="black"),
        )

        st.plotly_chart(fig_ts, use_container_width=True)

    except Exception as e:
        st.error(f"Could not display time series: {e}")

elif current_page == "Data":
    st.title("📂 Data")
    st.markdown("---")
    st.write(
        """
        This platform uses monthly historical SPEI datasets (1901–2025) over Ethiopia
        at four timescales: **SPEI-3, SPEI-4, SPEI-6, and SPEI-12**, along with
        Ethiopian administrative boundary shapefiles.
        """
    )

elif current_page == "Prediction":
    st.title("📈 Prediction")
    st.markdown("---")
    st.write(
        """
        Drought prediction and forecasting modules will appear here.
        Currently, this platform provides historical monitoring only.
        """
    )

elif current_page == "Pubs":
    st.title("📚 Publications")
    st.markdown("---")
    st.write(
        """
        Related publications, reports, and references on SPEI-based drought
        monitoring in Ethiopia will appear here.
        """
    )


# ---------------- Footer ----------------
st.markdown("---")
st.caption("Ethiopia SPEI Drought Monitoring Platform | Data: CRU TS, "
           "monthly, 1901–2025 | Historical Monitoring and Geospatial Analytics")
