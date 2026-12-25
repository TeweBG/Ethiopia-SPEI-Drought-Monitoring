from pathlib import Path

import streamlit as st
import xarray as xr
import geopandas as gpd
import plotly.graph_objects as go

st.set_page_config(page_title="Ethiopia Drought Monitoring", page_icon="🌍", layout="wide")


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


# ---------------- Title and sidebar ----------------
st.title("🌍 Ethiopia Drought Monitoring Platform")
st.subheader("Historical SPEI Monitoring and Geospatial Analytics")
st.markdown("---")

st.sidebar.title("Monitoring Options")
timescale = st.sidebar.selectbox("Select SPEI Timescale", list(SPEI_FILES))
year = st.sidebar.selectbox("Select Year", list(range(2025, 1900, -1)))
month = st.sidebar.selectbox("Select Month", MONTHS)
month_number = MONTHS.index(month) + 1


# ---------------- Dataset information ----------------
st.header("Historical Drought Monitoring")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Start Year", "1901")
col2.metric("End Year", "2025")
col3.metric("Temporal Resolution", "Monthly")
col4.metric("Total Months", "1,500")

st.subheader("Selected Monitoring Period")
col1, col2 = st.columns(2)
col1.metric("Selected SPEI Index", timescale)
col2.metric("Selected Date", f"{month} {year}")


# ---------------- Map ----------------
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
        zmin=-2.5,
        zmax=2.5,
        colorscale="RdBu",          # red = dry, blue = wet
        colorbar=dict(title="SPEI"),
        hovertemplate=("Longitude: %{x:.2f}<br>Latitude: %{y:.2f}<br>"
                       "SPEI: %{z:.2f}<extra></extra>"),
    ))

    # Regional boundaries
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


# ---------------- About and footer ----------------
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

st.markdown("---")
st.caption("Ethiopia SPEI Drought Monitoring Platform | Data: CRU TS, "
           "monthly, 1901–2025 | Historical Monitoring and Geospatial Analytics")
