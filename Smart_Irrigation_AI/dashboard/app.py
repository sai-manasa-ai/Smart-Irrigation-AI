"""AgriSense AI: interactive frontend for the supplied smart-irrigation research."""
from __future__ import annotations

from html import escape
from pathlib import Path
import sys

# Also support the original notebook's command: streamlit run dashboard/app.py.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config import CROP_PROFILES, FAULT_SCENARIOS, ACTION_LABELS, ACTION_LITERS, EPISODE_STEPS, HOURS_PER_STEP
from dashboard.engine import available_policies, policy_status, simulate, RESULTS

GREEN = "#247A53"
BLUE = "#246EAA"
ORANGE = "#C47D2D"
DARK = "#18382C"
MUTED = "#65796C"
FAULT_LABELS = {"none":"No injected faults", "noise":"Measurement noise", "spike_low":"False-dryness spikes",
                "spike_high":"False-wetness spikes", "stuck":"Stuck sensor", "drift":"Calibration drift",
                "dropout":"Reading dropout", "mixed":"Mixed faults"}
SEASON_LABELS = {"mixed":"Mixed weather", "dry_hot":"Dry / hot", "temperate":"Temperate", "monsoon":"Monsoon"}
DATA = ROOT / "data"


def hero(title, description, meta=None):
    st.markdown(f'<section class="hero"><span class="label">AGRISENSE AI · RESEARCH DASHBOARD</span>'
                f'<h1>{escape(title)}</h1><p>{escape(description)}</p>'
                + (f'<div class="meta">{escape(meta)}</div>' if meta else "") + '</section>', unsafe_allow_html=True)


def metric(label, value, note):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
                f'<div class="metric-value">{escape(value)}</div><div class="metric-note">{escape(note)}</div></div>',
                unsafe_allow_html=True)


def card_row(items):
    for col, (label, value, note) in zip(st.columns(len(items)), items):
        with col:
            metric(label, value, note)


def style(fig, height=300, ytitle=None, xtitle="Simulation day"):
    fig.update_layout(height=height, paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color=DARK, family="Arial", size=12), margin=dict(l=38,r=22,t=50,b=45),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                      xaxis=dict(title=xtitle, showgrid=False, zeroline=False),
                      yaxis=dict(title=ytitle, gridcolor="#E8EEE8", zerolinecolor="#C9D8CE"),
                      hovermode="x unified")
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})


def moisture_plot(df, profile):
    x = df["step"] * HOURS_PER_STEP / 24
    fig = go.Figure()
    fig.add_hrect(y0=profile.moisture_min, y1=profile.moisture_max, fillcolor="#A5D7AC", opacity=.23,
                  line_width=0, annotation_text="Healthy range", annotation_position="top left")
    for field, name, color, dash in [("true_moisture","True moisture (simulation)",GREEN,"solid"),
                                     ("fused_moisture","Fused estimate",BLUE,"solid"),
                                     ("observed_moisture","Raw sensor",ORANGE,"dot")]:
        fig.add_trace(go.Scatter(x=x, y=df[field], mode="lines", name=name,
                                 line=dict(color=color, width=2.1 if dash=="solid" else 1.5, dash=dash),
                                 hovertemplate="%{y:.1f}%<extra>%{fullData.name}</extra>"))
    fig.update_yaxes(range=[0,100])
    return style(fig, 350, "Soil moisture (%)")


def reliability_plot(df):
    x = df["step"] * HOURS_PER_STEP / 24
    fig = go.Figure(go.Scatter(x=x, y=df["sensor_reliability"], name="Estimated reliability", line=dict(color=GREEN,width=2),
                               fill="tozeroy", fillcolor="rgba(36,122,83,0.08)"))
    fault = df[df["actual_fault"]]
    fig.add_trace(go.Scatter(x=fault["step"]*HOURS_PER_STEP/24, y=fault["sensor_reliability"],
                             mode="markers", marker=dict(color=ORANGE,size=6), name="Injected fault"))
    fig.add_hline(y=.55, line_dash="dot", line_color="#9B6943", annotation_text="Fault threshold 0.55")
    fig.update_yaxes(range=[0,1.06])
    return style(fig, 290, "Reliability (0–1)")


def water_plot(df):
    fig = go.Figure(go.Bar(x=df["step"]*HOURS_PER_STEP/24,y=df["water_liters"],name="Irrigation",
                           marker_color=BLUE, hovertemplate="%{y:.0f} L<extra></extra>"))
    fig.update_traces(width=.17)
    return style(fig,290,"Water applied (L)")


@st.cache_data(show_spinner=False, max_entries=32)
def cached_simulation(crop, scenario, season, controller, seed):
    return simulate(crop, scenario, season, controller, seed)


def simulate_page():
    with st.sidebar:
        st.markdown("### Simulation settings")
        crop = st.selectbox("Crop", list(CROP_PROFILES), format_func=lambda k: CROP_PROFILES[k].name)
        scenario = st.selectbox("Sensor fault", list(FAULT_SCENARIOS), index=list(FAULT_SCENARIOS).index("mixed"),
                                format_func=FAULT_LABELS.get)
        season = st.selectbox("Weather", list(SEASON_LABELS), format_func=SEASON_LABELS.get)
        choices = available_policies(crop)
        controller = st.selectbox("Irrigation controller", choices, key=f"controller_{crop}")
        seed = st.number_input("Random seed", 0, 999999, 42, step=1)
        run = st.button("Run simulation", type="primary", width="stretch")
        st.caption("120 six-hour steps · 30 simulated days")
    args = (crop, scenario, season, controller, int(seed))
    if run or "simulation_result" not in st.session_state:
        with st.spinner("Running the irrigation environment…"):
            try:
                summary, df = cached_simulation(*args)
                st.session_state.simulation_result = (args, summary, df)
            except Exception as exc:
                st.error(f"Simulation could not run: {exc}")
                return
    active, summary, df = st.session_state.simulation_result
    c, scenario_run, season_run, model, seed_run = active
    profile = CROP_PROFILES[c]
    hero("Smart irrigation simulator", "Run a crop cycle using the project's sensor-fault-aware environment and compare sensor readings with actual soil conditions.",
         f"{profile.name}  ·  {FAULT_LABELS[scenario_run]}  ·  {model}")
    if active != args:
        st.info("Settings changed. Select Run simulation to update the displayed results.")
    st.caption(f"Completed simulation · {len(df)} steps · {SEASON_LABELS[season_run]} · Seed {seed_run} · Not connected to a physical farm.")
    if model.startswith("Q-Learning"):
        st.caption("Uses local Q-Learning weights. The tomato models initially bundled here were retrained from the notebook's 800-episode configuration.")
    elif model == "Oracle (Upper Bound)":
        st.info("The oracle is a research reference that can see the hidden true soil moisture; it is not a deployable sensor controller.")
    elif model in ("Fault-Aware Rule","Naive Threshold","Fixed Schedule"):
        st.caption("This controller is a rule-based baseline, not a trained reinforcement learning model.")

    card_row([("Water applied", f"{summary['water_liters']:,.0f} L", "Total across the crop cycle"),
              ("Healthy moisture", f"{summary['healthy_pct']:.1f}%", f"Time in {profile.moisture_min:.0f}–{profile.moisture_max:.0f}% band"),
              ("Crop stress", f"{summary['avg_crop_stress']:.3f}", "Average index · lower is better"),
              ("Fault detector F1", f"{summary['fault_f1']:.2f}", "Precision / recall balance")])
    st.subheader("Soil moisture over time")
    chart(moisture_plot(df, profile))
    a,b=st.columns(2)
    with a:
        st.subheader("Sensor reliability")
        chart(reliability_plot(df))
        st.caption("The environment computes the diagnostic estimator even for naive controllers; naive policies do not receive its fault-aware inputs.")
    with b:
        st.subheader("Irrigation history")
        chart(water_plot(df))
        st.caption("Water applied at each completed six-hour step.")
    st.subheader("Inspect a simulation step")
    ix=st.slider("Completed step", 1, len(df), len(df), key="step_"+str(active))
    row=df.iloc[ix-1]
    action=int(row["action"])
    suspect=bool(row["suspected_fault"])
    st.markdown(f'<div class="info-panel{" warning" if suspect else ""}"><strong>{ "Sensor fault suspected" if suspect else "Sensor reading considered reliable" }</strong>'
                f' · Estimated reliability {row["sensor_reliability"]:.1%}. '
                f'Controller applied <strong>{escape(ACTION_LABELS[action])}</strong> ({ACTION_LITERS[action]:g} L) in the completed interval.</div>',unsafe_allow_html=True)
    card_row([("Raw soil reading", f"{row['observed_moisture']:.1f}%", "Sensor measurement"),
              ("Fused estimate", f"{row['fused_moisture']:.1f}%", "Estimator diagnostic"),
              ("Temperature",f"{row['temperature_c']:.1f}°C", f"Humidity {row['humidity_pct']:.1f}%"),
              ("Rainfall",f"{row['rainfall_mm']:.1f} mm", f"Injected fault: {row['fault_type'].replace('_',' ')}")])
    with st.expander("Simulation data and export", expanded=False):
        show=df[["step","true_moisture","observed_moisture","fused_moisture","sensor_reliability","fault_type",
                 "water_liters","crop_stress","reward","rainfall_mm"]]
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("Download episode CSV", df.to_csv(index=False).encode(), f"episode_{c}_{scenario_run}_{seed_run}.csv","text/csv")
        st.caption("The source environment logs the new sensor/weather state after each action. Water volume describes the completed interval.")


def benchmark_plot(df, key, title, suffix=""):
    order=df["agent"].tolist()
    colors=[GREEN if "Fault-Aware" in x else "#8CA38D" if "Oracle" not in x else BLUE for x in order]
    fig=go.Figure(go.Bar(y=order,x=df[key],orientation="h",marker_color=colors,
                         text=[f"{n:.2f}{suffix}" for n in df[key]],textposition="auto",
                         hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    style(fig, max(300,len(df)*33+90), None, title)
    fig.update_layout(hovermode="closest", margin=dict(l=8,r=20,t=10,b=45))
    fig.update_yaxes(autorange="reversed",automargin=True,showgrid=False)
    fig.update_xaxes(showgrid=True,gridcolor="#E8EEE8")
    return fig


def models_page():
    hero("Controller comparison","Compare water consumption, moisture health and reward across irrigation strategies.")
    st.caption("Saved notebook results and new simulations are kept separate so historical and current data are not confused.")
    data_source=st.radio("Results source", ["Original notebook · tomato mixed faults", "Local evaluation CSV", "Run fresh comparison"], horizontal=True)
    if data_source.startswith("Original"):
        df=pd.read_csv(DATA/"notebook_benchmark_tomato_mixed.csv")
        st.info("Original Colab output: tomato, mixed sensor faults, 20 evaluation episodes per controller. The DQN/PPO values are historical results, not new predictions.")
    elif data_source.startswith("Local"):
        crop=st.selectbox("Crop",list(CROP_PROFILES),format_func=lambda k:CROP_PROFILES[k].name,key="benchcrop")
        path=RESULTS/f"benchmark_summary_{crop}.csv"
        if not path.exists():
            st.warning("No local evaluation CSV found. Run the original evaluation pipeline or choose the notebook results.")
            return
        all_results=pd.read_csv(path)
        if "fault_scenario" not in all_results or "agent" not in all_results:
            st.error("CSV does not match the project's expected benchmark format.")
            return
        scenario=st.selectbox("Fault scenario",sorted(all_results["fault_scenario"].unique()),format_func=lambda x:FAULT_LABELS.get(x,x))
        df=all_results[all_results["fault_scenario"]==scenario].copy()
        st.caption(f"Source: outputs/results/{path.name}; number of episodes depends on the evaluation run.")
    else:
        crop=st.selectbox("Crop",list(CROP_PROFILES),format_func=lambda k:CROP_PROFILES[k].name,key="freshcrop")
        scenario=st.selectbox("Fault scenario",list(FAULT_SCENARIOS),index=7,format_func=FAULT_LABELS.get,key="freshfault")
        choices=available_policies(crop)
        selected=st.multiselect("Controllers",choices,default=choices[:min(5,len(choices))],key=f"freshcontrollers_{crop}")
        seed=st.number_input("Comparison seed",0,999999,1000,key="freshseed")
        if not selected:
            st.warning("Choose at least one controller.")
            return
        key=(crop,scenario,tuple(selected),int(seed))
        if st.button("Compare controllers",type="primary"):
            rows=[]
            with st.spinner("Running one 30-day cycle per selected controller…"):
                try:
                    for name in selected:
                        s,_=cached_simulation(crop,scenario,"mixed",name,int(seed))
                        rows.append(dict(agent=name,reward_mean=s["total_reward"],water_liters_mean=s["water_liters"],
                                         healthy_pct_mean=s["healthy_pct"],stress_mean=s["avg_crop_stress"],
                                         unnecessary_pct_mean=s["unnecessary_pct"]))
                    st.session_state.fresh_comparison=(key,pd.DataFrame(rows))
                except Exception as exc:
                    st.error(f"Could not complete comparison: {exc}")
                    return
        if "fresh_comparison" not in st.session_state or st.session_state.fresh_comparison[0]!=key:
            st.info("Select Compare controllers to calculate results for these settings.")
            return
        df=st.session_state.fresh_comparison[1]
        st.caption("New results: one simulation per controller at the chosen seed, not a multi-episode benchmark.")
    metrics={"water_liters_mean":("Water use (L)"," L"),"healthy_pct_mean":("Healthy moisture (%)","%"),
             "reward_mean":("Total reward",""),"stress_mean":("Crop stress index",""),
             "unnecessary_pct_mean":("Unnecessary irrigation (%)","%")}
    available=[m for m in metrics if m in df.columns]
    if df.empty or not available:
        st.warning("There are no comparable results in this file.")
        return
    a,b=st.columns(2)
    with a:
        m=st.selectbox("Metric",available,format_func=lambda k:metrics[k][0])
        title,suffix=metrics[m]
        chart(benchmark_plot(df,m,title,suffix))
    with b:
        if {"water_liters_mean","stress_mean","agent"}.issubset(df.columns):
            st.markdown("**Water versus crop stress**")
            fig=go.Figure()
            for _,r in df.iterrows():
                fig.add_trace(go.Scatter(x=[r["water_liters_mean"]],y=[r["stress_mean"]],mode="markers",
                                         name=r["agent"],marker=dict(size=11,color=GREEN if "Fault-Aware" in r["agent"] else BLUE),
                                         hovertemplate="%{fullData.name}<br>%{x:.1f} L<br>Stress %{y:.3f}<extra></extra>"))
            style(fig, max(300,len(df)*33+90),"Crop stress (lower is better)","Water (L, lower is better)")
            fig.update_layout(showlegend=False,hovermode="closest")
            chart(fig)
    st.subheader("Results table")
    st.dataframe(df[["agent"]+available].rename(columns={"agent":"Controller",**{k:metrics[k][0] for k in available}}),
                 hide_index=True,width="stretch")
    st.download_button("Download comparison CSV",df.to_csv(index=False).encode(),"controller_comparison.csv","text/csv")
    if data_source.startswith("Original"):
        st.subheader("Sensor fault detector · original notebook")
        faults=pd.read_csv(DATA/"notebook_fault_detection_tomato.csv")
        selected_fault=st.selectbox("Sensor fault condition",list(faults["fault_scenario"]),index=7,format_func=FAULT_LABELS.get,key="fault_metric")
        f=faults[faults.fault_scenario==selected_fault].iloc[0]
        card_row([("Precision",f"{f.fault_precision:.1%}","Fraction of alerts that are faults"),
                  ("Recall",f"{f.fault_recall:.1%}","Fraction of faults detected"),
                  ("F1 score",f"{f.fault_f1:.3f}","Harmonic mean of precision / recall"),
                  ("Accuracy",f"{f.fault_accuracy:.1%}","Correct classifications")])
        st.dataframe(faults, hide_index=True,width="stretch")
        st.caption("Metrics from the Fault-Aware Rule estimator across the original notebook's 20-episode evaluation.")


def guide_page():
    hero("About the project","Sensor-Fault-Aware Reinforcement Learning for Smart Irrigation")
    st.markdown("The system simulates crop moisture, seasonal weather and faulty sensors. A physics-consistency estimator combines raw readings and a predicted moisture state into a reliability-weighted estimate; policies choose irrigation actions.")
    st.subheader("Crop profiles")
    st.dataframe(pd.DataFrame([{"Crop":p.name,"Healthy min (%)":p.moisture_min,"Healthy max (%)":p.moisture_max,
                                "Wilting point (%)":p.wilting_point,"Saturation point (%)":p.saturation_point}
                               for p in CROP_PROFILES.values()]),hide_index=True,width="stretch")
    st.subheader("Irrigation actions")
    st.dataframe(pd.DataFrame([{"Action":label,"Volume (L per plot)":ACTION_LITERS[i]} for i,label in ACTION_LABELS.items()]),
                 hide_index=True,width="stretch")
    st.subheader("Model availability")
    crop=st.selectbox("Check model weights for crop",list(CROP_PROFILES),format_func=lambda k:CROP_PROFILES[k].name)
    st.dataframe(pd.DataFrame(policy_status(crop)),hide_index=True,width="stretch")
    st.markdown("**Model files:** Tomato Q-Learning weights are included. To enable DQN/PPO or use your exact Colab models, extract your trusted Colab outputs ZIP into this project and install the optional deep RL dependencies. For wheat and rice, train models for those crops separately. The original notebook results remain available regardless of live weight availability.")
    st.info("Educational research simulation only. No physical sensor connectivity or irrigation hardware is included.")


def main():
    st.set_page_config(page_title="AgriSense AI | Smart Irrigation",page_icon="🌱",layout="wide",initial_sidebar_state="expanded")
    css=(ROOT/"dashboard"/"theme.css").read_text()
    st.markdown("<style>"+css+"</style>",unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brandmark">🌱</div><div><div class="brandname">AgriSense AI</div><div class="brandtag">Smart irrigation research</div></div></div>',unsafe_allow_html=True)
        page=st.radio("Navigation",["Simulation","Model comparison","Project guide"],label_visibility="collapsed")
        st.divider()
    if page=="Simulation":
        simulate_page()
    elif page=="Model comparison":
        models_page()
    else:
        guide_page()


if __name__=="__main__":
    main()
