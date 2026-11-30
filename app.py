import glob
import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="Pump Rig Anomaly Monitor", layout="wide")


class LSTMAE(nn.Module):
    def __init__(self, n=8, hidden=32, latent=8):
        super().__init__()
        self.enc = nn.LSTM(n, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = self.to_latent(h[-1])
        rep = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        d, _ = self.dec(rep)
        return self.out(d)


@st.cache_resource
def load_model():
    with open("model/config.json") as f:
        cfg = json.load(f)
    model = LSTMAE(len(cfg["sensors"]), cfg["hidden"], cfg["latent"])
    model.load_state_dict(torch.load("model/lstm_ae.pt", map_location="cpu"))
    model.eval()
    mu = pd.read_csv("model/baseline_mean.csv", index_col=0)
    sd = pd.read_csv("model/baseline_std.csv", index_col=0)
    return model, mu, sd, cfg


@st.cache_data
def load_experiments():
    runs = {}
    for f in sorted(glob.glob("data/**/*.csv", recursive=True)):
        name = os.path.relpath(f, "data").replace(os.sep, "/")[:-4]
        if name.startswith("anomaly-free"):
            continue
        d = pd.read_csv(f, sep=";", parse_dates=["datetime"])
        d["t"] = np.arange(len(d))
        runs[name] = d
    return runs


@st.cache_data
def score_run(df, name, _model, _mu, _sd, sensors, win):
    x = ((df[sensors] - _mu.loc[name, sensors]) / _sd.loc[name, sensors]).values.astype(np.float32)
    windows = np.stack([x[i - win + 1:i + 1] for i in range(win - 1, len(x))])
    with torch.no_grad():
        xb = torch.from_numpy(windows)
        err = ((_model(xb) - xb) ** 2).mean(dim=(1, 2)).numpy()
    return np.concatenate([np.full(win - 1, np.nan), err])


model, mu, sd, cfg = load_model()
runs = load_experiments()
sensors, win = cfg["sensors"], cfg["win"]

st.title("🛠️ Pump Rig Anomaly Monitor")
st.caption("LSTM Autoencoder trained on normal operation only · SKAB benchmark · "
           "alarm when reconstruction error exceeds the threshold")

st.sidebar.header("Settings")
name = st.sidebar.selectbox("Experiment", list(runs.keys()))
thr = st.sidebar.slider("Alarm threshold", 0.1, 5.0, float(round(cfg["threshold"], 2)), 0.05)

df = runs[name].copy()
df["score"] = score_run(df, name, model, mu, sd, sensors, win)
df["alarm"] = (df["score"] > thr).astype(int)

replay = st.slider("Replay up to second", int(win), len(df) - 1, len(df) - 1)
view = df[df["t"] <= replay].copy()

now = view.iloc[-1]
if now["alarm"] == 1:
    st.error(f"🚨 ALARM at second {int(now['t'])}: anomaly score {now['score']:.2f} > threshold {thr:.2f}")
else:
    st.success(f"✅ Normal at second {int(now['t'])}: anomaly score {now['score']:.2f}")

fault = view["anomaly"] == 1
normal = (view["anomaly"] == 0) & view["score"].notna()
delay = "–"
if fault.any():
    hits = view.loc[fault & (view["alarm"] == 1), "t"]
    if len(hits):
        delay = f"{int(hits.min() - view.loc[fault, 't'].min())} s"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Alarm seconds", int(view["alarm"].sum()))
c2.metric("Fault seconds caught", f"{view.loc[fault, 'alarm'].mean():.0%}" if fault.any() else "–")
c3.metric("False-alarm rate", f"{view.loc[normal, 'alarm'].mean():.0%}" if normal.any() else "–")
c4.metric("Detection delay", delay)

st.subheader("Anomaly score over time")
ymax = float(np.nanmax(df["score"])) * 1.05
view["fault_band"] = view["anomaly"] * ymax
x_axis = alt.X(field="t", type="quantitative", title="Second")
band = alt.Chart(view).mark_area(color="red", opacity=0.15).encode(
    x=x_axis, y=alt.Y(field="fault_band", type="quantitative", title="Anomaly score"))
line = alt.Chart(view).mark_line().encode(x=x_axis, y=alt.Y(field="score", type="quantitative"))
rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color="orange", strokeDash=[6, 4]).encode(
    y=alt.Y(field="y", type="quantitative"))
st.altair_chart((band + line + rule).properties(height=300), use_container_width=True)
st.caption("Red band = true fault period (labels shown for reference only) · orange dashed line = alarm threshold")

st.subheader("Sensor readings")
chosen = st.multiselect("Sensors", sensors, default=["Pressure", "Volume Flow RateRMS", "Current", "Temperature"])
cols = st.columns(2)
for i, s in enumerate(chosen):
    with cols[i % 2]:
        c = alt.Chart(view).mark_line().encode(
            x=x_axis,
            y=alt.Y(field=s, type="quantitative", scale=alt.Scale(zero=False), title=s),
        ).properties(title=s, height=220)
        st.altair_chart(c, use_container_width=True)