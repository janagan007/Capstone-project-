"""archad monitoring dashboard (Streamlit).

    streamlit run src/archad/dashboard/app.py

Security controls
  * Login with an API key; the dashboard has no privileges of its own - every
    action is authorised by the API with the user's key and role.
  * The key lives only in this browser session's server-side state (never in a
    cache, URL, cookie or log).
  * Session expiry: idle for ARCHAD_SESSION_IDLE_MINUTES (default 15) -> logged out.
  * Logout clears the session state AND Streamlit's data cache.
  * The API address comes from ARCHAD_API_URL (server config). Users cannot
    change it, so the dashboard cannot be used to make requests elsewhere (SSRF).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from archad.data.loader import Case  # noqa: E402
from archad.data.preprocess import clean  # noqa: E402
from archad.utils.config import load_config, resolve  # noqa: E402

API_URL = os.environ.get("ARCHAD_API_URL", "http://127.0.0.1:8000")
IDLE_MINUTES = int(os.environ.get("ARCHAD_SESSION_IDLE_MINUTES", "15"))
TIMEOUT = httpx.Timeout(60.0, connect=5.0)

st.set_page_config(page_title="archad — microservice anomaly detection", layout="wide")


# ---------------------------------------------------------------- session handling
def logout(reason: str | None = None) -> None:
    st.session_state.clear()
    st.cache_data.clear()
    if reason:
        st.session_state["flash"] = reason


def api(method: str, path: str, **kw) -> httpx.Response:
    headers = {"X-API-Key": st.session_state["api_key"]}
    with httpx.Client(base_url=API_URL, timeout=TIMEOUT, follow_redirects=False) as c:
        return c.request(method, path, headers=headers, **kw)


def touch() -> None:
    now = time.time()
    last = st.session_state.get("last_active", now)
    if now - last > IDLE_MINUTES * 60:
        logout("Session expired after inactivity. Please log in again.")
        st.rerun()
    st.session_state["last_active"] = now


def login_view() -> None:
    st.title("archad — Architecture-aware anomaly detection")
    if msg := st.session_state.pop("flash", None):
        st.info(msg)
    with st.form("login"):
        key = st.text_input("API key", type="password")
        if st.form_submit_button("Log in") and key:
            try:
                with httpx.Client(base_url=API_URL, timeout=TIMEOUT) as c:
                    r = c.get("/v1/me", headers={"X-API-Key": key})
            except httpx.HTTPError:
                st.error("API is not reachable.")
                return
            if r.status_code == 200:
                st.session_state.update(api_key=key, user=r.json(), last_active=time.time())
                st.rerun()
            elif r.status_code == 429:
                st.error("Too many attempts — wait a minute.")
            else:
                st.error("Invalid API key.")


# ---------------------------------------------------------------- data helpers
@st.cache_data(show_spinner=False)
def load_case_index() -> pd.DataFrame:
    cfg = load_config()
    f = resolve(cfg["paths"]["processed"]) / "cases.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f)
    return df[df["split"].isin(["test", "generalisation"])]


def case_payload(row: pd.Series, minutes: int = 10) -> dict:
    """Raw metrics of a held-out case, cropped to +/- `minutes` around the fault."""
    case = Case(**{k: row[k] for k in Case.__dataclass_fields__ if k in row}
                | {"traces_path": None})
    path = resolve(case.metrics_path)
    if path.exists():
        df = clean(pd.read_csv(path), case.system)
    else:
        # raw benchmark not present (e.g. Docker without data/raw): use the cleaned, unscaled
        # copy written by preprocess.py
        cfg = load_config()
        cached = resolve(cfg["paths"]["processed"]) / "cases" / f"{case.case_id.replace('/', '__')}.raw.parquet"
        df = pd.read_parquet(cached).drop(columns=["label"])
    df = df[(df["time"] >= case.inject_time - minutes * 60) & (df["time"] < case.inject_time + minutes * 60)]
    return {"time": df["time"].astype(int).tolist(),
            "metrics": {c: df[c].astype(float).round(6).tolist() for c in df.columns if c != "time"}}


# ---------------------------------------------------------------- views
def results_view() -> None:
    r = api("GET", "/v1/results")
    if r.status_code != 200:
        st.error(f"Could not load results ({r.status_code}).")
        return
    data = r.json()
    st.subheader("Detection (test = RE1 held-out cases, generalisation = RE2)")
    st.dataframe(pd.DataFrame(data["detection"]), use_container_width=True)
    st.subheader("Root-cause localisation")
    st.dataframe(pd.DataFrame(data["rca"]), use_container_width=True)
    if data.get("final_rca"):
        st.subheader("Final experiments: GNN vs graph ablations (Avg@5, seed 42)")
        f = pd.DataFrame(data["final_rca"])
        f = f[~f["model"].str.endswith("+graph-rca")]
        st.dataframe(f.pivot_table(index=["split", "model"], columns="system", values="Avg@5").round(3),
                     use_container_width=True)
    if data.get("final_loso_rca"):
        st.subheader("Leave-one-system-out: Avg@5 on a system the model never saw")
        f = pd.DataFrame(data["final_loso_rca"])
        st.dataframe(f.pivot_table(index=["split", "model"], columns="system", values="Avg@5").round(3),
                     use_container_width=True)


def score_view() -> None:
    idx = load_case_index()
    if idx.empty:
        st.warning("No processed cases found. Run scripts/preprocess.py first.")
        return
    c1, c2, c3 = st.columns([1, 2, 1])
    system = c1.selectbox("System", sorted(idx["system"].unique()))
    sub = idx[idx["system"] == system]
    case_id = c2.selectbox("Held-out failure case", sub["case_id"].tolist())
    model = c3.selectbox("Model", ["gnn", "lstm-ae", "isolation-forest", "3-sigma"],
                         help="gnn = architecture-aware graph model (final); others = Milestone 2 models")
    use_inject = st.checkbox("Use the known fault time for root-cause ranking (RCAEval protocol)", value=False)
    row = sub.set_index("case_id").loc[case_id].copy()
    row["case_id"] = case_id
    if st.button("Score this case", type="primary"):
        payload = {"system": system, "model": model, **case_payload(row)}
        if use_inject:
            payload["inject_time"] = int(row["inject_time"])
        with st.spinner("Scoring…"):
            r = api("POST", "/v1/score", json=payload)
        if r.status_code != 200:
            st.error(f"API returned {r.status_code}: {r.json().get('detail')}")
            return
        # keep the result in this session so it survives Streamlit reruns (cleared on logout)
        st.session_state["last_score"] = {"key": (case_id, model, use_inject), "res": r.json(),
                                          "inject_time": int(row["inject_time"]), "root_cause": row["root_cause"]}
    last = st.session_state.get("last_score")
    if not last or last["key"] != (case_id, model, use_inject):
        return
    res = last["res"]
    t = np.array(res["time"]) - res["time"][0]
    chart = pd.DataFrame({"anomaly score": res["scores"], "threshold": res["threshold"]}, index=t)
    st.line_chart(chart, x_label="seconds since start", height=280)
    inj_s = last["inject_time"] - res["time"][0]
    a, b, c = st.columns(3)
    a.metric("Fault injected at", f"{inj_s} s")
    if res["first_alarm_time"]:
        alarm_s = res["first_alarm_time"] - res["time"][0]
        b.metric("First alarm", f"{alarm_s} s", delta=f"{alarm_s - inj_s:+d} s vs fault", delta_color="inverse")
    else:
        b.metric("First alarm", "none")
    c.metric("True root cause", last["root_cause"])
    st.subheader("Ranked root-cause services")
    rc = pd.DataFrame(res["root_causes"])
    if not rc.empty:
        rc.insert(0, "rank", range(1, len(rc) + 1))
        rc["correct"] = rc["service"] == last["root_cause"]
        st.dataframe(rc, use_container_width=True, hide_index=True)
    else:
        st.info("No alarm, so no root-cause ranking (tick the box to use the known fault time).")


def admin_view() -> None:
    k = api("GET", "/v1/admin/keys")
    a = api("GET", "/v1/admin/audit", params={"n": 200})
    if k.status_code == 200:
        st.subheader("API keys")
        st.dataframe(pd.DataFrame(k.json()["keys"]), use_container_width=True, hide_index=True)
    if a.status_code == 200:
        st.subheader("Audit log (latest 200)")
        st.dataframe(pd.DataFrame(a.json()["events"]).iloc[::-1], use_container_width=True, hide_index=True)


def main() -> None:
    if "api_key" not in st.session_state:
        login_view()
        return
    touch()
    user = st.session_state["user"]
    with st.sidebar:
        st.markdown(f"**{user['name']}** — role: `{user['role']}`")
        st.caption(f"Session ends after {IDLE_MINUTES} min of inactivity.")
        pages = ["Results"]
        if user["role"] in ("operator", "admin"):
            pages.append("Score a case")
        if user["role"] == "admin":
            pages.append("Admin")
        page = st.radio("Page", pages)
        if st.button("Log out"):
            logout("Logged out.")
            st.rerun()
    st.title(page)
    {"Results": results_view, "Score a case": score_view, "Admin": admin_view}[page]()


main()
