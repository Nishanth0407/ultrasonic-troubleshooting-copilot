"""Streamlit dashboard: physics lab, AI diagnosis, references and evaluation."""
import json
from datetime import datetime
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import tus_echo as te
from sensor_simulation import simulate, make_figure, reflection_table, reflection_figure, simulation_summary
from dashboard_common import load_project, model_ready, classification_evaluation, diagnose_simulation, format_report, build_excel_workbook

st.set_page_config(page_title="Ultrasonic Troubleshooting Copilot", page_icon="🔊", layout="wide")

@st.cache_resource
def project_data():
    return load_project()

kb, impedance, rules, scenarios, index = project = project_data()
ready = model_ready()
with st.sidebar:
    st.header("System status")
    if ready:
        st.success("Qwen GPU model connected")
    else:
        st.warning("Qwen offline · analysis only")
    st.caption(f"Retrieval: {index['search_backend']}")
    st.metric("Knowledge entries", len(kb))
    st.metric("Problem categories", kb["category"].nunique())
    st.metric("Test scenarios", len(scenarios))
    if st.button("Refresh model status"):
        st.rerun()

st.title("Ultrasonic Design Troubleshooting Copilot")
st.caption("Interactive sensor analysis and evidence-supported AI troubleshooting")
measured, lab, diagnose, knowledge, evaluation, about = st.tabs(
    ["TUS-Echo recordings", "Physics simulation", "AI diagnosis", "Knowledge base", "Validation", "About"])

@st.cache_data(show_spinner=False)
def get_tus_catalog(path, stamp):
    return te.catalog(path)

@st.cache_data(show_spinner=False, max_entries=6)
def get_tus_record(path, stamp, row):
    return te.read_record(path, row)

measured_context = None
with measured:
    st.header("Measured ultrasonic signal lab")
    st.caption("TUS-Echo · real 20–48 kHz chirp recordings · four microphones")
    p = te.archive_path()
    if not p.is_file():
        st.warning("The official TUS-Echo archive is not present. Complete the notebook's dataset setup, then refresh.")
        st.markdown(f"[Download TUS-Echo archive]({te.DOWNLOAD_URL})")
    else:
        try:
            table = get_tus_catalog(str(p), p.stat().st_mtime_ns)
            st.caption(f"{len(table):,} paired ultrasonic recordings available. Select a recording and microphone.")
            a1, a2, a3 = st.columns(3)
            with a1:
                sample_id = st.selectbox("Recording ID", table.sample_id.tolist())
            with a2:
                channel = st.selectbox("Microphone", [1,2,3,4])
            with a3:
                gain_db = st.slider("Offline digital gain (dB)", -24.,24.,0.,1.)
            row = table.loc[table.sample_id==sample_id].iloc[0].to_dict()
            record = get_tus_record(str(p), p.stat().st_mtime_ns, row)
            duration = len(record["pcm"])*1000/record["fs"]
            b1,b2=st.columns(2)
            with b1:
                measured_threshold=st.slider("Replay envelope threshold (full scale)", .0001,.1,.005,.0001,format="%.4f")
            with b2:
                gate_start,gate_end=st.slider("Replay time gate (ms)", 0.,float(round(duration,3)-.001),
                                             (0.,float(round(duration,3)-.001)),1.)
            if gate_end<=gate_start:
                st.error("Select a nonempty time gate.")
            else:
                analysis=te.analyse(record,channel=channel-1,gain_db=gain_db,threshold=measured_threshold,
                                    gate_start_ms=gate_start,gate_end_ms=gate_end)
                m=analysis["metrics"]
                measured_context=te.measured_summary(analysis)
                k=st.columns(4)
                k[0].metric("Sampling rate",f"{m['sample_rate_hz']/1000:g} kHz")
                k[1].metric("Dominant band frequency",f"{m['dominant_frequency_khz']:.2f} kHz")
                k[2].metric("Measured envelope peak",f"{m['measured_envelope_peak_fs']:.4f} FS")
                k[3].metric("Replay threshold segments",m["above_threshold_segments"])
                st.caption("Gain, gate and threshold modify analysis of an existing recording; they do not change physical acquisition. Crossings are not individual objects or calibrated round-trip ToF.")
                fig=te.make_measured_figure(analysis);st.pyplot(fig);plt.close(fig)
                with st.expander("Paired depth map and recorded signal metrics"):
                    st.caption("Depth is displayed in stored source units; no unverified conversion to metres is applied.")
                    fig=te.depth_figure(record);st.pyplot(fig);plt.close(fig)
                    st.json(m)
                st.download_button("Download processed measured waveform CSV",te.waveform_csv(analysis).to_csv(index=False),
                                   f"tus_echo_{sample_id}_ch{channel}.csv","text/csv")
                st.download_button("Download measured features CSV",pd.DataFrame([m]).to_csv(index=False),
                                   f"tus_features_{sample_id}_ch{channel}.csv","text/csv")
            st.markdown(f"[Official dataset and provenance]({te.SOURCE})")
        except Exception as exc:
            st.error(f"TUS-Echo loading or analysis failed: {exc}")

with lab:
    st.header("Ultrasonic signal lab")
    st.info("Educational simulation only. Ring-down and echo strength are assumed inputs; waveforms are synthetic.")
    a,b,c = st.columns(3)
    with a:
        distance_m = st.slider("Target distance (m)", 0.02, 4.0, 0.35, 0.01)
        temperature_c = st.slider("Actual air temperature (°C)", -20., 60., 45.)
        nominal_c = st.slider("Nominal calibration temperature (°C)", -20., 60., 25.)
    with b:
        frequency_khz = st.slider("Frequency (kHz)", 20., 100., 40.)
        pulse_count = st.slider("Transmit pulse count", 1, 32, 12)
        ringdown_ms = st.slider("Assumed ring-down (ms)", 0., 5., 1.5, 0.1)
    with c:
        echo_strength = st.slider("Assumed target echo strength", 0., 1., 0.8, 0.01)
        noise = st.slider("Synthetic noise amplitude", 0., 0.2, 0.025, 0.005)
        threshold = st.slider("Illustrative detection threshold", 0.01, 1., 0.15, 0.01)
    settings = dict(distance_m=distance_m, temperature_c=temperature_c, nominal_c=nominal_c,
                    frequency_khz=frequency_khz, pulse_count=pulse_count, ringdown_ms=ringdown_ms,
                    echo_strength=echo_strength, noise=noise, threshold=threshold)
    r = simulate(**settings)
    k = st.columns(4)
    k[0].metric("Time of flight", f"{r['tof_ms']:.3f} ms")
    k[1].metric("Modeled minimum range", f"{r['blind_distance_m']*100:.1f} cm")
    k[2].metric("Fixed-speed error", f"{r['error_cm']:+.2f} cm")
    k[3].metric("Ideal corrected distance", f"{r['corrected_m']:.2f} m")
    if r["status"] == "Echo eligible for detection":
        st.success(r["status"])
    else:
        st.warning(r["status"])
    st.caption("Eligibility uses echo-center arrival and noiseless peak, not a validated detector. Temperature correction assumes perfect temperature and ToF.")
    fig = make_figure(r); st.pyplot(fig); plt.close(fig)
    st.subheader("Acoustic impedance comparison")
    a,b = st.columns(2)
    with a: medium = st.selectbox("Transmission medium", impedance["material"].tolist(), index=0)
    with b: target = st.selectbox("Target material", impedance["material"].tolist(), index=7)
    reflected = reflection_table(impedance, medium)
    percent = reflected.loc[reflected["material"]==target, "Reflection (%)"].iloc[0]
    st.metric("Ideal intensity reflection", f"{percent:.4f}%")
    fig = reflection_figure(reflected, medium); st.pyplot(fig); plt.close(fig)
    st.caption("Lossless, planar, normal incidence only. Actual echo also depends on angle, absorption, scattering, beam and receiver sensitivity. Independent from the assumed waveform strength.")
    st.download_button("Download simulated waveform CSV",
                       pd.DataFrame({"time_ms":r["time_ms"], "signal":r["signal"], "echo":r["echo"]}).to_csv(index=False),
                       "simulated_echo.csv", "text/csv")

with diagnose:
    st.header("Diagnose a sensor problem")
    problem = st.text_area("Describe the observed problem or simulated scenario",
                           value="My ultrasonic sensor cannot detect nearby objects after increasing the transmit pulse count.",
                           height=100)
    attach = st.checkbox("Include current simulation parameters (synthetic, not measured)")
    attach_material = st.checkbox("Include selected acoustic materials")
    attach_measured = st.checkbox("Include selected TUS-Echo recording features and offline replay", disabled=measured_context is None)
    if attach_measured and measured_context:
        with st.expander("Measured recording context sent to Qwen"):
            st.write(measured_context)
    manual = {}
    with st.expander("Known hardware parameters (optional)"):
        a,b,c = st.columns(3)
        with a:
            known_temp = st.checkbox("Provide measured temperature")
            measured_temp = st.number_input("Measured air temperature (°C)", -20., 60., 25.)
            if known_temp and not attach: manual["temperature_c"] = measured_temp
            known_tof = st.checkbox("Provide measured echo time")
            measured_tof = st.number_input("Round-trip echo time (ms)", 0.001, 1000., 11.2, format="%.3f")
            if known_tof and not attach: manual["echo_time_s"] = measured_tof / 1000
        with b:
            topology = st.selectbox("Transducer structure", ["unknown", "open_structure", "closed_structure"])
            if topology != "unknown": manual["topology"] = topology
            ringing = st.selectbox("Observed ringing", ["unknown", "short", "moderate", "long"])
            if ringing != "unknown": manual["ringing_behaviour"] = ringing
        with c:
            known_pulses = st.checkbox("Provide transmit pulse count")
            manual_pulses = st.number_input("Measured/configured pulse count", 1, 128, 12)
            if known_pulses and not attach: manual["pulse_count"] = int(manual_pulses)
    if attach:
        st.caption("Simulation replaces measured temperature, echo time and pulse count for this AI request.")
        st.caption(simulation_summary(r))
    if not ready:
        st.warning("AI diagnosis needs the Qwen model server. Run the notebook's GPU setup and startup sections.")

    if "diagnostic_history" not in st.session_state:
        st.session_state["diagnostic_history"] = []

    if st.button("Run AI diagnosis", type="primary", disabled=not ready):
        st.session_state.pop("diagnostic_result", None)
        try:
            with st.spinner("Retrieving evidence and requesting Qwen analysis..."):
                result = diagnose_simulation(
                    problem, settings if attach else None, project,
                    medium if attach_material else None, target if attach_material else None, manual=manual,
                    measured_context=measured_context if attach_measured else None)
                result["_timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state["diagnostic_result"] = result
                st.session_state["diagnostic_history"].append(result)
        except Exception as exc:
            st.error(f"Diagnosis could not complete: {exc}")

    report = st.session_state.get("diagnostic_result")
    if report:
        st.caption("Last submitted diagnosis: " + report["problem_text"])
        a,b = st.columns(2)
        a.metric("Predicted category", report["category"])
        b.metric("Retrieval support (heuristic)", report["decision"]["confidence"])
        st.subheader("Root-cause hypothesis"); st.write(report["root_cause_text"])
        st.subheader("AI-suggested actions"); st.write(report["actions_text"])
        st.subheader("Engineering checklist")
        for action in report["recommended_actions"]:
            st.markdown("- " + action)
        st.subheader("Suggested first action"); st.write(report["decision"]["rationale"])
        with st.expander("Input parameters and calculations"):
            st.json(report["parameters"]); st.json(report["calculations"])
        with st.expander("Retrieved references — source citations not independently verified"):
            for e in report["evidence"]:
                st.markdown(f"**{e['doc_id']} | section {e['section']} | page {e['page']}**")
                st.caption(f"Similarity {e['similarity']:.3f}")
                st.write(e["text"])

    history = st.session_state["diagnostic_history"]
    st.divider()
    st.subheader(f"Diagnosis history this session ({len(history)} scenario{'s' if len(history) != 1 else ''})")
    if history:
        hist_table = pd.DataFrame([{
            "#": i + 1, "Timestamp": h.get("_timestamp", ""),
            "Problem": h["problem_text"][:80] + ("…" if len(h["problem_text"]) > 80 else ""),
            "Category": h["category"], "Confidence": h["decision"]["confidence"],
        } for i, h in enumerate(history)])
        st.dataframe(hist_table, hide_index=True, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download Excel diagnostic report (all scenarios)",
                build_excel_workbook(history),
                "diagnostic_report.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with c2:
            if st.button("Clear diagnosis history"):
                st.session_state["diagnostic_history"] = []
                st.rerun()
    else:
        st.caption("Run a diagnosis above to start building the exportable report.")

with knowledge:
    st.subheader("Reference datasets")
    st.caption("Original team datasets. Verify document identifiers, sections and page numbers against source PDFs before submission.")
    st.dataframe(kb, hide_index=True, use_container_width=True)
    st.subheader("Acoustic impedance"); st.dataframe(impedance, hide_index=True)
    st.subheader("Blind-zone guidance"); st.dataframe(rules, hide_index=True)
    st.subheader("Problem scenarios"); st.dataframe(scenarios, hide_index=True)

with evaluation:
    st.subheader("Category classification validation")
    frame = classification_evaluation(scenarios, index)
    st.metric("Category accuracy on supplied scenarios", f"{frame.correct.mean():.1%}",
              f"{int(frame.correct.sum())}/{len(frame)} matched")
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.caption("This evaluates only category labels on eight supplied scenarios. It does not establish AI diagnostic accuracy or real-world performance.")
    st.download_button("Download evaluation CSV", frame.to_csv(index=False), "category_evaluation.csv", "text/csv")

with about:
    st.markdown("""
**Workflow:** describe a problem → classify with TF-IDF/SVD → retrieve entries with FAISS (or exact NumPy search) → run applicable calculations → Qwen reasoning → review a proposed remedy.

**Measured evidence:** TUS-Echo waveform, filtered envelope, PSD, spectrogram, synchronized depth map, and offline processing replay.

**Simulation:** time-of-flight, temperature correction, pulse duration + user-supplied ring-down, synthetic receive traces, and ideal impedance reflection.

**Validation:** physics tests and category evaluation are independent of the LLM. AI recommendations require engineering review and physical testing. Qwen remains mandatory for AI diagnosis; there is no rule-only AI answer.
""")
