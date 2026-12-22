"""Gradio interface sharing the simulation and AI backend."""
import os
import gradio as gr
import tus_echo as te
from dashboard_common import load_project, classification_evaluation, diagnose_simulation, format_report
from sensor_simulation import simulate, make_figure, reflection_table, reflection_figure, simulation_summary

project = load_project()
kb, impedance, rules, scenarios, index = project
materials = impedance["material"].tolist()
keys = ["distance_m","temperature_c","nominal_c","frequency_khz","pulse_count",
        "ringdown_ms","echo_strength","noise","threshold"]

def settings_from(values):
    return dict(zip(keys, values))

def simulation_ui(*values):
    r = simulate(**settings_from(values))
    return simulation_summary(r), make_figure(r)

def reflection_ui(medium, target):
    table = reflection_table(impedance, medium)
    pct = table.loc[table["material"]==target, "Reflection (%)"].iloc[0]
    return f"Ideal intensity reflection: {pct:.4f}% (not actual received echo strength)", reflection_figure(table, medium)

def ai_ui(problem, attach, attach_material, attach_measured, measured_context, medium, target, *values):
    try:
        report = diagnose_simulation(problem, settings_from(values) if attach else None,
                                    project, medium if attach_material else None,
                                    target if attach_material else None,
                                    measured_context=measured_context if attach_measured else None)
        return format_report(report)
    except Exception as exc:
        raise gr.Error(str(exc))

try:
    tus_catalog = te.catalog()
    tus_error = None
except Exception as exc:
    tus_catalog = None
    tus_error = str(exc)

def real_ui(sample_id, channel, gain_db, threshold, gate_start, gate_end):
    try:
        row=tus_catalog.loc[tus_catalog.sample_id==sample_id].iloc[0]
        record=te.read_record(te.archive_path(),row)
        duration=len(record["pcm"])*1000/record["fs"]
        analysis=te.analyse(record,channel=int(channel)-1,gain_db=gain_db,threshold=threshold,
                            gate_start_ms=gate_start,gate_end_ms=min(gate_end,duration))
        summary=te.measured_summary(analysis)
        return summary,te.make_measured_figure(analysis),te.depth_figure(record),summary
    except Exception as exc:
        raise gr.Error(str(exc))

with gr.Blocks(title="Ultrasonic Troubleshooting Copilot") as demo:
    gr.Markdown("# Ultrasonic Design Troubleshooting Copilot")
    measured_state=gr.State("")
    with gr.Tab("TUS-Echo recordings"):
        gr.Markdown("Recorded room chirps, measured waveform and offline gain/threshold replay. Recording timestamps are not calibrated ToF.")
        if tus_catalog is not None:
            with gr.Row():
                sample=gr.Dropdown(tus_catalog.sample_id.tolist(),value=tus_catalog.sample_id.iloc[0],label="Recording")
                mic=gr.Dropdown([1,2,3,4],value=1,label="Microphone")
                real_gain=gr.Slider(-24,24,0,step=1,label="Offline digital gain (dB)")
                real_threshold=gr.Slider(.0001,.1,.005,step=.0001,label="Threshold (FS)")
            with gr.Row():
                gate_start=gr.Number(value=0,label="Start gate (ms)")
                gate_end=gr.Number(value=999.7,label="End gate (ms)")
            real_run=gr.Button("Analyse recording",variant="primary")
            real_summary=gr.Markdown()
            real_plot=gr.Plot()
            depth_plot=gr.Plot()
            real_inputs=[sample,mic,real_gain,real_threshold,gate_start,gate_end]
            real_outputs=[real_summary,real_plot,depth_plot,measured_state]
            real_run.click(real_ui,inputs=real_inputs,outputs=real_outputs)
            demo.load(real_ui,inputs=real_inputs,outputs=real_outputs)
        else:
            gr.Markdown("Dataset unavailable. Complete notebook dataset setup. " + tus_error)
    with gr.Tab("Physics simulation"):
        gr.Markdown("Educational synthetic waveform; assumptions are not hardware measurements.")
        with gr.Row():
            with gr.Column():
                distance = gr.Slider(.02,4,.35,step=.01,label="Target distance (m)")
                temp = gr.Slider(-20,60,45,label="Actual air temperature (°C)")
                nominal = gr.Slider(-20,60,25,label="Nominal temperature (°C)")
                freq = gr.Slider(20,100,40,label="Frequency (kHz)")
                pulses = gr.Slider(1,32,12,step=1,label="Pulse count")
            with gr.Column():
                ringdown = gr.Slider(0,5,1.5,step=.1,label="Assumed ring-down (ms)")
                strength = gr.Slider(0,1,.8,step=.01,label="Assumed echo strength")
                noise = gr.Slider(0,.2,.025,step=.005,label="Synthetic noise")
                threshold = gr.Slider(.01,1,.15,step=.01,label="Illustrative threshold")
        inputs=[distance,temp,nominal,freq,pulses,ringdown,strength,noise,threshold]
        run = gr.Button("Simulate",variant="primary")
        summary = gr.Markdown()
        chart = gr.Plot()
        run.click(simulation_ui, inputs=inputs, outputs=[summary,chart])
        demo.load(simulation_ui, inputs=inputs, outputs=[summary,chart])
        gr.Markdown("### Ideal acoustic reflection")
        medium = gr.Dropdown(materials,value=materials[0],label="Transmission medium")
        target = gr.Dropdown(materials,value="Steel",label="Target material")
        compare = gr.Button("Compare materials")
        reflect_summary = gr.Markdown()
        reflect_chart = gr.Plot()
        compare.click(reflection_ui, inputs=[medium,target],outputs=[reflect_summary,reflect_chart])
    with gr.Tab("AI diagnosis"):
        gr.Markdown("AI diagnosis requires a ready Qwen GPU model server. Simulation is independent.")
        problem = gr.Textbox(label="Problem description",lines=4,value="My ultrasonic sensor cannot detect nearby objects after increasing transmit pulses.")
        attach=gr.Checkbox(label="Include synthetic simulation parameters")
        attach_mat=gr.Checkbox(label="Include selected impedance materials")
        attach_measured=gr.Checkbox(label="Include last analysed TUS-Echo recording features",interactive=tus_catalog is not None)
        diagnose=gr.Button("Run Qwen diagnosis",variant="primary")
        report=gr.Markdown()
        diagnose.click(ai_ui,inputs=[problem,attach,attach_mat,attach_measured,measured_state,medium,target,*inputs],outputs=report)
    with gr.Tab("Knowledge base"):
        gr.Markdown("Original team datasets; document citations require source verification.")
        gr.Dataframe(kb,interactive=False)
        gr.Dataframe(impedance,interactive=False)
        gr.Dataframe(rules,interactive=False)
        gr.Dataframe(scenarios,interactive=False)
    with gr.Tab("Validation"):
        frame=classification_evaluation(scenarios,index)
        gr.Markdown(f"Category classification only: {frame.correct.mean():.1%} ({int(frame.correct.sum())}/{len(frame)} matched). Not AI or hardware accuracy.")
        gr.Dataframe(frame,interactive=False)
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",server_port=7860,share=False,show_error=True)
