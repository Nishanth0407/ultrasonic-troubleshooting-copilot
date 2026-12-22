"""Educational ultrasonic simulator. All amplitudes are synthetic, not sensor data."""
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def simulate(distance_m=0.35, temperature_c=45.0, nominal_c=25.0,
             frequency_khz=40.0, pulse_count=12, ringdown_ms=1.5,
             echo_strength=0.8, noise=0.025, threshold=0.15):
    values = [distance_m, temperature_c, nominal_c, frequency_khz, pulse_count,
              ringdown_ms, echo_strength, noise, threshold]
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("All simulation inputs must be finite numbers.")
    if not (0.02 <= distance_m <= 4 and -20 <= temperature_c <= 60
            and -20 <= nominal_c <= 60 and 20 <= frequency_khz <= 100
            and 1 <= pulse_count <= 32 and int(pulse_count) == pulse_count
            and 0 <= ringdown_ms <= 5 and 0 <= echo_strength <= 1
            and 0 <= noise <= 0.2 and 0.01 <= threshold <= 1):
        raise ValueError("Input outside the educational simulator's operating range.")
    c = 331.0 + 0.6 * temperature_c
    c_nom = 331.0 + 0.6 * nominal_c
    tof_ms = 2000 * distance_m / c
    burst_ms = pulse_count / frequency_khz
    listen_ms = burst_ms + ringdown_ms
    minimum_m = c * listen_ms / 2000
    uncorrected_m = c_nom * tof_ms / 2000
    # Illustrative attenuation only: not a calibrated pressure or intensity model.
    peak = echo_strength / (1 + distance_m**2)
    blind = tof_ms < listen_ms
    status = ("Inside blind zone" if blind else
              "Below illustrative threshold" if peak < threshold else
              "Echo eligible for detection")
    # Time-domain synthetic burst + exponentially decaying ringing + echo packet.
    # Center the envelope at ToF; this model uses center arrival for gating.
    duration_ms = max(tof_ms + 1.5, listen_ms + 1.5, 4.0)
    fs_per_ms = 20 * frequency_khz
    t = np.linspace(0, duration_ms, int(duration_ms * fs_per_ms) + 1)
    carrier = np.sin(2*np.pi*frequency_khz*t)
    tau = max(ringdown_ms / 4, 0.01)
    ringing = np.where(t <= burst_ms, 1.0,
                       np.exp(-np.maximum(t-burst_ms, 0)/tau)) * carrier
    width = max(burst_ms / 3, 0.04)
    echo = peak * np.exp(-0.5*((t-tof_ms)/width)**2) * np.cos(2*np.pi*frequency_khz*(t-tof_ms))
    signal = ringing + echo + np.random.default_rng(42).normal(0, noise, len(t))
    return {
        "inputs": dict(zip(["distance_m","temperature_c","nominal_c","frequency_khz",
                            "pulse_count","ringdown_ms","echo_strength","noise","threshold"], values)),
        "speed_m_s": c, "tof_ms": tof_ms, "burst_ms": burst_ms,
        "listen_ms": listen_ms, "blind_distance_m": minimum_m,
        "uncorrected_m": uncorrected_m, "corrected_m": distance_m,
        "error_cm": 100*(uncorrected_m-distance_m), "echo_peak": peak,
        "status": status, "blind": blind, "time_ms": t, "signal": signal,
        "echo": echo, "ringing": ringing,
    }

def simulation_summary(r):
    """Plain-text handoff; never present a simulation as a measurement."""
    i = r["inputs"]
    return (f"Educational simulation (not measured hardware data): "
            f"target {i['distance_m']:.3f} m; air {i['temperature_c']:.1f} °C; "
            f"nominal {i['nominal_c']:.1f} °C; {i['frequency_khz']:.1f} kHz, "
            f"{int(i['pulse_count'])} pulses, assumed ring-down {i['ringdown_ms']:.2f} ms. "
            f"Calculated round-trip ToF {r['tof_ms']:.3f} ms; "
            f"modeled minimum range {r['blind_distance_m']:.3f} m; "
            f"uncorrected error {r['error_cm']:+.2f} cm. "
            f"Normalized echo peak {r['echo_peak']:.3f}, threshold {i['threshold']:.2f}; "
            f"status: {r['status']}. Please recommend physical checks to verify this hypothesis.")

def temperature_curve(r):
    """Hold physical target distance constant while temperature changes."""
    i = r["inputs"]
    ts = np.linspace(-20, 60, 161)
    measured = i["distance_m"] * (331 + .6*i["nominal_c"]) / (331 + .6*ts)
    return pd.DataFrame({"Temperature (°C)": ts,
                         "Uncorrected error (cm)": 100*(measured-i["distance_m"]),
                         "Corrected error (cm)": np.zeros_like(ts)})

def reflection_table(impedance_df, medium):
    """Ideal normal-incidence intensity reflection at a lossless boundary."""
    table = impedance_df.copy()
    z = table.loc[table["material"] == medium, "acoustic_impedance_rayl"]
    if len(z) != 1 or (table["acoustic_impedance_rayl"] <= 0).any():
        raise ValueError("Select a material with positive acoustic impedance.")
    z1 = float(z.iloc[0])
    table["Reflection (%)"] = 100*((table["acoustic_impedance_rayl"]-z1) /
                                   (table["acoustic_impedance_rayl"]+z1))**2
    return table

def make_figure(r):
    """Return a fresh, labeled dashboard figure without modifying global styles."""
    i = r["inputs"]
    temp = temperature_curve(r)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    ax = axes[0,0]
    ax.plot(r["time_ms"], r["signal"], color="#177f92", lw=.65, label="Synthetic receive trace")
    ax.plot(r["time_ms"], r["echo"], color="#e28b38", alpha=.85, lw=.85, label="Echo component")
    ax.axvspan(0, r["listen_ms"], color="#c44f57", alpha=.16, label="Transmit / assumed dead time")
    ax.axvline(r["tof_ms"], color="#223b61", ls=":", label="Target echo center")
    ax.axhline(i["threshold"], color="#777", ls="--", lw=.8)
    ax.axhline(-i["threshold"], color="#777", ls="--", lw=.8, label="Illustrative threshold")
    ax.set(title="Simulated ultrasonic signal", xlabel="Time (ms)", ylabel="Normalized amplitude")
    ax.legend(loc="upper right", fontsize=7)
    ax = axes[0,1]
    ax.axvspan(0, r["blind_distance_m"], alpha=.23, color="#c44f57", label="Modeled blind zone")
    ax.axvline(r["blind_distance_m"], color="#c44f57", ls="--")
    ax.scatter([0, i["distance_m"]], [0, 0], s=[110, 140], marker="s",
               c=["#177f92", "#e28b38"], zorder=3)
    ax.annotate("Sensor", (0,0), xytext=(4,15), textcoords="offset points")
    ax.annotate(f"Target {i['distance_m']:.2f} m", (i["distance_m"],0),
                xytext=(0,-24), textcoords="offset points", ha="center")
    ax.set(xlim=(-.02, max(i["distance_m"], r["blind_distance_m"], .25)*1.25),
           ylim=(-1,1), yticks=[], xlabel="Distance (m)", title="Detection range geometry")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1,0]
    ax.plot(temp.iloc[:,0], temp.iloc[:,1], color="#e28b38", label="Fixed nominal speed")
    ax.plot(temp.iloc[:,0], temp.iloc[:,2], color="#177f92", label="Temperature corrected")
    ax.scatter([i["temperature_c"]], [r["error_cm"]], color="#223b61", zorder=3)
    ax.set(title="Temperature compensation", xlabel="Actual temperature (°C)", ylabel="Distance error (cm)")
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    ax = axes[1,1]
    pulses = np.arange(1,33)
    blind_cm = r["speed_m_s"]*(pulses/i["frequency_khz"]+i["ringdown_ms"])/20
    ax.plot(pulses, blind_cm, color="#177f92", label="Assumed constant ring-down")
    ax.scatter([i["pulse_count"]], [r["blind_distance_m"]*100], color="#e28b38", zorder=3)
    ax.axhline(i["distance_m"]*100, ls="--", color="#777", label="Target distance")
    ax.set(title="Pulse count vs. modeled minimum range", xlabel="Pulse count", ylabel="Minimum range (cm)")
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    return fig

def reflection_figure(table, medium):
    tab = table.sort_values("Reflection (%)")
    fig, ax = plt.subplots(figsize=(9,4.5), constrained_layout=True)
    ax.barh(tab["material"], tab["Reflection (%)"], color="#177f92")
    ax.set(xlim=(0,100), xlabel="Ideal reflected intensity (%)",
           title=f"Normal-incidence boundary: {medium} → target")
    ax.grid(axis="x", alpha=.2)
    return fig
