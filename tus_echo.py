"""Read and analyse real TUS-Echo ultrasonic recordings without extracting the ZIP.

Source: https://github.com/junpeihonma/TUS-Echo
Official archive: https://drive.google.com/file/d/19CAulAIiubRmaWwnkzwRF34ldUK06VJ3/view
Inspected release contains dataset_20k_48k.csv and paired WAV/depth files.
No transmit timing or temperature ground truth is assumed.
"""
from pathlib import Path, PurePosixPath
import csv, io, os, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, hilbert, welch, spectrogram
from scipy.ndimage import uniform_filter1d

SOURCE = "https://github.com/junpeihonma/TUS-Echo"
DRIVE_ID = "19CAulAIiubRmaWwnkzwRF34ldUK06VJ3"
DOWNLOAD_URL = f"https://drive.google.com/file/d/{DRIVE_ID}/view"
DEFAULT_ARCHIVE = Path(__file__).resolve().parent / "data" / "TUS-Echo.zip"

def archive_path():
    return Path(os.environ.get("TUS_ARCHIVE_PATH", str(DEFAULT_ARCHIVE))).expanduser()

def _member_names(z):
    """Resolve the inspected archive, including an optional enclosing folder."""
    index = {}
    for name in z.namelist():
        p = PurePosixPath(name)
        if name.endswith("/"):
            continue
        if p.name == "dataset_20k_48k.csv":
            key = p.name
        elif len(p.parts) >= 2:
            key = "/".join(p.parts[-2:])
        else:
            key = p.name
        if key in index:
            raise ValueError(f"Archive has ambiguous member {key}")
        index[key] = name
    return index

def _manifest_key(value):
    p = PurePosixPath(value.strip())
    return "/".join(p.parts[-2:])

def catalog(path=None):
    """Read the official headerless four-column ultrasonic manifest."""
    path = Path(path) if path else archive_path()
    if not path.is_file():
        raise FileNotFoundError(f"TUS-Echo.zip not found at {path}. Download the official archive: {DOWNLOAD_URL}")
    with zipfile.ZipFile(path) as z:
        index = _member_names(z)
        key = "dataset_20k_48k.csv"
        if key not in index:
            raise ValueError("Not the expected official TUS-Echo archive: ultrasonic manifest missing.")
        rows = []
        for row in csv.reader(io.StringIO(z.read(index[key]).decode("utf-8-sig"))):
            if not row:
                continue
            if len(row) != 4:
                raise ValueError("Unexpected TUS-Echo ultrasonic manifest format.")
            audio, depth, rgb, color_depth = map(_manifest_key, row)
            if not audio.startswith("audio_20k_48k/") or not audio.endswith(".wav"):
                raise ValueError("Manifest contains non-ultrasonic audio.")
            if not all(x in index for x in [audio, depth, rgb, color_depth]):
                raise ValueError(f"Missing paired file for {audio}")
            sample = PurePosixPath(audio).stem
            if any(PurePosixPath(x).stem != sample for x in [depth,rgb,color_depth]):
                raise ValueError(f"Unpaired record {sample}")
            rows.append({"sample_id":sample,"audio":index[audio],"depth":index[depth],
                         "rgb":index[rgb],"color_depth":index[color_depth]})
    frame = pd.DataFrame(rows)
    if frame.empty or frame.sample_id.duplicated().any():
        raise ValueError("Empty or duplicate TUS-Echo manifest.")
    return frame

def ensure_archive(path=None, download=False):
    """Use an existing official ZIP, or download it once with gdown."""
    path = Path(path) if path else archive_path()
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Place the official ZIP at {path}")
        import gdown
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        print("Downloading the ~1.5 GB official TUS-Echo archive. Keep this runtime connected.")
        result = gdown.download(id=DRIVE_ID, output=str(tmp), quiet=False)
        if not result or not zipfile.is_zipfile(tmp):
            raise RuntimeError(f"Download failed or was incomplete. Download manually from {DOWNLOAD_URL} and set TUS_ARCHIVE_PATH.")
        catalog(tmp)  # Validate the manifest before publishing the file.
        tmp.replace(path)
    catalog(path)
    return path.resolve()

def read_record(path, record, include_depth=True):
    """Return real PCM samples and optional paired depth array."""
    with zipfile.ZipFile(path) as z:
        fs, raw = wavfile.read(io.BytesIO(z.read(record["audio"])))
        if raw.ndim != 2 or raw.shape[1] != 4 or fs != 96000 or raw.dtype != np.int16:
            raise ValueError(f"Unexpected recording layout: {fs} Hz, {raw.shape}, {raw.dtype}")
        if raw.shape[0] < fs//2:
            raise ValueError("Recording is unexpectedly short.")
        depth = np.load(io.BytesIO(z.read(record["depth"])),allow_pickle=False) if include_depth else None
        if depth is not None and (depth.ndim != 2 or not np.isfinite(depth).any()):
            raise ValueError("Expected a two-dimensional numeric depth map.")
    return {"sample_id":str(record["sample_id"]), "fs":int(fs), "pcm":raw,
            "depth":depth, "audio_member":str(record["audio"]), "source":SOURCE}

def analyse(record, channel=0, gain_db=0., threshold=.005, gate_start_ms=0.,
            gate_end_ms=None, smooth_ms=.25):
    """Features from measured samples + offline gain/threshold/gate replay."""
    raw=record["pcm"]
    fs=record["fs"]
    if int(channel) != channel or not 0 <= channel < raw.shape[1]:
        raise ValueError("Channel must be 0–3.")
    if not -24 <= gain_db <= 24 or not 0 < threshold <= 1 or not .05 <= smooth_ms <= 10:
        raise ValueError("Gain, threshold or smoothing outside supported range.")
    duration_ms = 1000*len(raw)/fs
    gate_end_ms = duration_ms if gate_end_ms is None else float(gate_end_ms)
    if not 0 <= gate_start_ms < gate_end_ms <= duration_ms+1e-7:
        raise ValueError(f"Choose a nonempty gate inside the {duration_ms:.3f} ms recording.")
    x=raw[:,int(channel)].astype(np.float64)/32768.0
    t=1000*np.arange(len(x))/fs
    # Keep the passband below the 48 kHz Nyquist limit.
    y=sosfiltfilt(butter(4,[20000,47000],btype="bandpass",fs=fs,output="sos"),x)
    envelope=uniform_filter1d(np.abs(hilbert(y)),size=max(1,round(fs*smooth_ms/1000)))
    replay=envelope * 10**(gain_db/20)
    gate=(t>=gate_start_ms)&(t<gate_end_ms)
    if not np.any(gate):
        raise ValueError("Gate does not contain a sampled time point.")
    mask=(replay>=threshold)&gate
    rising=np.flatnonzero(mask & ~np.r_[False,mask[:-1]])
    f,p=welch(x,fs,nperseg=4096)
    band=(f>=20000)&(f<=47000)
    dominant=float(f[band][np.argmax(p[band])])
    total=float(p.sum())
    metrics={
        "sample_id":record["sample_id"],"channel":int(channel)+1,"sample_rate_hz":int(fs),
        "duration_ms":float(duration_ms),"sample_count":int(len(x)),
        "raw_peak_fs":float(np.max(np.abs(x))),"raw_rms_fs":float(np.sqrt(np.mean(x*x))),
        "ultrasonic_rms_fs":float(np.sqrt(np.mean(y*y))),
        "ultrasonic_band_power_fraction":float(p[band].sum()/total) if total else 0.,
        "dominant_frequency_khz":dominant/1000,
        "measured_envelope_peak_fs":float(max(envelope)),
        "replay_peak_in_gate_fs":float(max(replay[gate])),
        "gain_db":float(gain_db),"threshold_fs":float(threshold),
        "gate_start_ms":float(gate_start_ms),"gate_end_ms":float(gate_end_ms),
        "above_threshold_segments":int(len(rising)),
        "first_crossing_record_time_ms":float(t[rising[0]]) if len(rising) else None,
        "above_threshold_fraction_of_gate":float(mask.sum()/gate.sum()),
    }
    return {"metrics":metrics,"time_ms":t,"raw":x,"filtered":y,"envelope":envelope,
            "replay":replay,"gate":gate,"crossings":rising,
            "frequency_hz":f,"psd":p,"record":record}

def measured_summary(a):
    m=a["metrics"]
    first=m["first_crossing_record_time_ms"]
    return (f"TUS-Echo recorded ultrasonic WAV {m['sample_id']}, microphone {m['channel']}; "
            f"{m['sample_rate_hz']} Hz, {m['sample_count']} samples. "
            f"Measured raw RMS {m['raw_rms_fs']:.5f} FS, filtered ultrasonic RMS {m['ultrasonic_rms_fs']:.5f} FS, "
            f"dominant 20–47 kHz frequency {m['dominant_frequency_khz']:.2f} kHz, "
            f"measured smoothed envelope peak {m['measured_envelope_peak_fs']:.5f} FS. "
            f"Offline replay only: digital gain {m['gain_db']:+.1f} dB, threshold {m['threshold_fs']:.5f} FS, "
            f"gate {m['gate_start_ms']:.1f}–{m['gate_end_ms']:.1f} ms, "
            f"{m['above_threshold_segments']} above-threshold segments; "
            f"first crossing {'none' if first is None else f'{first:.3f} ms from recording start'}. "
            "No calibrated transmit start, hardware gain, physical ToF, temperature, or fault label was established. "
            "This is evidence from a room chirp recording, not proof of a sensor defect or a calibrated distance.")

def make_measured_figure(a):
    m=a["metrics"]; t=a["time_ms"]; fs=m["sample_rate_hz"]
    fig,axs=plt.subplots(2,2,figsize=(13,7.8),constrained_layout=True)
    ax=axs[0,0]
    ax.plot(t,a["raw"],color="#177f92",lw=.55)
    ax.set(title="Real recorded waveform",xlabel="Recording time (ms)",ylabel="Amplitude (FS)")
    ax=axs[0,1]
    ax.plot(t,a["envelope"],color="#177f92",lw=1,label="Measured band envelope")
    if m["gain_db"]!=0:
        ax.plot(t,a["replay"],color="#e28b38",lw=1,label="Digital-gain replay")
    else:
        ax.plot([],[],color="#e28b38",label="Replay = measured envelope (0 dB)")
    ax.axhline(m["threshold_fs"],color="#bf515b",ls="--",lw=1,label="Threshold")
    ax.axvspan(m["gate_start_ms"],m["gate_end_ms"],color="#91adc0",alpha=.13,label="Analysis gate")
    if len(a["crossings"]):
        first=a["crossings"][0]
        ax.axvline(t[first],color="#673b8a",ls=":",lw=.9,label="First crossing")
    ax.set(title="20–47 kHz envelope & replay",xlabel="Recording time (ms)",ylabel="Amplitude (FS)")
    ax.legend(fontsize=7,loc="upper right")
    ax=axs[1,0]
    f=a["frequency_hz"]; p=a["psd"]
    ax.plot(f/1000,10*np.log10(np.maximum(p,1e-18)),color="#177f92",lw=1)
    ax.axvspan(20,47,color="#e28b38",alpha=.12)
    ax.set(xlim=(0,48),title="Welch power spectrum",xlabel="Frequency (kHz)",ylabel="PSD (dB re 1 FS²/Hz)")
    ax=axs[1,1]
    f,tm,s=spectrogram(a["raw"],fs=fs,nperseg=1024,noverlap=768,scaling="density")
    band=f>=20000
    z=10*np.log10(np.maximum(s[band,:],1e-18))
    peak=np.max(z)
    im=ax.pcolormesh(tm*1000,f[band]/1000,z,cmap="viridis",shading="auto",vmin=peak-65,vmax=peak)
    ax.set(title="Ultrasonic spectrogram",xlabel="Recording time (ms)",ylabel="Frequency (kHz)")
    fig.colorbar(im,ax=ax,label="PSD (dB re 1 FS²/Hz)")
    for ax in axs.flat[:3]: ax.grid(alpha=.15)
    fig.suptitle(f"TUS-Echo | {m['sample_id']} | microphone {m['channel']}",fontsize=15)
    return fig

def depth_figure(record):
    depth=record["depth"]
    if depth is None:
        raise ValueError("Depth map was not loaded.")
    valid=np.isfinite(depth)&(depth>0)
    if not np.any(valid): raise ValueError("No positive finite depth values.")
    view=np.where(valid,depth,np.nan)
    lo,hi=np.nanpercentile(view,[2,98])
    if hi<=lo: hi=lo+1
    fig,ax=plt.subplots(figsize=(7,4.5),constrained_layout=True)
    chart=ax.imshow(view,cmap="viridis",vmin=lo,vmax=hi)
    fig.colorbar(chart,ax=ax,label="Stored depth value (source units)")
    ax.set(title=f"Synchronized depth map • {record['sample_id']}",xlabel="Image x (pixel)",ylabel="Image y (pixel)")
    return fig

def waveform_csv(a):
    m=a["metrics"]
    return pd.DataFrame({"sample_id":m["sample_id"],"microphone":m["channel"],
                         "record_time_ms":a["time_ms"],"recorded_amplitude_fs":a["raw"],
                         "bandpassed_amplitude_fs":a["filtered"],"measured_envelope_fs":a["envelope"],
                         "replay_envelope_fs":a["replay"],"within_gate":a["gate"]})

def batch_features(path, table, count=12, channel=0):
    """Deterministic spread of real recordings; count=None analyses all rows."""
    n=len(table) if count is None else min(len(table),int(count))
    if n<1: raise ValueError("Select at least one recording.")
    rows=[]
    for i in np.linspace(0,len(table)-1,n,dtype=int):
        r=read_record(path,table.iloc[i],include_depth=False)
        rows.append(analyse(r,channel=channel)["metrics"])
    return pd.DataFrame(rows)
