"""Validation on the actual downloaded TUS-Echo archive, not mock recordings."""
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tus_echo as te

def run_tus_checks(path):
    tests=[]
    def check(name,condition):
        if not condition: raise AssertionError(name)
        tests.append({"test":name,"status":"PASS"})
    table=te.catalog(path)
    check("1,000 paired ultrasonic manifest entries",len(table)==1000)
    check("Unique recording identifiers",table.sample_id.is_unique)
    check("Ultrasonic WAV subset only",table.audio.str.contains("audio_20k_48k/").all())
    r=te.read_record(path,table.iloc[0])
    check("Official WAV sampling rate: 96 kHz",r["fs"]==96000)
    check("Four recorded microphones",r["pcm"].shape[1]==4)
    check("PCM data: original signed 16-bit",r["pcm"].dtype==np.int16)
    check("Nonempty original waveform",np.ptp(r["pcm"][:,0])>0)
    check("Paired depth array: actual archive layout",r["depth"].shape==(480,640))
    a=te.analyse(r)
    check("Raw amplitude exactly derived from original PCM",np.array_equal(a["raw"],r["pcm"][:,0].astype(float)/32768))
    check("Sample times match WAV header",math.isclose(a["time_ms"][1],1000/96000))
    check("Processed signal stays finite and equal length",len(a["filtered"])==len(a["raw"]) and np.isfinite(a["filtered"]).all())
    check("Dominant frequency falls in selected ultrasonic band",20<=a["metrics"]["dominant_frequency_khz"]<=47)
    check("Nonnegative smoothed Hilbert envelope",np.min(a["envelope"])>=-1e-12)
    louder=te.analyse(r,gain_db=6)
    check("6 dB offline gain follows amplitude ratio",np.allclose(louder["replay"],a["envelope"]*10**.3))
    check("Digital gain replay leaves measured samples unchanged",np.array_equal(louder["raw"],a["raw"]))
    high=te.analyse(r,threshold=1.)
    check("High threshold produces no crossings",high["metrics"]["above_threshold_segments"]==0 and high["metrics"]["first_crossing_record_time_ms"] is None)
    gated=te.analyse(r,gate_start_ms=200,gate_end_ms=400)
    check("All reported crossings are inside selected gate",np.all(gated["gate"][gated["crossings"]]))
    check("Recording export preserves every original timestamp",len(te.waveform_csv(a))==len(r["pcm"]))
    check("Measured summary explicitly avoids calibrated ToF", "No calibrated transmit start" in te.measured_summary(a))
    fig=te.make_measured_figure(a);fig.canvas.draw();check("Measured plots render",len(fig.axes)==5);plt.close(fig)
    fig=te.depth_figure(r);fig.canvas.draw();check("Synchronized depth plot renders",len(fig.axes)==2);plt.close(fig)
    batch=te.batch_features(path,table,count=12)
    check("12 real recordings processed at different manifest positions",len(batch)==12 and batch.sample_id.is_unique)
    check("Batch sample rates and features valid",batch.sample_rate_hz.eq(96000).all() and batch.ultrasonic_rms_fs.gt(0).all())
    return pd.DataFrame(tests),batch
