"""Run local deterministic tests; does not call or emulate the Qwen endpoint."""
import math
import numpy as np
import matplotlib.pyplot as plt
import copilot_core as core
from sensor_simulation import simulate, reflection_table, make_figure, reflection_figure, temperature_curve
from dashboard_common import load_project, classification_evaluation

def run_tests():
    kb, impedance, rules, scenarios, index = load_project()
    checks=[]
    def test(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append({"test": name, "result": "PASS"})
    r=simulate(distance_m=1,temperature_c=25,nominal_c=25)
    test("Known air speed at 25 °C", math.isclose(r["speed_m_s"],346))
    test("Round trip ToF for 1 m", math.isclose(r["tof_ms"],2000/346))
    test("Zero error at calibration temperature", abs(r["error_cm"])<1e-10)
    test("Temperature rise leads to fixed-speed underestimation", simulate(temperature_c=45)["error_cm"]<0)
    test("Corrected distance reproduces modeled distance", math.isclose(simulate(distance_m=2)["corrected_m"],2))
    test("Blind-zone formula", math.isclose(r["blind_distance_m"],r["speed_m_s"]*r["listen_ms"]/2000))
    test("Close target falls inside blind zone", simulate(distance_m=.1)["blind"])
    test("Longer burst increases modeled minimum range", simulate(pulse_count=24)["blind_distance_m"]>simulate(pulse_count=4)["blind_distance_m"])
    test("Lower echo amplitude triggers threshold status", simulate(distance_m=1,echo_strength=.01)["status"]=="Below illustrative threshold")
    test("Echo eligibility for strong far-enough target", simulate(distance_m=.5,echo_strength=1)["status"]=="Echo eligible for detection")
    test("Synthetic signal reproducible", np.array_equal(simulate()["signal"],simulate()["signal"]))
    test("All synthetic samples finite", np.isfinite(r["signal"]).all())
    test("Temperature curve has zero ideal corrected error", np.allclose(temperature_curve(r).iloc[:,2],0))
    refl=reflection_table(impedance,"Air (20C)")
    test("Same-medium reflection equals zero", refl.iloc[0]["Reflection (%)"]==0)
    test("Reflection bounded 0–100%", refl["Reflection (%)"].between(0,100).all())
    test("Reflection agrees with core formula", math.isclose(refl.loc[refl.material=="Steel","Reflection (%)"].iloc[0],100*core.reflection_coefficient(415,45000000)))
    low=core.check_blindzone_rules("open_structure",5,"short",rules)
    high=core.check_blindzone_rules("closed_structure",20,"long",rules)
    test("Low pulse rule selected", [x["rule_id"] for x in low]==["BZ2"])
    test("High pulse rule selected", "BZ1" in [x["rule_id"] for x in high])
    test("No invented matching rule for middle pulse band", not core.check_blindzone_rules("open_structure",10,"short",rules))
    try:
        simulate(distance_m=-1)
    except ValueError:
        checks.append({"test":"Rejects invalid simulation input","result":"PASS"})
    else:
        raise AssertionError("Invalid distance accepted")
    f=make_figure(r); test("All dashboard axes render",len(f.axes)==4); f.canvas.draw(); plt.close(f)
    f=reflection_figure(refl,"Air (20C)"); f.canvas.draw(); test("Reflection plot renders",len(f.axes)==1); plt.close(f)
    test("All eight categories present in supplied knowledge base",kb.category.nunique()==8)
    test("Retrieval returns evidence", bool(core.search_knowledge_base("temperature drift",index,3,"Temperature-related errors")))
    import pandas as pd
    return pd.DataFrame(checks), classification_evaluation(scenarios,index)

if __name__=="__main__":
    checks, results=run_tests()
    print(checks.to_string(index=False))
    print(f"Passed {len(checks)} deterministic checks")
    print(results[["scenario_id","correct"]].to_string(index=False))
    print(f"Category accuracy: {results.correct.mean():.1%}")
