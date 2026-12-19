"""The per-component time-scheduler rule shared by fit_all and the EM M-step."""
from deeppot import fit_all


def test_component_block_overrides_the_df_level_scheduler():
    assert fit_all.time_scheduler_for({}, "power_law", 1.78) == ("power_law", 1.78)
    assert fit_all.time_scheduler_for({"time_scheduler_param": 1.6}, "power_law", 1.78) == ("power_law", 1.6)
    assert fit_all.time_scheduler_for({"time_scheduler_type": "uniform", "time_scheduler_param": 3.0},
                                      "power_law", 1.78) == ("uniform", 3.0)
    assert fit_all.time_scheduler_for({}) == ("uniform", 2.0)
