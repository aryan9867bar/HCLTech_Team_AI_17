"""Dashboard smoke test: every tab renders without an exception for each property filter.

Needs the pipeline outputs, so it is skipped until `python train.py` has run (CI runs it first).
"""

import pytest

from resortiq import config

pytestmark = pytest.mark.skipif(not (config.OUTPUT_DIR / "dashboard" / "meta.json").exists(),
                                reason="run `python train.py` first")


@pytest.mark.parametrize("prop", ["Both properties", "City Hotel", "Resort Hotel"])
def test_dashboard_renders(prop):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value(prop).run()
    at.sidebar.select_slider[0].set_value(30).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 7


def test_dashboard_alternate_views():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    choices = {"Metric": "ADR", "Feature target": "occupancy", "SHAP target": "revenue"}
    for control in at.get("segmented_control"):
        control.set_value(choices[control.proto.label])
    at.run()
    at.selectbox(key="bt_target").set_value("revenue").run()
    at.selectbox(key="shap_hotel").set_value("Resort Hotel").run()
    assert not at.exception, [e.value for e in at.exception]
