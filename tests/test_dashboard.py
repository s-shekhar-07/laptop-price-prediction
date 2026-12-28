import pytest
from streamlit.testing.v1 import AppTest

from src.config import MODEL, ROOT

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run train.py first")
VIEWS = ["price", "compare", "find", "bulk", "market", "model"]


def view(name, **state):
    app = AppTest.from_file(str(ROOT / "app" / "views" / f"{name}.py"), default_timeout=90)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def page_text(app):
    return " ".join(str(e.proto.body) for e in app.get("html"))


@pytest.fixture(autouse=True)
def app_folder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "app"))


def test_navigation_opens():
    app = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=90).run()
    assert not app.exception


@pytest.mark.parametrize("name", VIEWS)
def test_each_page_opens(name):
    assert not view(name).exception


def test_every_preset_works():
    app = view("price")
    for preset in ["Student", "Basic office", "Coding", "Gaming", "Travel"]:
        app.pills(key="w_preset").set_value(preset).run()
        assert not app.exception
    assert app.selectbox(key="w_TypeName").value == "Ultrabook"


@pytest.mark.parametrize("asking,answer", [(5000, "Unusually low"), (20000, "Good price"), (23500, "Fair price"),
                                           (30000, "On the high side"), (60000, "Too high")])
def test_deal_check_on_the_page(asking, answer):
    app = view("price")
    app.number_input(key="w_asking").set_value(asking).run()
    assert not app.exception
    assert answer in page_text(app)


def test_choices_survive_a_page_change():
    app = view("price")
    app.selectbox(key="w_Ram").set_value(16).run()
    app.slider(key="w_age").set_value(3.0).run()
    again = view("price", spec=app.session_state["spec"], extra=app.session_state["extra"])
    assert again.selectbox(key="w_Ram").value == 16
    assert again.slider(key="w_age").value == 3.0


def test_same_laptop_on_both_sides():
    app = view("compare")
    app.selectbox(key="c_B").set_value(app.selectbox(key="c_A").value).run()
    assert not app.exception
    assert any("same laptop" in i.value for i in app.info)


def test_empty_search_is_explained():
    app = view("find")
    next(s for s in app.selectbox if s.label == "RAM at least").set_value(32)
    app.slider[0].set_value((10000, 15000)).run()
    assert not app.exception
    assert any("No laptop matches" in i.value for i in app.info)
