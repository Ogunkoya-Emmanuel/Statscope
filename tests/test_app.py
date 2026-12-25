from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def open_sample():
    at = AppTest.from_file(APP, default_timeout=120).run()
    next(b for b in at.button if b.label == "Student survey").click().run()
    assert not at.exception
    return at


def test_ask_a_question():
    at = open_sample()
    at.text_input(key="question").set_value("What affects cgpa?").run()
    assert not at.exception and at.session_state["asked"] == "What affects cgpa?"


def test_question_then_new_file():
    at = open_sample()
    at.text_input(key="question").set_value("What affects cgpa?").run()
    next(b for b in at.button if b.label == "New file").click().run()
    assert not at.exception
