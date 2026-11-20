import pytest
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_md5

APP = "dashboard/app.py"


def open_page(url_path: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    if url_path:
        # shortcut: AppTest.switch_page only knows file pages; st.Page hashes function pages by url_path
        # (streamlit 1.40, pinned). Upgrade when AppTest supports function pages.
        at._page_hash = calc_md5(url_path)
    return at.run()


def page_text(at: AppTest) -> str:
    return " ".join(e.value for e in [*at.title, *at.markdown, *at.subheader])


@pytest.mark.parametrize("page,expected", [(None, "Quatre étapes, répétées."),
                                           ("run", "Lancer une expérience"),
                                           ("compare", "Algorithme génétique, rétropropagation, recherche aléatoire"),
                                           ("studies", "Études de l'algorithme génétique"), ("runs", "Exécutions sauvegardées")])
def test_every_page_renders(page, expected):
    at = open_page(page)
    assert not at.exception
    assert expected in page_text(at)


def test_run_page_trains_a_small_ga():
    at = open_page("run")
    at.radio[0].set_value("ga").run()
    for n in at.number_input:
        if n.label in ("Taille de la population", "Générations"):
            n.set_value(10 if n.label == "Taille de la population" else 3)
    at.checkbox[0].uncheck()  # don't write to results/
    at.button[0].click().run()

    assert not at.exception
    assert at.session_state.last["method"] == "ga"
    assert 0 <= at.session_state.last["final"]["test_acc"] <= 1
    assert "Résultat : Algorithme génétique" in page_text(at)


def test_run_page_rejects_invalid_settings_with_a_message():
    at = open_page("run")
    at.radio[0].set_value("ga").run()
    for n in at.number_input:
        if n.label in ("Taille de la population", "Élites"):
            n.set_value(5)  # elites must be < population
    at.checkbox[0].uncheck()
    at.button[0].click().run()
    assert not at.exception
    assert "n_elite" in at.error[0].value
