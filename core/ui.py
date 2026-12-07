"""Small UI helpers shared by the sections."""
from __future__ import annotations

import streamlit as st


def lazy_tabs(labels: list[str], key: str, default: str | None = None):
    """st.tabs whose hidden tabs are not executed (use `if tab.open:`).

    The active tab is kept in the URL (?<key>=<label>), so a refresh or a shared
    link reopens the same tab.
    """
    return st.tabs(labels, key=key, default=default, on_change="rerun", bind="query-params")


def placeholder(text: str = "This part is being ported from the Shiny app.") -> None:
    st.info(text, icon=":material/construction:")


def keep_state(defaults: dict) -> None:
    """Give widgets their Shiny default once, and keep their values across tabs.

    Hidden tabs are not executed, and Streamlit drops the state of widgets that
    were not drawn in a run. Re-assigning the keys at the start of every run
    keeps them (Shiny keeps every input alive). Widgets using these keys must
    not pass a default value themselves.
    """
    for k, v in defaults.items():
        st.session_state[k] = st.session_state[k] if k in st.session_state else v


def sticky_selectbox(label: str, options: list, default, key: str, **kw):
    """st.selectbox for a very large option list that keeps its value across tabs.

    keep_state() re-assigns the value on every run, which puts the value into the
    widget message, so the whole option list would be sent again after each change.
    Here the widget is drawn with the same constant default every run (an identical
    message, so the browser's message cache is used), and the saved value is restored
    only when coming back after the widget was hidden (then once with index=None,
    which avoids Streamlit's default-plus-session-state warning).
    """
    shadow = f"_sticky_{key}"
    restored = key not in st.session_state and shadow in st.session_state
    if restored:
        st.session_state[key] = st.session_state[shadow]
    value = st.selectbox(label, options, index=None if restored else options.index(default), key=key, **kw)
    st.session_state[shadow] = value
    return value
