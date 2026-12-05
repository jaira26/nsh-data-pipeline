"""NSH reporting app (Streamlit). Run from the repository root:

    streamlit run src/nsh_pipeline/ui/app.py                   # starts the Ask API in-process (params.yaml)
    ARP_API_URL=https://… streamlit run src/nsh_pipeline/ui/app.py   # Cloud Run: talk to the arp-api service

ARP_PARAMS points at another params file. Pages and components: views.py; look: theme.py and
.streamlit/config.toml. See docs/app.md.
"""
# Executed (not imported) by `streamlit run` and by AppTest (tests/ui/test_pages.py), so coverage cannot trace it.
import streamlit as st  # pragma: no cover

from nsh_pipeline.ui import views  # pragma: no cover

st.set_page_config(page_title="NSH Reporting", page_icon=":material/query_stats:", layout="wide")  # pragma: no cover
views.run()  # pragma: no cover
