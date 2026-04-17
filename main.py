import sys
from pathlib import Path

from streamlit.runtime.scriptrunner import get_script_run_ctx

from app.ui import main as run_app


def _ensure_streamlit_runtime() -> None:
    if get_script_run_ctx() is not None:
        return

    script_name = Path(__file__).name
    print(
        "This app must be started with Streamlit, not plain Python.\n\n"
        f"Run this instead:\n  streamlit run {script_name}",
        file=sys.stderr,
    )
    raise SystemExit(1)


if __name__ == "__main__":
    _ensure_streamlit_runtime()
    run_app()