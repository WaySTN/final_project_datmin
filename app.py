"""Entry point Streamlit Community Cloud untuk stockbit-sentimen-k2.streamlit.app.
Menjalankan FP-DM-A-02-KODEPROGRAM-2.py secara langsung agar penamaan luaran resmi tetap terjaga.
"""

from pathlib import Path
import runpy

TARGET = Path(__file__).resolve().parent / "FP-DM-A-02-KODEPROGRAM-2.py"
runpy.run_path(str(TARGET), run_name="__main__")
