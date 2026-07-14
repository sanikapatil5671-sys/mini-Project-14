# Background Removal Pro - Fixed One Code Project

This ZIP fixes the Matplotlib startup crash. `app.py` does not import Matplotlib when the app starts. The report route imports it safely and uses an OpenCV fallback if Matplotlib is broken.

## Run in VS Code

```powershell
cd Background_Removal_Fixed_OneCode
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Desktop mode

```powershell
python app.py --desktop
```

## If your Matplotlib is corrupted

Run these commands inside the activated `.venv`:

```powershell
python -m pip uninstall matplotlib -y
python -m pip install --no-cache-dir matplotlib
python app.py
```

If you are using Python 3.14 and packages fail, install Python 3.12 and create venv again:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

## Project features

- Single main code file: `app.py`
- Python + Flask
- HTML + CSS + JavaScript inside one file
- OpenCV background removal
- NumPy mask processing
- SQLite history database
- Pandas optional stats API
- Matplotlib optional report with OpenCV fallback
- Tkinter optional desktop launcher
