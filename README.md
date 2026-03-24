Tracker — periodic person-presence tracker
=========================================

Simple script to periodically detect and record who appears on a camera or video.

Usage:

    python tracker.py --source 0 --interval 3 --known-faces ./known_faces/ --output session.json

Debugging face_recognition install
----------------------------------

If you see the message:

    Please install `face_recognition_models` with this command before using `face_recognition`:

Run these steps inside your project's virtual environment (replace `.venv` with your venv path):

1. Ensure `pip` is available and up-to-date:

```
.venv\Scripts\python -m ensurepip --upgrade
.venv\Scripts\python -m pip install --upgrade pip setuptools wheel
```

2. Install `face_recognition_models` from the GitHub repo. If `pip install git+...` fails due to network/git errors,
   clone shallowly and install from the local copy:

```
git clone --depth 1 https://github.com/ageitgey/face_recognition_models.git
.venv\Scripts\python -m pip install ./face_recognition_models
```

3. If you get `ModuleNotFoundError: No module named 'pkg_resources'`, reinstall `setuptools` inside the venv:

```
.venv\Scripts\python -m pip install --force-reinstall setuptools
```

4. After installing, verify imports:

```
.venv\Scripts\python -c "import face_recognition, face_recognition_models; print('OK')"
```

Notes:
- I added a minimal local shim to `pkg_resources` in my venv to recover a broken environment; prefer reinstalling
  `setuptools` instead of relying on shims. If you want, I can remove temporary debug files and undo the shim after
  you confirm `setuptools` reinstalls cleanly.
