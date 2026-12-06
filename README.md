# Crack Monitor

Monitors a concrete beam during a flexural test from camera footage: where
cracks appear, how long they are, at what load they appeared, and how the beam
deflects. It also inspects single close-up photographs of concrete surfaces.

**This is a laboratory aid, not a certified measuring instrument.** Read
[Limits](#limits) before quoting any number from it.

## Quick start (Windows)

Needs [uv](https://docs.astral.sh/uv/), Node.js 22.12+ (to build the
dashboard) and the model file (see [models/README.md](models/README.md)).

```powershell
.\run.ps1 -Demo
```

Open <http://127.0.0.1:8000>. If PowerShell blocks the script:
`powershell -ExecutionPolicy Bypass -File .\run.ps1 -Demo`.

On the demo flexural test the photographs are real (4 April 2023). The load,
temperature, humidity and beam dimensions are **simulated**.

## Running a test

1. **New test**: name it; add section size, span and concrete grade if you want
   the stress estimates.
2. **Monitor**: with the beam unloaded and the camera fixed, add the first
   image (or start the live feed). It becomes the baseline.
3. **Setup & data**: draw the beam region from support to support, mark
   anything to ignore, calibrate with two points a known distance apart, then
   save.
4. **Load the beam**, adding footage by upload, video, device camera or lab
   camera. Do not move the camera or change the lighting.
5. Add load readings: CSV import, manual entry, or the sensor node.
6. **Overview**, **Beam view**, **Cracks** and **Report** show the results.
   Report prints to PDF from the browser.

### Load data

CSV columns: `time_s` (seconds after the baseline frame) plus any of `load_kn`,
`pressure_bar`, `deflection_mm`, `strain_ue`, `temperature_c`, `humidity_pct`.
If you give only jack pressure, set the ram diameter so the load can be
computed.

A sensor node posts one JSON reading to `POST /api/sensor`; it attaches to the
running live session, or else the newest active test. See
[firmware/sensor_node](firmware/sensor_node/sensor_node.ino).

### Access from other devices

```powershell
$env:CRACKMON_API_KEY = "<12 or more characters>"
.venv\Scripts\python.exe -m crackmon --host 0.0.0.0
```

The server speaks plain HTTP, so the key and images are readable on the
network. Use a trusted lab network, or put an HTTPS proxy in front. A browser
only allows its own camera on `localhost` or over HTTPS.

| Variable | Meaning | Default |
|---|---|---|
| `CRACKMON_DATA` | database, images and recordings | `./var` |
| `CRACKMON_MODEL` | ONNX model file | `models/crack_resnet50.onnx` |
| `CRACKMON_API_KEY` | required for all `/api` calls when set | unset |
| `CRACKMON_ROBOFLOW_MODEL` | use a Roboflow segmentation model, `<project>/<version>` (replaces the ONNX model) | unset |
| `ROBOFLOW_API_KEY` | needed with the setting above; never returned by the API | unset |
| `CRACKMON_ROBOFLOW_CONFIDENCE` | minimum model confidence | `0.3` |

Back up the data folder; it is the only copy of your results.

### Training your own model (optional)

The shipped ONNX model is a 2023 patch classifier. A segmentation model trained
on your own beam footage is expected to do better, but needs far more data than
exists today. Steps, dataset sources and a Colab/Kaggle notebook:
[docs/roboflow-training.md](docs/roboflow-training.md). Once a model is on Roboflow:

```powershell
uv pip install --python .venv\Scripts\python.exe inference   # large, optional
$env:CRACKMON_ROBOFLOW_MODEL = "<project>/<version>"
$env:ROBOFLOW_API_KEY = "<your key>"                    # never commit it
.venv\Scripts\python.exe -m crackmon
```

This adapter ([roboflow_gate.py](crackmon/vision/roboflow_gate.py)) is tested only
against a stub, not a real model. Re-tune the AI gate threshold (`CNN_GATE` in
`crackmon/analysis.py`) for a new model before trusting it.

## How it works

| Step | Method |
|---|---|
| Camera shake and beam movement | template matching on column strips, robust curve fit; the fit also gives the camera deflection estimate |
| Finding cracks (loading test) | dark lines that are new compared with the baseline |
| Finding cracks (single photo) | dark lines, filtered by the ResNet50 classifier; shallow marks are flagged "faint" |
| Width | width of the intensity dip across the crack |
| Crack history | cumulative map; a pixel counts once seen in two frames |
| Mechanics | elastic gross section; cracking estimate from IS 456 (0.7 √fck); 0.3 mm service width limit |

## Limits

- **Width.** Anything under about 5 image pixels is camera blur, not a
  measurement. With a whole beam in one low-resolution frame this is far above
  the 0.3 mm limit, so the dashboard says "cannot verify". Use a
  higher-resolution camera, a closer view, or a crack width gauge.
- **Length** is typically within 12 % (inclined cracks read long).
- **Stress colours and cracking load** are theory for an uncracked,
  unreinforced section. They are not measurements, and past cracking they are
  not the stress in the concrete.
- **Camera deflection** assumes a camera that does not move vertically relative
  to the supports. Use a dial gauge or LVDT where it matters.
- **Lighting changes and new shadows** can read as cracks. Check the overlay.
- **Not tested:** a physical lab camera or RTSP stream, the sensor firmware, and
  real load data (none survived from 2023).

## Development

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest

.venv\Scripts\python.exe -m crackmon          # API on :8000
npm --prefix frontend run dev                 # dashboard with reload on :5173
npm --prefix frontend run build               # production build into web/
```

| Path | Contents |
|---|---|
| `crackmon/` | FastAPI backend and vision pipeline |
| `frontend/` | React + TypeScript dashboard (Vite) |
| `tests/` | pytest suite |
| `tools/` | model conversion, demo seeding, dataset preparation for labelling |
| `notebooks/` | Colab/Kaggle training notebook |
| `data/sample/` | sample lab frames, close-up and patches |
| `firmware/` | sensor node sketch |
| `docs/` | [project background](docs/background.md) |
| `legacy/` | the original 2023 notebooks and apps, unchanged |

Branches: `main` holds the original import; work happens on `develop`.
