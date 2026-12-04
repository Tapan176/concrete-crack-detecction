# Project background

**IoT enabled crack monitoring and measurement device for concrete members**:
monitoring concrete beams during flexural testing in the laboratory.

- Developed at Marwadi University, with SSIP funding.
- Design registration No. 384962-001, dated 26/04/2023 (Marwadi University,
  Dr. Ankur Bhogayata, Tapan Khokhariya).

## Intended features and where they stand

| Feature | Status |
|---|---|
| Upload images and video | Done |
| Capture images and video, live feed | Done (browser camera tested with a fake device; lab camera not tested on hardware) |
| Manual region of interest | Done |
| Automatic region of interest | Not built |
| Crack length and width | Done; width limited by camera resolution |
| Database with load, temperature, humidity | Done (SQLite) |
| Graphs against load: length, width, strain, crack count | Done |
| Load at which the beam fails | Peak load, and "peak passed" when load falls 15 % below it |
| Raspberry Pi camera, NodeMCU sensors | Network API ready; firmware sketch untested |
| Jetson Nano with Sony IMX sensor | Not attempted |

## What was wrong in the 2023 application

The original code is kept in `legacy/`. Its results should not be reused:

- Inference skipped the preprocessing used in training. On one test photograph
  of a wall with a single crack it flagged 63 of 70 patches; with the training
  preprocessing it flagged the 8 along the crack.
- The classical measurement marked the test rig and hand-drawn grid lines and
  missed real hairline cracks.
- "Length" was a contour perimeter, "width" a bounding box width and "depth"
  the brightest pixel value. There was no pixel to millimetre calibration.
- A misspelt label (`"Postive"`) meant the stored result was always "NO".
- The database used the root account with an empty password, and the model was
  reloaded on every request.

For these reasons the old database was not imported.

The old Flask application was started from a clone of the public repository
`NakulLakhotia/Live-Streaming-using-OpenCV-Flask`. The current code does not
reuse it.
