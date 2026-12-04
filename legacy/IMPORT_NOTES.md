# Import notes (from Google Drive ICT/Sem 6/HCD)
Raw import, not cleaned. Sources:
- main/            <- HCD/Concrete-Crack-Detection-main (README, notebooks, test.py, index.html)
- project-app/     <- HCD/Project (Flask app + end-to-end script)
Left behind on purpose: resnet_model1.h5 (95 MB), Model_Last_Prediction.h5 (231 MB), vgg16 (59 MB),
model_save/modelcheck checkpoints (up to 457 MB), image datasets, MySQL data files, .git internals,
docx/pptx/pdf reports, and ~10 duplicate copies of resnet.py/app.py/test.py in sibling folders.
Next: pick one canonical app, add requirements.txt, host models on Releases/HF, check the Drive crack_detection/app.py copy (uses mysql.connector) for hardcoded DB credentials.
