# VoiceSense AI
Speech expression recognition · Ganesh Yadav · CodeAlpha Machine Learning


## Demo preview

![VoiceSense AI showing an example speech classification](docs/demo.jpg)

Download or clone this repository and open `START_HERE.html` locally to try the offline demo. The screenshot shows sample data, not a live production service.

## Quick start

1. On Windows, right-click the ZIP and select **Extract All**.
2. Open **START_HERE.html** in Edge or Chrome. The app includes the trained model and works offline without installing Python.
3. Choose Upload audio and select a short WAV file of your own speech. Click Analyze clip. Four seconds works well. If recording is blocked for local files, use a saved WAV clip or the Flask app on localhost.

**Telugu quick start**  
ZIP extract chesi START_HERE.html open cheyyi. Upload audio click chesi nee voice unna 4-second WAV file select cheyyi. Tarvata Analyze clip click cheyyi.

Use audio with the speaker’s consent. The eight categories represent patterns in acted speech. They cannot determine how a person feels.

## Files

- **START_HERE.html** includes the interface and prediction code in one file. Inputs are processed in the browser. The optional GitHub link needs internet.
- **python_app/** contains the original GitHub project, including the saved model, training notebook, Flask app, templates, dependency list and tests. Read its README for model limitations.
- **browser_source/** contains the editable browser modules, styling, assets and font license. The browser edition uses the original model parameters. Browser preprocessing may produce slightly different scores from Python.
- **build_offline.py** rebuilds START_HERE.html from browser_source with standard Python 3. Run it only after editing the browser files.

The RAVDESS training recordings are separate. You only need them to run the training steps in the notebook.

## Optional Python app on Windows

Use Python 3.11 or 3.12. Open Command Prompt in the extracted project folder. The first installation needs internet.

```bat
cd python_app
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.venv\Scripts\python.exe app.py
```

Visit http://127.0.0.1:8003 in a browser. Press Ctrl+C in Command Prompt to stop the server.

To run the app tests from python_app, use `.venv\Scripts\python.exe -m unittest discover -s tests -v`.

[GitHub source at the packaged revision](https://github.com/3110ganeshyadav/Emotion-Recognition-from-Speech/tree/e9856036c97ddfb0d95b636151f0e2e3ebf02d2f)
