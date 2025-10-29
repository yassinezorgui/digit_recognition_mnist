# Digit Recognition (MNIST) — Web App

A small Flask web application demonstrating handwritten digit recognition using a pre-trained Keras model on the MNIST dataset.

This repository contains a ready-to-run demo web app (`web_app/`) that serves a simple UI for uploading or drawing digits and returns the predicted label from the model.

## Repository structure

- `mnist_classifier.ipynb` — Notebook used during experimentation and training (not required to run the web app).
- `web_app/` — The Flask application and assets:
  - `app.py` — Flask server entrypoint.
  - `requirements.txt` — Python dependencies for the web app.
  - `model/` — Pre-trained model files and architecture JSON.
    - `mnist_model.h5` — Saved Keras model weights.
    - `model_architecture.json` — Model architecture (JSON).
  - `templates/` — HTML templates (contains `index.html`).
- `LICENSE` — Project license.

## Quick summary

The web app loads a pre-trained MNIST classifier from `web_app/model/` and exposes a simple web UI at the root (`/`) where you can draw or upload a digit image and receive a predicted label (0–9).

## Prerequisites

- Python 3.8+ (venv recommended)
- Windows PowerShell (the examples below use PowerShell commands)

The web app dependencies are listed in `web_app/requirements.txt`.

## Installation (Windows PowerShell)

Open PowerShell in the repository root (`digit_recognition_mnist`) and run:

```powershell
# Create a virtual environment
python -m venv .venv

# Activate it (PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies for the web app
pip install -r web_app\requirements.txt
```

If you prefer to install globally (not recommended), you can skip venv and run the pip install command directly.

## Run the web app (development)

After activating the virtual environment and installing dependencies, start the Flask app:

```powershell
# From repository root
python web_app\app.py
```

By default the Flask app listens on `http://127.0.0.1:5000/`. Open that URL in your browser to view the demo UI.

## Using the app

- Open the root page in your browser. You can draw a digit or upload an image.
- Submit the image and the app will return the predicted digit (0–9) and, where available, a confidence/probability.

If you prefer programmatic access, inspect `web_app/app.py` to see any available API endpoints (for example, an image prediction POST endpoint). You can issue a POST request with the image data and receive JSON with the predicted label.

## Model files

The pre-trained model used by the demo is in `web_app/model/mnist_model.h5` and its architecture in `web_app/model/model_architecture.json`.

Notes:
- If you want to replace the model, put a new model file in the same directory and ensure `app.py` loads it correctly (update filenames if necessary).
- The model expects 28x28 grayscale input shaped/normalized as during MNIST training.

## Troubleshooting

- If the app fails to start, verify the virtual environment is activated and that `web_app/requirements.txt` installed successfully.
- Common packages required: Flask, tensorflow/keras (or tensorflow-cpu), pillow, numpy. On machines without a GPU, prefer `tensorflow-cpu` for smaller install size.
- If you see errors loading the model (`.h5`) ensure you have a compatible Keras/TensorFlow version. Try installing the versions used when the model was created (check `mnist_classifier.ipynb` for clues).

## Development notes

- The UI template is in `web_app/templates/index.html`. Feel free to enhance the client-side drawing tool or provide additional upload formats.
- For production deployment, consider running behind a WSGI server (Gunicorn/Waitress) and configuring static file serving and HTTPS.

## Contributing

Contributions are welcome. Please open issues or pull requests for bug fixes, features, or documentation improvements. Keep changes small and focused.

## License

This project includes a `LICENSE` file in the repository root. Refer to it for licensing terms.

## Acknowledgements

- Based on the MNIST dataset and common Keras/TensorFlow example pipelines.

---

If you'd like, I can also:

- add a short README inside `web_app/` specifically for running and deploying only the web app,
- add a small example script that sends an image to the app's prediction endpoint.

If you want either of those, tell me which and I'll add them next.