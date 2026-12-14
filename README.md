
# Arabic Letters quizz with streamlit

## Overview

This repository contains a Streamlit app designed to help users learn and practice Arabic letter writing. The app uses Deep learning to recognize handwritten Arabic letters and provide feedback to users.

## Repository Structure

- `model_training.ipynb`: Jupyter notebook containing the model training process for Arabic character recognition. The obtained model is saved in the app/ folder.
- `app/`: Folder containing the Streamlit application files.
- `Dockerfile`: Instructions for building a Docker container for the app.
- `pyproject.toml` / `uv.lock`: Python dependencies managed with [uv](https://docs.astral.sh/uv/).
- `packages.txt`: System-level apt packages, installed only by the devcontainer (`libgl1`, needed by OpenCV when using the `train` dependency group). Not used by the app or the Docker image.
- `LICENCE.md`: File containing the app Licence.
- `.gitignore`: To prevent uploading the python env and data.

## Features

- Interactive interface for practicing Arabic letter writing
- Real-time character recognition
- Score tracking

## Demo

<video controls width="480" src="assets/app_demo.mp4"></video>

[Download the demo video](assets/app_demo.mp4) (source: [app_demo.mkv](assets/app_demo.mkv))

## Try the App Online

You can try the app directly by visiting our published Streamlit app at [Arabic letter quizz](https://arabiclettersquizzapp-lga9vypkfhbvyagvngbh69.streamlit.app/). No installation is required!

## Local installation

### Local Setup

1. Clone the repository:
   ```
   git clone https://github.com/faouzihakimi/Arabic_letters_quizz_streamlit
   cd Arabic_letters_quizz_streamlit
   ```

2. Install [uv](https://docs.astral.sh/uv/) if you don't have it yet:
   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. Create the virtual environment and install the locked dependencies:
   ```
   uv sync
   ```

### Docker Setup

1. Build the Docker image:
   ```
   docker build -t arabic_letter_quizz .
   ```

2. Run the Docker container:
   ```
   docker run -p 8501:8501 arabic_letter_quizz
   ```

## Usage

1. Start the Streamlit app:
   ```
   uv run streamlit run app/main.py
   ```

2. Open your web browser and navigate to `http://localhost:8501`.

3. Follow the on-screen instructions to start practicing Arabic letter writing.

## Model Training

The `model_training.ipynb` notebook contains the process for training the character recognition model. The training dependencies (TensorFlow, scikit-learn, OpenCV, ...) live in a separate uv dependency group so the app environment stays lean. To retrain or modify the model:

1. Install the training group (app deps are already included):
   ```
   uv sync --group train
   ```

2. Open the notebook:
   ```
   uv run --group train jupyter notebook model_training.ipynb
   ```

   or, after converting the retrained model to TFLite, keep only the app deps with a plain `uv sync`.
2. Follow the instructions within the notebook to prepare your dataset and train the model.
3. Export the trained model and update the relevant files in the `streamlit_app/` directory.


## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/faouzihakimi/Arabic_letters_quizz_streamlit/blob/main/LICENCE.md) file for details.

## Acknowledgements

- [Streamlit](https://streamlit.io/) for the app framework
- [TensorFlow](https://www.tensorflow.org/) for machine learning capabilities
- [OpenCV](https://opencv.org/) for image processing
- [Here](https://www.kaggle.com/datasets/mloey1/ahcd1) for the dataset
