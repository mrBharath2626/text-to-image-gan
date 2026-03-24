# Text-to-Image Emoji GAN (cGAN) - Beginner Project

This project demonstrates *text-to-image generation* using a small **Conditional GAN (cGAN)** in **PyTorch**, wrapped with a **Flask** API and a simple **HTML/CSS/JS** frontend.

Supported text labels:
- `happy`
- `sad`
- `angry`
- `surprised`

The dataset is generated locally (no downloads) using simple emoji-style cartoon drawing logic.

## Folder structure

- `backend/`
  - `model.py` - PyTorch cGAN generator + discriminator
  - `train.py` - generates a tiny labeled dataset + trains the GAN
  - `app.py` - Flask server with `POST /generate`
  - `models/` - saved model checkpoint (created after training)
  - `data/emoji_faces/` - generated training images (created after training)
  - `requirements.txt`
- `frontend/`
  - `index.html` - UI page
  - `styles.css`
  - `main.js`

## Setup

1. Install Python dependencies:

```bash
pip install -r backend/requirements.txt
```

Note: installing `torch` on Windows sometimes requires the official PyTorch command from https://pytorch.org.

## Train the model (one-time)

From the repository root (`c:\dl-lab\dl-lab-exp-9`):

```bash
python backend/train.py --epochs 2 --images-per-class 80 --batch-size 32 --device cpu
```

This will:
- generate images under `backend/data/emoji_faces/{emotion}/`
- train a tiny cGAN
- save a checkpoint to `backend/models/cgan_emoji_checkpoint.pth`

## Run the Flask server

```bash
python backend/app.py
```

Open in your browser:
- `http://127.0.0.1:5000/`

## API usage

`POST /generate`

Request JSON:
```json
{ "text": "happy" }
```

Response JSON:
```json
{ "emotion": "happy", "image": "<base64_png>" }
```

## Notes

- Training is intentionally small/fast for beginner use. Generated images may be noisy until the model trains.
- You can improve quality by increasing `--images-per-class` and `--epochs`.

