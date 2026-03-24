import base64
import io
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from model import Generator, EMOTIONS, LABEL2IDX, normalize_emotion


BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
MODELS_DIR = BACKEND_DIR / "models"

CHECKPOINT_PATH = MODELS_DIR / "cgan_emoji_checkpoint.pth"


def tensor_to_base64_png(img_tensor: torch.Tensor) -> str:
    """
    Convert generator output tensor in [-1, 1] to a base64-encoded PNG.
    """
    # img_tensor: (3, 64, 64) or (1, 3, 64, 64)
    if img_tensor.dim() == 4:
        img_tensor = img_tensor.squeeze(0)

    # Map from [-1, 1] -> [0, 1]
    img_tensor = (img_tensor + 1.0) / 2.0
    img_tensor = torch.clamp(img_tensor, 0.0, 1.0)

    img_uint8 = (img_tensor * 255.0).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    pil = Image.fromarray(img_uint8, mode="RGB")

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def create_app() -> Flask:
    app = Flask(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = None
    config = None
    if CHECKPOINT_PATH.exists():
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
        config = ckpt["config"]

        generator = Generator(
            num_labels=config["num_labels"],
            noise_dim=config["noise_dim"],
            embed_dim=config["g_embed_dim"],
            img_channels=config["img_channels"],
            img_size=config["img_size"],
        ).to(device)
        generator.load_state_dict(ckpt["generator_state_dict"])
        generator.eval()

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/styles.css")
    def styles():
        return send_from_directory(FRONTEND_DIR, "styles.css")

    @app.get("/main.js")
    def main_js():
        return send_from_directory(FRONTEND_DIR, "main.js")

    @app.post("/generate")
    def generate():
        if generator is None or config is None:
            return (
                jsonify(
                    {
                        "error": "Model not trained yet",
                        "supported": EMOTIONS,
                        "hint": f"Run `python backend/train.py` to create {CHECKPOINT_PATH.name}.",
                    }
                ),
                503,
            )

        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        emotion = normalize_emotion(text)

        if emotion not in LABEL2IDX:
            return jsonify({"error": "Invalid emotion", "supported": EMOTIONS}), 400

        label_idx = LABEL2IDX[emotion]
        labels = torch.tensor([label_idx], dtype=torch.long, device=device)
        z = torch.randn(1, config["noise_dim"], device=device)

        with torch.no_grad():
            img = generator(z, labels)  # (1, 3, 64, 64)

        b64_png = tensor_to_base64_png(img[0])
        return jsonify({"emotion": emotion, "image": b64_png})

    return app


app = create_app()

if __name__ == "__main__":
    # For local testing. Open http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=True)

