import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.optim as optim
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model import Discriminator, Generator, EMOTIONS, LABEL2IDX


@dataclass
class TrainConfig:
    noise_dim: int = 100
    g_embed_dim: int = 16
    d_embed_dim: int = 256
    batch_size: int = 32
    lr: float = 2e-4
    epochs: int = 2
    images_per_class: int = 80
    seed: int = 42
    device: str = "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _clamp(v: int, lo: int = 0, hi: int = 255) -> int:
    return max(lo, min(hi, v))


def draw_face(emotion: str, size: int = 64, rng: random.Random = None) -> Image.Image:
    """
    Simple emoji-style cartoon generator for a given emotion.

    This avoids downloading an external dataset and keeps the project self-contained.
    """
    rng = rng or random.Random()
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Face base color per emotion.
    base_colors = {
        "happy": (255, 223, 120),
        "sad": (120, 180, 255),
        "angry": (255, 120, 120),
        "surprised": (255, 220, 140),
    }
    face_color = base_colors.get(emotion, (255, 223, 120))

    # Jitter face position a bit.
    cx = size // 2 + rng.randint(-2, 2)
    cy = size // 2 + rng.randint(-2, 2)
    r = size // 2 - 6 + rng.randint(-1, 2)

    # Slightly darker outline.
    outline = tuple(_clamp(c - 40) for c in face_color)

    # Face circle
    bbox = [cx - r, cy - r, cx + r, cy + r]
    draw.ellipse(bbox, fill=face_color, outline=outline, width=2)

    # Eye settings by emotion.
    eye_y = cy - r // 5 + rng.randint(-2, 2)
    eye_dx = r // 3 + rng.randint(-1, 1)
    eye_size = max(3, r // 10 + rng.randint(-1, 2))

    def eye(cx_eye, cy_eye, s):
        draw.ellipse(
            [cx_eye - s, cy_eye - s, cx_eye + s, cy_eye + s],
            fill=(30, 30, 30),
            outline=None,
        )

    if emotion == "surprised":
        eye_size = max(4, eye_size + 2)

    left_eye = (cx - eye_dx, eye_y)
    right_eye = (cx + eye_dx, eye_y)
    eye(*left_eye, eye_size)
    eye(*right_eye, eye_size)

    # Optional eyebrows.
    eyebrow_color = (60, 40, 40) if emotion == "angry" else (30, 30, 30)
    brow_thickness = 3 if emotion in ("angry", "sad") else 2
    if emotion == "angry":
        # Brows slanting down towards the middle.
        y_b = cy - r // 3 + rng.randint(-1, 1)
        draw.line(
            [(cx - eye_dx - 10, y_b + 6), (cx - eye_dx + 2, y_b - 2)],
            fill=eyebrow_color,
            width=brow_thickness,
        )
        draw.line(
            [(cx + eye_dx + 10, y_b + 6), (cx + eye_dx - 2, y_b - 2)],
            fill=eyebrow_color,
            width=brow_thickness,
        )
    elif emotion == "sad":
        y_b = cy - r // 3 + 2 + rng.randint(-1, 1)
        draw.line(
            [(cx - eye_dx - 10, y_b - 2), (cx - eye_dx + 2, y_b + 6)],
            fill=(30, 30, 30),
            width=brow_thickness,
        )
        draw.line(
            [(cx + eye_dx + 10, y_b - 2), (cx + eye_dx - 2, y_b + 6)],
            fill=(30, 30, 30),
            width=brow_thickness,
        )
    elif emotion == "happy":
        y_b = cy - r // 3 - 2 + rng.randint(-1, 1)
        draw.line(
            [(cx - eye_dx - 10, y_b + 3), (cx - eye_dx + 2, y_b - 4)],
            fill=(30, 30, 30),
            width=2,
        )
        draw.line(
            [(cx + eye_dx + 10, y_b + 3), (cx + eye_dx - 2, y_b - 4)],
            fill=(30, 30, 30),
            width=2,
        )

    # Mouth settings.
    mouth_color = (30, 30, 30)
    mouth_w = r // 1.2
    mouth_h = r // 2.2
    mouth_cx = cx
    mouth_cy = cy + r // 4 + rng.randint(-2, 2)

    if emotion == "happy":
        # Smile arc.
        top = mouth_cy - mouth_h // 2
        left = mouth_cx - mouth_w // 2
        right = mouth_cx + mouth_w // 2
        bottom = mouth_cy + mouth_h // 2
        draw.arc([left, top, right, bottom], start=200, end=340, fill=mouth_color, width=4)
    elif emotion == "sad":
        # Frown arc.
        top = mouth_cy - mouth_h // 2
        left = mouth_cx - mouth_w // 2
        right = mouth_cx + mouth_w // 2
        bottom = mouth_cy + mouth_h // 2
        draw.arc([left, top, right, bottom], start=20, end=160, fill=mouth_color, width=4)
    elif emotion == "angry":
        # Flat-ish angry mouth + slightly sharp edges.
        y = mouth_cy + 2
        x1 = mouth_cx - mouth_w // 2
        x2 = mouth_cx + mouth_w // 2
        draw.line([(x1, y), (x2, y)], fill=mouth_color, width=5)
        # Small downward flicks.
        draw.line([(x1 + 6, y), (x1 + 18, y + 8)], fill=mouth_color, width=4)
        draw.line([(x2 - 6, y), (x2 - 18, y + 8)], fill=mouth_color, width=4)
    elif emotion == "surprised":
        # Open mouth oval.
        mbox = [
            mouth_cx - mouth_w // 3,
            mouth_cy - mouth_h // 5,
            mouth_cx + mouth_w // 3,
            mouth_cy + mouth_h // 2,
        ]
        draw.ellipse(mbox, fill=mouth_color, outline=None)
        # Tongue spot.
        tongue = [
            mouth_cx - mouth_w // 6,
            mouth_cy + mouth_h // 10,
            mouth_cx + mouth_w // 6,
            mouth_cy + mouth_h // 5,
        ]
        draw.ellipse(tongue, fill=(180, 40, 60), outline=None)

    # Very small background specks to add variation.
    for _ in range(rng.randint(0, 6)):
        sx = rng.randint(0, size - 1)
        sy = rng.randint(0, size - 1)
        img.putpixel((sx, sy), (250, 250, 250))

    return img


def ensure_dataset(
    data_dir: Path,
    emotions: list[str],
    images_per_class: int,
    seed: int,
) -> Path:
    """
    Create (or reuse) a tiny dataset on disk:
      data_dir/emotion/*.png
    """
    for emotion in emotions:
        (data_dir / emotion).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    for emotion in emotions:
        emotion_dir = data_dir / emotion
        existing = list(emotion_dir.glob("*.png"))
        if len(existing) >= images_per_class:
            continue

        needed = images_per_class - len(existing)
        for i in range(needed):
            # Use a separate seed per file to keep it deterministic.
            file_seed = seed + LABEL2IDX[emotion] * 100000 + (len(existing) + i)
            rr = random.Random(file_seed)
            img = draw_face(emotion, size=64, rng=rr)
            img.save(emotion_dir / f"{emotion}_{len(existing) + i:04d}.png")

    # Labels.json is helpful for the API to validate inputs.
    labels_path = data_dir / "labels.json"
    if not labels_path.exists():
        labels_path.write_text(
            json.dumps(
                {"emotions": emotions, "label2idx": LABEL2IDX},
                indent=2,
            ),
            encoding="utf-8",
        )
    return data_dir


class EmojiFaceDataset(Dataset):
    def __init__(self, root_dir: Path, emotions: list[str], transform=None):
        self.samples: list[tuple[Path, int]] = []
        self.emotions = emotions
        self.transform = transform

        for emotion in emotions:
            label_idx = LABEL2IDX[emotion]
            for p in sorted((root_dir / emotion).glob("*.png")):
                self.samples.append((p, label_idx))

        if not self.samples:
            raise RuntimeError(
                f"No training images found in {root_dir}. Run dataset generation first."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label_idx = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label_idx, dtype=torch.long)


def train_one(
    config: TrainConfig,
    data_root: Path,
    models_dir: Path,
):
    device = torch.device(config.device)

    # Transforms: scale to [-1, 1] to match Tanh in Generator.
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )

    dataset = EmojiFaceDataset(data_root, EMOTIONS, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,  # keep it beginner-friendly on Windows
        drop_last=True,
    )

    G = Generator(
        num_labels=len(EMOTIONS),
        noise_dim=config.noise_dim,
        embed_dim=config.g_embed_dim,
        img_channels=3,
        img_size=64,
    ).to(device)

    D = Discriminator(
        num_labels=len(EMOTIONS),
        embed_dim=config.d_embed_dim,
        img_channels=3,
    ).to(device)

    opt_G = optim.Adam(G.parameters(), lr=config.lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=config.lr, betas=(0.5, 0.999))

    bce = torch.nn.BCEWithLogitsLoss()

    G.train()
    D.train()

    for epoch in range(config.epochs):
        running_g = 0.0
        running_d = 0.0

        for real_imgs, labels in loader:
            real_imgs = real_imgs.to(device)
            labels = labels.to(device)

            batch_size = real_imgs.size(0)
            real_targets = torch.ones(batch_size, device=device)
            fake_targets = torch.zeros(batch_size, device=device)

            # ---- Train Discriminator ----
            opt_D.zero_grad(set_to_none=True)

            real_logits = D(real_imgs, labels)

            z = torch.randn(batch_size, config.noise_dim, device=device)
            fake_imgs = G(z, labels)
            fake_logits = D(fake_imgs.detach(), labels)

            loss_d = 0.5 * (bce(real_logits, real_targets) + bce(fake_logits, fake_targets))
            loss_d.backward()
            opt_D.step()

            # ---- Train Generator ----
            opt_G.zero_grad(set_to_none=True)
            fake_logits_for_g = D(fake_imgs, labels)
            loss_g = bce(fake_logits_for_g, real_targets)
            loss_g.backward()
            opt_G.step()

            running_g += loss_g.item()
            running_d += loss_d.item()

        avg_g = running_g / max(1, len(loader))
        avg_d = running_d / max(1, len(loader))
        print(f"Epoch {epoch + 1}/{config.epochs} | D loss: {avg_d:.4f} | G loss: {avg_g:.4f}")

    # Save checkpoint
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "cgan_emoji_checkpoint.pth"
    torch.save(
        {
            "generator_state_dict": G.state_dict(),
            "discriminator_state_dict": D.state_dict(),
            "config": {
                "num_labels": len(EMOTIONS),
                "noise_dim": config.noise_dim,
                "g_embed_dim": config.g_embed_dim,
                "d_embed_dim": config.d_embed_dim,
                "img_channels": 3,
                "img_size": 64,
                "emotions": EMOTIONS,
            },
        },
        ckpt_path,
    )
    print(f"Saved model checkpoint to: {ckpt_path}")


def main():
    parser = argparse.ArgumentParser(description="Train a tiny cGAN for emoji-style face generation.")
    parser.add_argument("--data-dir", type=str, default="backend/data/emoji_faces")
    parser.add_argument("--models-dir", type=str, default="backend/models")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--images-per-class", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    config = TrainConfig(
        epochs=args.epochs,
        images_per_class=args.images_per_class,
        batch_size=args.batch_size,
        device=args.device,
    )

    set_seed(config.seed)

    data_root = Path(args.data_dir)
    models_dir = Path(args.models_dir)

    ensure_dataset(data_root, EMOTIONS, images_per_class=config.images_per_class, seed=config.seed)
    train_one(config, data_root, models_dir)


if __name__ == "__main__":
    main()

