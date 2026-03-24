import torch
import torch.nn as nn

# Emotion labels we support in this demo.
EMOTIONS = ["happy", "sad", "angry", "surprised"]
LABEL2IDX = {e: i for i, e in enumerate(EMOTIONS)}
IDX2LABEL = {i: e for e, i in LABEL2IDX.items()}


def normalize_emotion(text: str) -> str:
    """Normalize user input into a supported emotion string."""
    return (text or "").strip().lower()


class Generator(nn.Module):
    """
    Conditional Generator.

    Inputs:
      - z: noise vector (B, noise_dim)
      - labels: integer emotion ids (B,)

    Output:
      - 64x64 RGB image (B, 3, 64, 64) in [-1, 1] range (Tanh output)
    """

    def __init__(
        self,
        num_labels: int,
        noise_dim: int = 100,
        embed_dim: int = 16,
        img_channels: int = 3,
        img_size: int = 64,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.img_channels = img_channels

        # Embed label -> (B, embed_dim), then concatenate to noise vector.
        self.label_emb = nn.Embedding(num_labels, embed_dim)

        # We'll first project into a 4x4 "feature map", then upsample to 64x64.
        self.fc = nn.Sequential(
            nn.Linear(noise_dim + embed_dim, 256 * 4 * 4),
            nn.ReLU(True),
        )

        self.deconv = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(32, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)  # (B, embed_dim)
        x = torch.cat([z, emb], dim=1)  # (B, noise_dim+embed_dim)
        x = self.fc(x)  # (B, 256*4*4)
        x = x.view(x.size(0), 256, 4, 4)
        return self.deconv(x)  # (B, 3, 64, 64)


class Discriminator(nn.Module):
    """
    Conditional Discriminator using a "projection" style conditioning:

      D(x, y) = f(x) + <v(y), f(x)>

    where f(x) is an image feature vector.
    """

    def __init__(
        self,
        num_labels: int,
        embed_dim: int = 256,
        img_channels: int = 3,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.conv = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(img_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 8x8 -> 4x4
            nn.Conv2d(128, embed_dim, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Map feature vector -> 1 logit.
        self.fc = nn.Linear(embed_dim, 1)
        # Embed labels into the same feature space dimension.
        self.label_emb = nn.Embedding(num_labels, embed_dim)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)  # (B, embed_dim, 4, 4)
        feat = torch.mean(feat, dim=(2, 3))  # global avg pool -> (B, embed_dim)
        out = self.fc(feat).squeeze(1)  # (B,)
        proj = torch.sum(feat * self.label_emb(labels), dim=1)  # (B,)
        return out + proj  # logits (no sigmoid)

