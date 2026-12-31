"""The models this project trains and serves. No heavy imports, so the API can read it at start-up."""

DEFAULT_ARCHITECTURE = "efficientnet_b0"

SUPPORTED_ARCHITECTURES = {
    "efficientnet_b0": "checkpoints/efficientnet_b0/best.pth",
    "efficientnet_b3": "checkpoints/efficientnet_b3/best.pth",
    "vit_b16":         "checkpoints/vit_b16/best.pth",
}

# Input side in pixels
IMAGE_SIZES = {"efficientnet_b0": 224, "efficientnet_b3": 300, "vit_b16": 224}
