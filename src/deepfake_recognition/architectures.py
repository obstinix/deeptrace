DEFAULT_ARCHITECTURE = "efficientnet_b0"

SUPPORTED_ARCHITECTURES = {
    "efficientnet_b0": "checkpoints/efficientnet_b0/best.pth",
    "efficientnet_b3": "checkpoints/efficientnet_b3/best.pth",
    "vit_b16":         "checkpoints/vit_b16/best.pth",
}

IMAGE_SIZES = {"efficientnet_b0": 224, "efficientnet_b3": 300, "vit_b16": 224}
