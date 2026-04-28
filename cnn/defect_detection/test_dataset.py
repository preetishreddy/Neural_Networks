import sys
sys.path.append(".")  # lets Python find the src/ package from project root

from src.dataset import create_mvtec_datasets
from torch.utils.data import DataLoader

# Create datasets for the bottle category
datasets = create_mvtec_datasets(
    data_root="data/mvtec",
    category="bottle",
    image_size=300,
    val_split=0.2,
    seed=42
)

# Create a DataLoader for the test set
# batch_size=4: load 4 images at a time
# shuffle=False: don't shuffle test data (we want consistent ordering)
# num_workers=0: on Windows, always start with 0.
#   num_workers > 0 uses multiprocessing, which has issues on Windows
#   unless wrapped in if __name__ == "__main__". Start with 0, increase later.
test_loader = DataLoader(
    datasets["test"],
    batch_size=4,
    shuffle=False,
    num_workers=0
)

# Grab one batch and inspect it
images, labels = next(iter(test_loader))

print(f"\nBatch shape: {images.shape}")
# Expected: torch.Size([4, 3, 300, 300])
# 4 images, 3 channels (RGB), 300x300 pixels

print(f"Labels: {labels}")
# Expected: tensor of 0s and 1s

print(f"Image dtype: {images.dtype}")
# Expected: torch.float32

print(f"Image value range: [{images.min():.3f}, {images.max():.3f}]")
# Expected: roughly [-2.1, 2.5] after ImageNet normalization
# NOT [0, 255] — that would mean normalization didn't apply