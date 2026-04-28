from pathlib import Path

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


GOOD_LABEL = 0
DEFECT_LABEL = 1


def get_train_transforms(image_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5,
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ])


def create_mvtec_datasets(
    data_root: str,
    category: str,
    image_size: int = 300,
    val_split: float = 0.2,
    seed: int = 42
) -> dict:
    """
    Create balanced train/val/test datasets for one MVTec category.

    The problem with MVTec's original split:
        - train/ contains ONLY good images (no defects)
        - Training a classifier on good-only data is meaningless

    Our solution:
        - Good images for training: from train/good/
        - Defective images for training: from test/<defect_folders>/
        - We split BOTH groups 80/20 into train and val
        - Test set: a held-out portion of both good and defective

    This gives us a balanced, realistic classification dataset.
    """
    import random
    from torch.utils.data import Subset

    random.seed(seed)

    category_path = Path(data_root) / category
    train_path = category_path / "train"
    test_path = category_path / "test"

    # ── Collect all good image paths (from train/good/)
    good_dir = train_path / "good"
    good_paths = sorted([
        p for p in good_dir.iterdir()
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ])

    # ── Collect all defective image paths (from test/<defect_type>/)
    defect_paths = []
    for folder in sorted(test_path.iterdir()):
        if folder.is_dir() and folder.name != "good":
            defect_paths.extend(sorted([
                p for p in folder.iterdir()
                if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
            ]))

    # ── Also collect test good images (held out for test set only)
    test_good_paths = sorted([
        p for p in (test_path / "good").iterdir()
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ])

    print(f"\nCategory '{category}' image counts:")
    print(f"  Good (train pool):     {len(good_paths)}")
    print(f"  Defective (all):       {len(defect_paths)}")
    print(f"  Good (test pool):      {len(test_good_paths)}")

    # ── Split good images into train/val
    random.shuffle(good_paths)
    val_good_count = int(len(good_paths) * val_split)
    val_good = good_paths[:val_good_count]
    train_good = good_paths[val_good_count:]

    # ── Split defective images into train/val/test
    random.shuffle(defect_paths)
    val_defect_count = int(len(defect_paths) * val_split)
    test_defect_count = int(len(defect_paths) * val_split)
    val_defect = defect_paths[:val_defect_count]
    test_defect = defect_paths[val_defect_count:val_defect_count + test_defect_count]
    train_defect = defect_paths[val_defect_count + test_defect_count:]

    # ── Build path+label lists for each split
    train_items = (
        [(p, GOOD_LABEL) for p in train_good] +
        [(p, DEFECT_LABEL) for p in train_defect]
    )
    val_items = (
        [(p, GOOD_LABEL) for p in val_good] +
        [(p, DEFECT_LABEL) for p in val_defect]
    )
    test_items = (
        [(p, GOOD_LABEL) for p in test_good_paths] +
        [(p, DEFECT_LABEL) for p in test_defect]
    )

    # Shuffle so batches contain a mix of classes
    random.shuffle(train_items)
    random.shuffle(val_items)

    print(f"\nDataset split summary for '{category}':")
    print(f"  Train: {len(train_items)} "
          f"(good: {sum(1 for _,l in train_items if l==0)}, "
          f"defective: {sum(1 for _,l in train_items if l==1)})")
    print(f"  Val:   {len(val_items)} "
          f"(good: {sum(1 for _,l in val_items if l==0)}, "
          f"defective: {sum(1 for _,l in val_items if l==1)})")
    print(f"  Test:  {len(test_items)} "
          f"(good: {sum(1 for _,l in test_items if l==0)}, "
          f"defective: {sum(1 for _,l in test_items if l==1)})")

    # ── Create datasets using a flat list version of MVTecDataset
    train_dataset = MVTecFlatDataset(
        train_items, get_train_transforms(image_size), split="train"
    )
    val_dataset = MVTecFlatDataset(
        val_items, get_val_transforms(image_size), split="val"
    )
    test_dataset = MVTecFlatDataset(
        test_items, get_val_transforms(image_size), split="test"
    )

    return {"train": train_dataset, "val": val_dataset, "test": test_dataset}


class MVTecFlatDataset(Dataset):
    """
    Dataset that takes a pre-built list of (path, label) pairs.

    Used by create_mvtec_datasets() which needs fine-grained control
    over which images go into which split — more flexible than
    directory scanning.
    """

    def __init__(self, items: list, transform: A.Compose, split: str = "train"):
        self.items = items        # List of (Path, label) tuples
        self.transform = transform
        self.split = split

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, label = self.items[idx]

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Could not load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, label