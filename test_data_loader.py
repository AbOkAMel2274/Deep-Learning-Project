
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from data_loader import BATCH_SIZE, IMG_SIZE, SPLIT_FILE, get_datasets, get_loaders


def test_split_sizes_match_csv():
    train_ds, val_ds, test_ds = get_datasets()
    if any(d.n_missing for d in (train_ds, val_ds, test_ds)):
        print("   (skipped ratio check: only a sample of the images is on disk)")
        return
    total = len(train_ds) + len(val_ds) + len(test_ds)
    assert abs(len(train_ds) / total - 0.70) < 0.01
    assert abs(len(val_ds) / total - 0.15) < 0.01
    assert abs(len(test_ds) / total - 0.15) < 0.01


def test_no_path_overlap_between_splits():
    train_ds, val_ds, test_ds = get_datasets()
    t, v, s = (set(d.df["image_path"]) for d in (train_ds, val_ds, test_ds))
    assert t.isdisjoint(v) and t.isdisjoint(s) and v.isdisjoint(s)


def test_labels_are_binary():
    for ds in get_datasets():
        assert set(ds.labels()) <= {0, 1}


def test_batch_shape_and_dtype():
    train_loader, _, _ = get_loaders(batch_size=BATCH_SIZE, num_workers=0)
    images, labels = next(iter(train_loader))
    assert images.shape[1:] == (3, IMG_SIZE, IMG_SIZE)
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64


def test_samplers_shuffle_only_train():
    train_loader, val_loader, test_loader = get_loaders(num_workers=0)
    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(val_loader.sampler, SequentialSampler)
    assert isinstance(test_loader.sampler, SequentialSampler)


def test_eval_is_deterministic():
    _, val_ds, _ = get_datasets()
    a, _ = val_ds[0]
    b, _ = val_ds[0]
    assert torch.equal(a, b), "val/test must NOT be augmented"


def test_train_is_augmented():
    train_ds, _, _ = get_datasets()
    first, _ = train_ds[0]
    assert any(not torch.equal(first, train_ds[0][0]) for _ in range(20)), \
        "train samples never changed -> augmentation is not working"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"Using {SPLIT_FILE}\n")
    for t in tests:
        t()
        print(f"[PASS] {t.__name__}")
    print("\nALL DATA LOADER TESTS PASSED")
