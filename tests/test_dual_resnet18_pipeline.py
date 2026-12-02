"""Tests for the dual_resnet18 plumbing: cropping, month encoding, the inference constraint, data loading.

These don't need a working model. Dataset tests are skipped when the data isn't downloaded.

Run: uv run pytest tests/test_dual_resnet18_pipeline.py
"""

import json  # fake MegaDetector output
import math  # expected sin/cos values
import random  # seeded jitter
from pathlib import Path  # tmp_path type hint

import numpy as np  # calibration toy data
import pandas as pd  # empty labels table
import pytest  # parametrize, skip
import torch  # tensors
import torch.nn.functional as F  # reference cross-entropy for dual_loss tests
from PIL import Image  # synthetic image without EXIF

from metrics.competition import compute_competition_f1  # submission must be scoreable
from models.dual_resnet18.constants import (  # label conventions
    ANTLERED,
    ANTLERLESS,
    YOUNG,
)
from models.dual_resnet18.cropping import (  # under test
    IMAGENET_MEAN_UINT8,
    jitter_bbox,
    square_crop,
    square_window,
)
from models.dual_resnet18.dataset import (  # under test
    ROOT,
    DualDeerDataset,
    Equalize,
    build_crop_transform,
    encode_month,
    is_grayscale,
    load_config,
)
from models.dual_resnet18.evaluate import expected_calibration_error  # under test
from models.dual_resnet18.inference import (  # under test
    CropJobs,
    constrained_prediction,
    jobs_from_folder,
    to_submission,
)
from models.dual_resnet18.losses import (  # under test
    dual_loss,
    inverse_frequency_weights,
)

W, H = 1600, 1200

CROP_CASES = {
    'centered': (0.4, 0.4, 0.2, 0.2),
    'left_edge': (0.0, 0.4, 0.2, 0.2),
    'right_edge': (0.8, 0.4, 0.2, 0.2),
    'top_edge': (0.4, 0.0, 0.2, 0.2),
    'bottom_edge': (0.4, 0.8, 0.2, 0.2),
    'corner': (0.85, 0.85, 0.15, 0.15),
    'taller_than_image': (0.3, 0.0, 0.3, 1.0),
    'wider_than_tall_image': (0.0, 0.2, 1.0, 0.5),
    'tiny': (0.5, 0.5, 0.003, 0.004),
}


@pytest.mark.parametrize('bbox', CROP_CASES.values(), ids=CROP_CASES.keys())
def test_square_window_contains_box_and_stays_inside_when_it_fits(bbox: tuple) -> None:
    """Full box lies inside the crop; if the side fits the image, the crop is fully inside the image."""
    x0, y0, side = square_window(img_w=W, img_h=H, bbox=bbox, margin=0.15)
    bx0, by0 = math.floor(bbox[0] * W), math.floor(bbox[1] * H)
    bx1, by1 = math.ceil((bbox[0] + bbox[2]) * W), math.ceil((bbox[1] + bbox[3]) * H)
    assert x0 <= bx0 and x0 + side >= bx1
    assert y0 <= by0 and y0 + side >= by1
    if side <= W:
        assert 0 <= x0 and x0 + side <= W
    if side <= H:
        assert 0 <= y0 and y0 + side <= H


@pytest.mark.parametrize('bbox', CROP_CASES.values(), ids=CROP_CASES.keys())
def test_square_crop_output_shape(bbox: tuple) -> None:
    """Every case resizes to 224x224 uint8, including the upsampled tiny box."""
    image = torch.randint(low=0, high=256, size=(3, H, W), dtype=torch.uint8)
    out = square_crop(image=image, bbox=bbox, margin=0.15, out_size=224)
    assert out.shape == (3, 224, 224) and out.dtype == torch.uint8


def test_edge_box_is_shifted_not_padded() -> None:
    """A box touching the left edge shifts the window to x0 = 0 instead of padding."""
    x0, _, _ = square_window(img_w=W, img_h=H, bbox=CROP_CASES['left_edge'], margin=0.15)
    assert x0 == 0


def test_oversized_side_pads_with_imagenet_mean() -> None:
    """A full-height box needs a side > image height: the overflow rows are the ImageNet mean color."""
    image = torch.zeros(3, H, W, dtype=torch.uint8)
    out = square_crop(image=image, bbox=CROP_CASES['taller_than_image'], margin=0.15, out_size=224)
    assert out[:, 0, 112].tolist() == list(IMAGENET_MEAN_UINT8)
    assert out[:, 112, 112].tolist() == [0, 0, 0]


def test_jitter_bbox_stays_in_image() -> None:
    """Jittered boxes are clipped to [0, 1] and keep positive size."""
    rng = random.Random(0)
    for _ in range(500):
        x, y, w, h = jitter_bbox(bbox=(0.9, 0.0, 0.1, 0.5), shift=0.10, scale=0.15, rng=rng)
        assert 0 <= x and 0 <= y and w > 0 and h > 0 and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9


def test_encode_month_wraps_and_handles_missing() -> None:
    """December is as close to January as February is; unknown month is the circle's center."""
    dec, jan, feb = (encode_month(month=m) for m in (12, 1, 2))
    assert torch.isclose((dec - jan).norm(), (feb - jan).norm())
    assert torch.isclose(jan.norm(), torch.tensor(1.0))
    assert encode_month(month=None).tolist() == [0.0, 0.0]


def test_constrained_prediction_worked_example() -> None:
    """Handoff worked example, in team label order (antler: [antlerless, antlered])."""
    out = constrained_prediction(
        p_age=torch.tensor([0.85, 0.15]),
        p_ant=torch.tensor([0.30, 0.70]),
        antler_conf_threshold=0.6,
        review_threshold=0.5,
    )
    assert out['label'] == 'adult_antlered'
    assert out['prob'] == pytest.approx(0.665, abs=1e-3)
    assert out['p_adult_antlerless'] == pytest.approx(0.285, abs=1e-3)
    assert out['p_young_antlerless'] == pytest.approx(0.050, abs=1e-3)
    assert out['removed_mass'] == pytest.approx(0.105, abs=1e-6)
    assert out['needs_review'] is False
    assert out['antler_status'] == 'determined'


def test_strong_disagreement_flags_review() -> None:
    """Both heads confident in the impossible combination: flagged, and still never predicted."""
    out = constrained_prediction(
        p_age=torch.tensor([0.2, 0.8]),
        p_ant=torch.tensor([0.1, 0.9]),
        antler_conf_threshold=0.6,
        review_threshold=0.5,
    )
    assert out['removed_mass'] == pytest.approx(0.72)
    assert out['needs_review'] is True
    assert out['label'] == 'adult_antlered'
    assert out['prob'] == pytest.approx(0.18 / 0.28, abs=1e-6)


@pytest.mark.parametrize(
    ('p_age', 'label', 'antler_pred'),
    [([0.3, 0.7], 'young_antlerless', ANTLERLESS), ([0.7, 0.3], 'adult_undetermined', ANTLERED)],
)
def test_unsure_antler_head_falls_back_to_age(p_age: list, label: str, antler_pred: int) -> None:
    """Antler confidence 0.55 < 0.6: young implies antlerless; adult is undetermined (antler_pred = argmax)."""
    out = constrained_prediction(
        p_age=torch.tensor(p_age), p_ant=torch.tensor([0.45, 0.55]), antler_conf_threshold=0.6, review_threshold=0.5
    )
    assert out['label'] == label and out['antler_status'] == 'undetermined' and out['antler_pred'] == antler_pred


def test_impossible_combination_never_predicted() -> None:
    """Across random head outputs, the final prediction is never antlered + young."""
    torch.manual_seed(0)
    for _ in range(2000):
        out = constrained_prediction(
            p_age=torch.rand(2).softmax(dim=0) if torch.rand(1) < 0.5 else torch.randn(2).mul(3).softmax(dim=0),
            p_ant=torch.randn(2).mul(3).softmax(dim=0),
            antler_conf_threshold=0.6,
            review_threshold=0.5,
        )
        assert not (out['age_pred'] == YOUNG and out['antler_pred'] == ANTLERED)
        valid = out['p_adult_antlerless'] + out['p_adult_antlered'] + out['p_young_antlerless']
        assert valid == pytest.approx(1.0, abs=1e-5)


def test_expected_calibration_error_on_calibrated_toy() -> None:
    """Confidence 0.8 with exactly 80% correct is perfectly calibrated (ECE 0); always-wrong is ECE 0.8."""
    confidence = np.full(100, 0.8)
    correct = np.array([True] * 80 + [False] * 20)
    assert expected_calibration_error(confidence=confidence, correct=correct)[0] == pytest.approx(0.0)
    assert expected_calibration_error(confidence=confidence, correct=~np.ones(100, bool))[0] == pytest.approx(0.8)


def test_unseen_image_full_frame_fallback(tmp_path: Path) -> None:
    """An image not in the CSV, with no EXIF and fallback 'full_frame': one full-frame job, no month."""
    Image.new('RGB', (64, 48), color=(10, 20, 30)).save(tmp_path / 'unseen.jpg')
    empty = pd.DataFrame(columns=['filename', 'bbox_origin_x', 'bbox_origin_y', 'bbox_width', 'bbox_height', 'month'])
    jobs = jobs_from_folder(folder=tmp_path, split_df=empty, detect_cfg={'fallback': 'full_frame'})
    assert len(jobs) == 1
    assert jobs[0]['bbox'] == (0.0, 0.0, 1.0, 1.0) and jobs[0]['no_detection'] and jobs[0]['month'] is None


def test_megadetector_json_to_jobs(tmp_path: Path) -> None:
    """Fake MegaDetector JSON: a known image keeps its GT box; unseen images get animal boxes above the
    threshold, highest confidence first (rank 0); person-only, below-threshold, and failed images
    (detections null) fall back to one full-frame job with no_detection."""
    img_dir = tmp_path / 'images'
    img_dir.mkdir()
    for name in ['known.jpg', 'two_deer.jpg', 'person_only.jpg', 'failed.jpg']:
        Image.new('RGB', (64, 48)).save(img_dir / name)
    two_deer = [
        {'category': '1', 'conf': 0.5, 'bbox': [0.6, 0.1, 0.2, 0.2]},
        {'category': '1', 'conf': 0.95, 'bbox': [0.1, 0.1, 0.3, 0.3]},
        {'category': '1', 'conf': 0.1, 'bbox': [0.0, 0.0, 0.05, 0.05]},
    ]
    whole = [0, 0, 1, 1]
    md = {
        'images': [
            {'file': str(img_dir / 'known.jpg'), 'detections': [{'category': '1', 'conf': 0.9, 'bbox': whole}]},
            {'file': str(img_dir / 'two_deer.jpg'), 'detections': two_deer},
            {'file': str(img_dir / 'person_only.jpg'), 'detections': [{'category': '2', 'conf': 0.99, 'bbox': whole}]},
            {'file': str(img_dir / 'failed.jpg'), 'failure': 'Failure image access', 'detections': None},
        ]
    }
    md_json = tmp_path / 'md.json'
    md_json.write_text(json.dumps(md))
    known_row = {'filename': 'known.jpg', 'bbox_origin_x': 0.2, 'bbox_origin_y': 0.3, 'bbox_width': 0.4}
    split_df = pd.DataFrame([known_row | {'bbox_height': 0.5, 'month': 6}])
    detect_cfg = {'fallback': 'megadetector', 'md_model': 'MDV5A', 'md_threshold': 0.2}
    jobs = jobs_from_folder(folder=img_dir, split_df=split_df, detect_cfg=detect_cfg, md_json=md_json, run_md=False)
    by_file: dict[str, list[dict]] = {}
    for job in jobs:
        by_file.setdefault(job['filename'], []).append(job)

    assert [j['source'] for j in by_file['known.jpg']] == ['gt']
    assert by_file['known.jpg'][0]['bbox'] == (0.2, 0.3, 0.4, 0.5) and by_file['known.jpg'][0]['month'] == 6
    assert [(j['conf'], j['detection_rank']) for j in by_file['two_deer.jpg']] == [(0.95, 0), (0.5, 1)]
    assert all(j['source'] == 'megadetector' and not j['no_detection'] for j in by_file['two_deer.jpg'])
    for name in ['person_only.jpg', 'failed.jpg']:
        assert len(by_file[name]) == 1
        assert by_file[name][0]['source'] == 'full_frame' and by_file[name][0]['no_detection']


CONFIG = load_config()
needs_data = pytest.mark.skipif(not (ROOT / CONFIG['paths']['split']).exists(), reason='split CSV not downloaded')


@needs_data
def test_dataset_item_matches_spec() -> None:
    """Each item has the documented fields, shapes, dtypes, and label ranges."""
    ds = DualDeerDataset(split='val', config=CONFIG)
    item = ds[0]
    assert item['image'].shape == (3, 224, 224) and item['image'].dtype == torch.float32
    assert item['month'].shape == (2,) and item['month'].dtype == torch.float32
    assert torch.isclose(item['month'].norm(), torch.tensor(1.0))
    assert item['age_label'].dtype == torch.int64 and item['age_label'].item() in (0, 1)
    assert item['antler_label'].item() in (0, 1)
    assert item['meta']['crop_source'] == 'gt'


@needs_data
def test_month_ablation_feeds_zeros() -> None:
    """use_month = false gives [0, 0] for every image."""
    cfg = CONFIG | {'data': CONFIG['data'] | {'use_month': False}}
    assert DualDeerDataset(split='val', config=cfg)[0]['month'].tolist() == [0.0, 0.0]


@needs_data
def test_no_antlered_young_in_labels() -> None:
    """The hard constraint assumes antlered + young never occurs in the ground truth."""
    df = DualDeerDataset(split='train', config=CONFIG).df
    assert not ((df['age_label'] == YOUNG) & (df['antler_label'] == ANTLERED)).any()


def _toy_logits_and_labels() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Small fixed batch: (age_logits, antler_logits, age_y, antler_y), logits requiring grad."""
    torch.manual_seed(0)
    age_logits = torch.randn(6, 2, requires_grad=True)
    antler_logits = torch.randn(6, 2, requires_grad=True)
    return age_logits, antler_logits, torch.tensor([0, 1, 0, 0, 1, 0]), torch.tensor([1, 0, 0, 1, 0, 0])


def test_inverse_frequency_weights() -> None:
    """Balanced counts give ones; the rare class gets the larger weight, and N / (K * n_k) holds."""
    assert torch.allclose(inverse_frequency_weights(counts=[50, 50]), torch.ones(2))
    w = inverse_frequency_weights(counts=[300, 100])
    assert torch.allclose(w, torch.tensor([400 / 600, 400 / 200]))


@pytest.mark.parametrize('lam', [0.0, 1.0, 2.5])
def test_dual_loss_is_weighted_sum_of_head_losses(lam: float) -> None:
    """total = CE_age + lam * CE_antler, and the returned parts are the per-head CEs."""
    age_logits, antler_logits, age_y, antler_y = _toy_logits_and_labels()
    total, l_age, l_ant = dual_loss(
        age_logits=age_logits, antler_logits=antler_logits, age_y=age_y, antler_y=antler_y, lam=lam
    )
    expected_age = F.cross_entropy(age_logits, age_y)
    expected_ant = F.cross_entropy(antler_logits, antler_y)
    assert torch.isclose(l_age, expected_age) and torch.isclose(l_ant, expected_ant)
    assert torch.isclose(total, expected_age + lam * expected_ant)


def test_dual_loss_uses_class_weights() -> None:
    """Class weights go to the matching head (swapping them would change the result)."""
    age_logits, antler_logits, age_y, antler_y = _toy_logits_and_labels()
    age_w, ant_w = torch.tensor([0.5, 3.0]), torch.tensor([0.8, 1.5])
    _, l_age, l_ant = dual_loss(
        age_logits=age_logits, antler_logits=antler_logits, age_y=age_y, antler_y=antler_y,
        age_weight=age_w, antler_weight=ant_w,
    )
    assert torch.isclose(l_age, F.cross_entropy(age_logits, age_y, weight=age_w))
    assert torch.isclose(l_ant, F.cross_entropy(antler_logits, antler_y, weight=ant_w))


def test_dual_loss_backprop_reaches_both_heads_and_parts_are_detached() -> None:
    """One backward on total gives gradients to both heads' logits; the logged parts carry no graph."""
    age_logits, antler_logits, age_y, antler_y = _toy_logits_and_labels()
    total, l_age, l_ant = dual_loss(
        age_logits=age_logits, antler_logits=antler_logits, age_y=age_y, antler_y=antler_y
    )
    total.backward()
    assert age_logits.grad.abs().sum() > 0 and antler_logits.grad.abs().sum() > 0
    assert not l_age.requires_grad and not l_ant.requires_grad


def test_equalize_spreads_low_contrast_crop() -> None:
    """A dark, low-contrast uint8 crop is stretched toward the full 0-255 range; off by default."""
    torch.manual_seed(0)
    dark = torch.randint(low=20, high=60, size=(3, 32, 32), dtype=torch.uint8)
    off = build_crop_transform(train=False, aug={})
    on = build_crop_transform(train=False, aug={}, equalize=True)
    assert on(dark).std() > 2 * off(dark).std()
    assert torch.equal(off(dark), build_crop_transform(train=False, aug={}, equalize=False)(dark))


def test_inference_uses_same_equalize_setting_as_training() -> None:
    """Preprocessing must match between DualDeerDataset (eval mode) and inference CropJobs."""
    from models.dual_resnet18.inference import CropJobs  # inference-side transform

    torch.manual_seed(0)
    dark = torch.randint(low=20, high=60, size=(3, 32, 32), dtype=torch.uint8)
    jobs = CropJobs(jobs=[], data_cfg={'equalize': True})
    expected = build_crop_transform(train=False, aug={}, equalize=True)(dark)
    assert torch.equal(jobs.transform(dark), expected)


def test_to_submission_one_row_per_image_in_kaggle_format() -> None:
    """Only rank-0 detections are kept, labels become Kaggle strings, and the result scores with the official
    metric (a second, lower-ranked detection must not create a duplicate row)."""
    preds = pd.DataFrame(
        {
            'filename': ['a.jpg', 'a.jpg', 'b.jpg', 'c.jpg'],
            'detection_rank': [0, 1, 0, 0],
            'age_pred': [0, 1, 1, 0],
            'antler_pred': [1, 0, 0, 0],
            'day_night': ['night', 'night', 'day', 'day'],
        }
    )
    sub = to_submission(preds=preds)
    assert sub.columns.tolist() == ['filename', 'age_status', 'antler_status', 'day_night']
    assert sub['filename'].tolist() == ['a.jpg', 'b.jpg', 'c.jpg']
    assert sub[['age_status', 'antler_status']].values.tolist() == [
        ['ADULT', 'ANTLERED'],
        ['YOUNG', 'ANTLERLESS'],
        ['ADULT', 'ANTLERLESS'],
    ]
    truth = sub[['filename', 'age_status', 'antler_status']]
    assert compute_competition_f1(solution=truth, submission=sub) == pytest.approx(1.0)


def test_crop_jobs_flags_night_images(tmp_path: Path) -> None:
    """CropJobs returns is_grayscale of the crop: a gray (IR-like) image is night, a colored one is day."""
    torch.manual_seed(0)
    gray = torch.randint(low=20, high=200, size=(48, 64), dtype=torch.uint8)
    Image.fromarray(gray.numpy()).convert('RGB').save(tmp_path / 'night.png')
    color = torch.randint(low=20, high=200, size=(48, 64, 3), dtype=torch.uint8)
    Image.fromarray(color.numpy()).save(tmp_path / 'day.png')
    data_cfg = {'crop_method': 'square', 'margin': 0.15, 'image_size': 32, 'use_month': False, 'equalize': False}
    jobs = [{'path': tmp_path / name, 'bbox': (0.2, 0.2, 0.5, 0.5), 'month': None} for name in ['night.png', 'day.png']]
    ds = CropJobs(jobs=jobs, data_cfg=data_cfg)
    assert [ds[i][2] for i in range(2)] == [True, False]


def _gray_and_color_crops() -> tuple[torch.Tensor, torch.Tensor]:
    """A dark low-contrast gray crop with a padded (ImageNet-mean) strip, and a dark color crop."""
    torch.manual_seed(0)
    gray = torch.randint(low=20, high=60, size=(1, 64, 64), dtype=torch.uint8).expand(3, -1, -1).clone()
    gray[:, :, :20] = torch.tensor(IMAGENET_MEAN_UINT8, dtype=torch.uint8).view(3, 1, 1)
    color = torch.randint(low=20, high=60, size=(3, 64, 64), dtype=torch.uint8)
    color[0] += 30
    return gray, color


def test_is_grayscale_ignores_padding() -> None:
    """A gray crop stays gray despite a colored padding strip; a color crop is not gray."""
    gray, color = _gray_and_color_crops()
    assert is_grayscale(image=gray)
    assert not is_grayscale(image=color)


@pytest.mark.parametrize('mode', ['global_night', 'clahe_night'])
def test_night_only_equalize_leaves_day_crops_untouched(mode: str) -> None:
    """Night-only modes change gray crops and return color crops unchanged."""
    gray, color = _gray_and_color_crops()
    eq = Equalize(mode=mode)
    assert torch.equal(eq(color), color)
    assert not torch.equal(eq(gray), gray)


def test_clahe_boosts_contrast_and_keeps_gray_gray() -> None:
    """CLAHE raises contrast of a gray crop and its output stays exactly gray (R == G == B)."""
    gray, _ = _gray_and_color_crops()
    out = Equalize(mode='clahe')(gray)
    assert out.dtype == torch.uint8 and out.shape == gray.shape
    assert out[:, :, 20:].float().std() > 1.5 * gray[:, :, 20:].float().std()
    assert torch.equal(out[0], out[1]) and torch.equal(out[0], out[2])


def test_clahe_on_color_crop_keeps_dominant_channel() -> None:
    """CLAHE on color crops works on lightness only, so a red-tinted crop stays red-dominant."""
    _, color = _gray_and_color_crops()
    out = Equalize(mode='clahe')(color).float().mean(dim=(1, 2))
    assert out[0] > out[1] and out[0] > out[2]


def test_unknown_equalize_mode_raises() -> None:
    """Typos in the config fail loudly instead of silently disabling equalization."""
    with pytest.raises(ValueError):
        Equalize(mode='clahee')


def test_binary_f1_matches_sklearn() -> None:
    """The fast F1 used in the bootstrap equals sklearn's class-1 F1, including the no-positives case."""
    from sklearn.metrics import f1_score  # reference implementation

    from scripts.compare_dual_runs import binary_f1  # under test

    rng = np.random.default_rng(0)
    for _ in range(20):
        y, p = rng.integers(0, 2, 50), rng.integers(0, 2, 50)
        assert binary_f1(y_true=y, y_pred=p) == pytest.approx(f1_score(y, p, zero_division=0))
    zeros = np.zeros(10, dtype=int)
    assert binary_f1(y_true=zeros, y_pred=zeros) == 0.0


def test_paired_bootstrap_ci_identical_and_clearly_better() -> None:
    """Same predictions give exactly [0, 0]; a perfect run vs a coin-flip run gives an interval above 0."""
    from scripts.compare_dual_runs import paired_bootstrap_ci  # under test

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    noisy = np.where(rng.random(200) < 0.5, y, 1 - y)
    assert paired_bootstrap_ci(y_true=y, pred_a=noisy, pred_b=noisy, n_boot=200) == (0.0, 0.0)
    lo, hi = paired_bootstrap_ci(y_true=y, pred_a=noisy, pred_b=y, n_boot=200)
    assert 0 < lo <= hi
