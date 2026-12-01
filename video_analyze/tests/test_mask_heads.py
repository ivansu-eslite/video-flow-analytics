"""mask_heads 的測試：遮蔽計算、整條流程（假偵測器）、權重檢查、ffmpeg 參數、預設值。

邊界：畫面是隨機或單色的合成資料、偵測器是假的；CI 沒有 GPU 與 ffmpeg，所以
`main()` 只測不需要它們的失敗路徑（輸入不存在、輸出等於輸入）。**沒有測試守的**：
`--start`／`--duration` 對到的格數、ffmpeg 管線中途結束與結束碼、讀不滿要求格數時
的失敗、`.pt` 權重載入與真實偵測——這幾項靠在開發機實跑驗（見 PR 的 Verification）。
"""

import mask_heads as mh
import numpy as np
import pytest

GRAY = mh.FILL_COLOR


def _frame(h=100, w=200):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _args(**kw):
    ns = mh.build_parser().parse_args(["in.mkv", "out.mp4", "--weights", "w.pt"])
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def _is_gray(img):
    return bool((img == np.array(GRAY, dtype=np.uint8)).all())


# --- window_boxes ---------------------------------------------------------

def test_window_boxes_hold_zero_uses_current_frame_only():
    hist = [np.array([[0, 0, 1, 1]]), np.array([[2, 2, 3, 3]])]
    assert mh.window_boxes(hist, 0).tolist() == [[2, 2, 3, 3]]


def test_window_boxes_hold_three_excludes_older_frames():
    hist = [np.array([[i, i, i + 1, i + 1]]) for i in range(6)]
    got = mh.window_boxes(hist, 3)
    assert got[:, 0].tolist() == [2, 3, 4, 5]


def test_window_boxes_hold_larger_than_history():
    hist = [np.array([[0, 0, 1, 1]])]
    assert len(mh.window_boxes(hist, 10)) == 1
    assert mh.window_boxes([], 3).shape == (0, 4)


def test_negative_hold_rejected_by_parser():
    with pytest.raises(SystemExit):
        mh.build_parser().parse_args(["i", "o", "--weights", "w.pt", "--hold", "-1"])


# --- expand_boxes ---------------------------------------------------------

def test_expand_boxes_grows_and_clamps_to_frame():
    rects = mh.expand_boxes(np.array([[0, 0, 40, 40]]), 0.5, 200, 100)
    assert rects == [(0, 0, 50, 50)]
    rects = mh.expand_boxes(np.array([[180, 80, 200, 100]]), 0.5, 200, 100)
    assert rects == [(175, 75, 200, 100)]


def test_expand_boxes_drops_zero_area_and_out_of_frame():
    boxes = np.array([[10, 10, 10, 30], [300, 300, 320, 320], [10, 10, 20, 20]])
    rects = mh.expand_boxes(boxes, 0.0, 200, 100)
    assert rects == [(10, 10, 20, 20)]


def test_expand_boxes_empty():
    assert mh.expand_boxes(np.zeros((0, 4)), 0.25, 200, 100) == []


# --- apply_mask -----------------------------------------------------------

@pytest.mark.parametrize("style", mh.STYLES)
@pytest.mark.parametrize("shape", mh.SHAPES)
def test_apply_mask_leaves_outside_untouched(style, shape):
    frame = _frame()
    before = frame.copy()
    mh.apply_mask(frame, [(50, 20, 90, 60)], style, shape)
    outside = np.ones(frame.shape[:2], dtype=bool)
    outside[20:60, 50:90] = False
    assert (frame[outside] == before[outside]).all()
    assert not (frame[20:60, 50:90] == before[20:60, 50:90]).all()


def test_fill_rect_is_uniform_gray():
    frame = _frame()
    mh.apply_mask(frame, [(50, 20, 90, 60)], "fill", "rect")
    assert _is_gray(frame[20:60, 50:90])


def test_ellipse_corners_unchanged_center_masked():
    frame = _frame()
    before = frame.copy()
    mh.apply_mask(frame, [(50, 20, 90, 60)], "fill", "ellipse")
    for y, x in [(20, 50), (20, 89), (59, 50), (59, 89)]:
        assert (frame[y, x] == before[y, x]).all()
    assert tuple(frame[40, 70]) == GRAY


def test_mosaic_is_blocky_not_original():
    frame = _frame()
    mh.apply_mask(frame, [(0, 0, 60, 60)], "mosaic", "rect", blocks=6)
    # 60/6 = 10：每個 10×10 小塊內顏色相同
    assert (frame[0:10, 0:10] == frame[0, 0]).all()
    assert (frame[10:20, 10:20] == frame[10, 10]).all()


def test_mosaic_ellipse_corners_unchanged():
    frame = _frame()
    before = frame.copy()
    mh.apply_mask(frame, [(0, 0, 60, 60)], "mosaic", "ellipse")
    assert (frame[0, 0] == before[0, 0]).all()


# --- mask_frames（假偵測器）------------------------------------------------

def _run(hold, report_on):
    """5 格；偵測器只在 report_on 那一格（0 起算）回報一個框。"""
    frames = [np.full((100, 200, 3), 50, dtype=np.uint8) for _ in range(5)]
    state = {"i": -1}

    def detect(_frame):
        state["i"] += 1
        if state["i"] == report_on:
            return np.array([[50.0, 20.0, 90.0, 60.0]])
        return np.zeros((0, 4))

    args = _args(hold=hold, grow=0.0)
    out = list(mh.mask_frames(frames, detect, args))
    return [_is_gray(f[20:60, 50:90]) for f, _ in out], out


def test_hold_three_masks_reported_frame_and_next_three():
    masked, _ = _run(hold=3, report_on=1)
    assert masked == [False, True, True, True, True]


def test_hold_zero_masks_only_reported_frame():
    masked, _ = _run(hold=0, report_on=1)
    assert masked == [False, True, False, False, False]


def test_unreported_area_stays_unchanged():
    _, out = _run(hold=3, report_on=1)
    frame, _ = out[1]
    assert (frame[0:20] == 50).all() and (frame[:, :50] == 50).all()


def test_mask_frames_reports_rect_count():
    _, out = _run(hold=3, report_on=1)
    assert [n for _, n in out] == [0, 1, 1, 1, 1]


# --- check_head_class ------------------------------------------------------

def test_check_head_class_accepts_head():
    mh.check_head_class({0: "head", 1: "vbody", 2: "fbody"})


def test_check_head_class_rejects_person_weights():
    with pytest.raises(SystemExit, match="person"):
        mh.check_head_class({0: "person", 1: "bicycle"})


# --- encoder_args ----------------------------------------------------------

@pytest.mark.parametrize("encoder", mh.ENCODERS)
def test_encoder_args_color_conversion_and_no_audio(encoder):
    cmd = mh.encoder_args("o.mp4", 1920, 1080, 15.0, encoder)
    assert "scale=out_color_matrix=bt709:out_range=tv" in cmd
    assert cmd[cmd.index("-pix_fmt", cmd.index("-vf")) + 1] == "yuv420p"
    assert "-an" in cmd
    assert cmd[cmd.index("-c:v") + 1] == encoder
    assert cmd[-1] == "o.mp4"


def test_nvenc_preset_only_for_nvenc():
    nv = mh.encoder_args("o.mp4", 10, 10, 15.0, "hevc_nvenc")
    cpu = mh.encoder_args("o.mp4", 10, 10, 15.0, "libx265")
    assert "p5" in nv
    assert "p5" not in cpu
    assert "medium" in cpu


# --- 預設值 ----------------------------------------------------------------

def test_parser_defaults():
    a = mh.build_parser().parse_args(["i", "o", "--weights", "w.pt"])
    assert (a.style, a.shape, a.hold, a.encoder) == ("fill", "rect", 3, "hevc_nvenc")
    assert (a.grow, a.conf, a.imgsz) == (0.25, 0.15, 1280)


# --- 審查補的案例 -----------------------------------------------------------

def test_expand_boxes_floors_and_ceils_fractional_coordinates():
    rects = mh.expand_boxes(np.array([[10.6, 20.6, 30.2, 40.2]]), 0.0, 200, 100)
    assert rects == [(10, 20, 31, 41)]  # 往外取整，不會留下沒遮到的邊緣像素


def test_mosaic_small_box_falls_back_to_fill():
    frame = _frame()
    mh.apply_mask(frame, [(10, 10, 14, 14)], "mosaic", "rect")  # 4×4，比 6×6 格還小
    assert _is_gray(frame[10:14, 10:14])


def test_negative_grow_rejected_by_parser():
    with pytest.raises(SystemExit):
        mh.build_parser().parse_args(["i", "o", "--weights", "w.pt", "--grow", "-1"])


def test_main_refuses_output_same_as_input(tmp_path, capsys):
    src = tmp_path / "a.mkv"
    src.write_bytes(b"original")
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x")
    assert mh.main([str(src), str(src), "--weights", str(weights)]) == 1
    assert src.read_bytes() == b"original"  # 原片沒被動到
    assert '"ok": false' in capsys.readouterr().out


def test_main_fails_when_input_missing(tmp_path, capsys):
    code = mh.main([str(tmp_path / "no.mkv"), str(tmp_path / "o.mp4"), "--weights", "w.pt"])
    assert code == 1
    assert '"ok": false' in capsys.readouterr().out


def test_main_refuses_output_hardlinked_to_input(tmp_path):
    src = tmp_path / "a.mkv"
    src.write_bytes(b"original")
    link = tmp_path / "b.mp4"
    link.hardlink_to(src)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x")
    assert mh.main([str(src), str(link), "--weights", str(weights)]) == 1
    assert src.read_bytes() == b"original"
