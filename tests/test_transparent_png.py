import importlib
import sys
import types
from unittest.mock import MagicMock


class _FakeArray:
    """Minimal array supporting shape/ndim/slicing when real numpy is unavailable."""

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 3 and item[2] == 0:
            return _FakeArray(self.shape[:2])
        if isinstance(item, tuple) and len(item) == 2 and all(isinstance(s, slice) for s in item):
            y_slice, x_slice = item
            h = (y_slice.stop or self.shape[0]) - (y_slice.start or 0)
            w = (x_slice.stop or self.shape[1]) - (x_slice.start or 0)
            return _FakeArray((h, w) + self.shape[2:])
        raise ValueError(f'Unsupported slice {item}')

    def __setitem__(self, item, value):
        if isinstance(item, tuple) and len(item) == 2 and all(isinstance(s, slice) for s in item):
            y_slice, x_slice = item
            h = (y_slice.stop or self.shape[0]) - (y_slice.start or 0)
            w = (x_slice.stop or self.shape[1]) - (x_slice.start or 0)
            target_shape = (h, w) + self.shape[2:]
            if getattr(value, 'shape', None) != target_shape:
                raise ValueError(
                    f'could not broadcast input array from shape {getattr(value, "shape", None)} '
                    f'into shape {target_shape}'
                )
            return
        raise ValueError(f'Unsupported assignment {item}')


def _make_fake_cv2():
    cv2_mod = types.ModuleType('cv2')
    cv2_mod.COLOR_GRAY2RGB = 8
    cv2_mod.COLOR_RGBA2RGB = 3

    def cvtColor(img, code):
        if code == cv2_mod.COLOR_GRAY2RGB:
            return _FakeArray((img.shape[0], img.shape[1], 3))
        if code == cv2_mod.COLOR_RGBA2RGB:
            return _FakeArray((img.shape[0], img.shape[1], 3))
        raise ValueError(f'Unexpected color conversion code {code}')

    def resize(img, target_size):
        w, h = target_size
        return _FakeArray((h, w) + img.shape[2:])

    cv2_mod.cvtColor = cvtColor
    cv2_mod.resize = resize
    return cv2_mod


def _import_deface_modules():
    """Import deface.centerface and deface.deface, using stubs only if runtime deps fail."""
    try:
        np_mod = importlib.import_module('numpy')
        if not hasattr(np_mod, 'ndarray'):
            raise ImportError('numpy')
        importlib.import_module('cv2')
        importlib.import_module('imageio')
        importlib.import_module('skimage.draw')
        return (
            importlib.import_module('deface.centerface'),
            importlib.import_module('deface.deface'),
            np_mod,
        )
    except Exception:
        pass

    sys.modules['deface._version'] = types.ModuleType('deface._version')
    sys.modules['deface._version'].__version__ = '0.0.0'

    np_mod = types.ModuleType('numpy')
    np_mod.ndarray = _FakeArray

    class _FakeBox:
        def __init__(self, coords):
            self.coords = list(coords)

        def astype(self, _dtype):
            return self.coords

    def _round_list(vals):
        class _Rounded:
            def __init__(self, items):
                self.items = [int(round(v)) for v in items]

            def astype(self, _dtype):
                return self.items

        return _Rounded(vals)

    np_mod.round = _round_list
    sys.modules['numpy'] = np_mod

    skimage_mod = types.ModuleType('skimage')
    skimage_draw = types.ModuleType('skimage.draw')
    skimage_draw.ellipse = lambda *a, **kw: ([], [])
    skimage_mod.draw = skimage_draw
    sys.modules['skimage'] = skimage_mod
    sys.modules['skimage.draw'] = skimage_draw

    cv2_mod = _make_fake_cv2()
    sys.modules['cv2'] = cv2_mod

    imageio_mod = types.ModuleType('imageio')
    imageio_v2 = types.ModuleType('imageio.v2')
    imageio_v3 = types.ModuleType('imageio.v3')
    imageio_plugins = types.ModuleType('imageio.plugins')
    imageio_ffmpeg = types.ModuleType('imageio.plugins.ffmpeg')
    imageio_ffmpeg.FfmpegFormat = types.SimpleNamespace(Reader=object, Writer=object)
    imageio_mod.v2 = imageio_v2
    imageio_mod.v3 = imageio_v3
    imageio_mod.plugins = imageio_plugins
    imageio_plugins.ffmpeg = imageio_ffmpeg
    imageio_mod.get_reader = MagicMock()
    imageio_mod.get_writer = MagicMock()
    imageio_mod.imsave = MagicMock()
    imageio_mod.imread = MagicMock()
    imageio_v2.imread = MagicMock()
    imageio_v3.immeta = MagicMock(return_value={})
    for mod_name, mod_obj in [
        ('imageio', imageio_mod),
        ('imageio.v2', imageio_v2),
        ('imageio.v3', imageio_v3),
        ('imageio.plugins', imageio_plugins),
        ('imageio.plugins.ffmpeg', imageio_ffmpeg),
    ]:
        sys.modules[mod_name] = mod_obj

    sys.modules.pop('deface.centerface', None)
    sys.modules.pop('deface.deface', None)
    return (
        importlib.import_module('deface.centerface'),
        importlib.import_module('deface.deface'),
        np_mod,
    )


centerface_mod, deface_mod, np_mod = _import_deface_modules()


def _make_array(shape):
    if hasattr(np_mod, 'zeros'):
        return np_mod.zeros(shape, dtype=np_mod.uint8)
    return _FakeArray(shape)


def _make_det(x1, y1, x2, y2, score=0.95):
    if hasattr(np_mod, 'array'):
        return np_mod.array([x1, y1, x2, y2, score], dtype=np_mod.float32)

    class _Det:
        def __getitem__(self, idx):
            if isinstance(idx, slice):
                return types.SimpleNamespace(astype=lambda _t: [x1, y1, x2, y2])
            return score

    return _Det()


def test_ensure_rgb_handles_grayscale_alpha_and_rgba():
    la_img = _make_array((16, 16, 2))
    gray_3d = _make_array((16, 16, 1))
    rgba_img = _make_array((16, 16, 4))
    rgb_img = _make_array((16, 16, 3))

    assert centerface_mod.ensure_rgb(la_img).shape == (16, 16, 3)
    assert centerface_mod.ensure_rgb(gray_3d).shape == (16, 16, 3)
    assert centerface_mod.ensure_rgb(rgba_img).shape == (16, 16, 3)
    assert centerface_mod.ensure_rgb(rgb_img).shape == (16, 16, 3)


def test_image_detect_strips_alpha_from_transparent_png_before_anonymizing(monkeypatch):
    rgba_frame = _make_array((100, 100, 4))
    rgb_replaceimg = _make_array((20, 20, 3))
    det = _make_det(10, 10, 50, 50)

    monkeypatch.setattr(deface_mod.iio, 'imread', lambda path, **kw: rgba_frame)
    imsave_mock = MagicMock()
    monkeypatch.setattr(deface_mod.imageio, 'imsave', imsave_mock)

    deface_mod.image_detect(
        ipath='transparent.png',
        opath='transparent_anonymized.png',
        centerface=MagicMock(return_value=([det], [])),
        threshold=0.2,
        replacewith='img',
        mask_scale=1.0,
        ellipse=False,
        draw_scores=False,
        enable_preview=False,
        keep_metadata=False,
        replaceimg=rgb_replaceimg,
    )

    saved_frame = imsave_mock.call_args[0][1]
    assert saved_frame.shape == (100, 100, 3)
