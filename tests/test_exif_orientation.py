import importlib
import sys
import types
from unittest.mock import MagicMock


class _StubFrame:
    def __init__(self, tag, c_contiguous=True):
        self.tag = tag
        self.flags = {'C_CONTIGUOUS': c_contiguous}

    def __eq__(self, other):
        return (
            isinstance(other, _StubFrame)
            and self.tag == other.tag
            and self.flags == other.flags
        )


def _stub_ascontiguousarray(arr):
    if isinstance(arr, _StubFrame) and not arr.flags['C_CONTIGUOUS']:
        return _StubFrame(arr.tag, c_contiguous=True)
    return arr


def _import_deface_module():
    """Import deface.deface, providing minimal stubs only if optional runtime deps are unavailable."""
    try:
        return importlib.import_module('deface.deface')
    except Exception:
        pass

    def ensure_stub(name, attrs=None):
        try:
            mod = importlib.import_module(name)
            if name == 'numpy' and not hasattr(mod, 'ndarray'):
                raise ImportError(name)
            return mod
        except Exception:
            mod = types.ModuleType(name)
            if attrs:
                for k, v in attrs.items():
                    setattr(mod, k, v)
            sys.modules[name] = mod
            return mod

    ensure_stub('deface._version', {'__version__': '0.0.0'})
    ensure_stub(
        'numpy',
        {
            'ndarray': _StubFrame,
            'round': round,
            'ascontiguousarray': _stub_ascontiguousarray,
        },
    )
    skimage_mod = ensure_stub('skimage')
    skimage_draw = ensure_stub('skimage.draw', {'ellipse': lambda *a, **kw: ([], [])})
    skimage_mod.draw = skimage_draw
    ensure_stub('cv2')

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
    return importlib.import_module('deface.deface')


deface_mod = _import_deface_module()


def _make_frame(marker, contiguous=True):
    if hasattr(deface_mod.np, 'full') and hasattr(deface_mod.np, 'rot90'):
        arr = deface_mod.np.full((6, 8, 3), marker, dtype=deface_mod.np.uint8)
        return arr if contiguous else deface_mod.np.rot90(arr, k=3)
    return _StubFrame(marker, c_contiguous=contiguous)


def _frames_equal(a, b):
    if hasattr(deface_mod.np, 'array_equal'):
        return deface_mod.np.array_equal(a, b)
    return a == b


def test_image_detect_requests_exif_rotation(monkeypatch):
    received_frames = []
    upright = _make_frame(1, contiguous=False)
    sideways = _make_frame(2, contiguous=True)
    expected = deface_mod.np.ascontiguousarray(upright)

    def fake_imread(path, **kwargs):
        if kwargs.get('rotate') is True:
            return upright
        return sideways

    def fake_centerface(frame, threshold=0.2):
        received_frames.append(frame)
        return [], []

    imsave_mock = MagicMock()
    monkeypatch.setattr(deface_mod.iio, 'imread', fake_imread)
    monkeypatch.setattr(deface_mod.imageio, 'imsave', imsave_mock)

    deface_mod.image_detect(
        ipath='portrait.jpg',
        opath='portrait_anonymized.jpg',
        centerface=fake_centerface,
        threshold=0.2,
        replacewith='none',
        mask_scale=1.3,
        ellipse=True,
        draw_scores=False,
        enable_preview=False,
        keep_metadata=False,
    )

    assert len(received_frames) == 1
    assert received_frames[0].flags['C_CONTIGUOUS'] is True
    assert _frames_equal(received_frames[0], expected)
    imsave_mock.assert_called_once()
    assert imsave_mock.call_args[0][0] == 'portrait_anonymized.jpg'
    assert imsave_mock.call_args[0][1].flags['C_CONTIGUOUS'] is True
    assert _frames_equal(imsave_mock.call_args[0][1], expected)


def test_image_detect_falls_back_when_plugin_rejects_rotate_kwarg(monkeypatch):
    calls = []
    fallback = _make_frame(3, contiguous=True)

    def fake_imread(path, **kwargs):
        calls.append(kwargs)
        if 'rotate' in kwargs:
            raise TypeError("unexpected keyword argument 'rotate'")
        return fallback

    centerface = MagicMock(return_value=([], []))
    imsave_mock = MagicMock()
    monkeypatch.setattr(deface_mod.iio, 'imread', fake_imread)
    monkeypatch.setattr(deface_mod.imageio, 'imsave', imsave_mock)

    deface_mod.image_detect(
        ipath='image.tif',
        opath='image_anonymized.tif',
        centerface=centerface,
        threshold=0.2,
        replacewith='none',
        mask_scale=1.3,
        ellipse=True,
        draw_scores=False,
        enable_preview=False,
        keep_metadata=False,
    )

    assert calls == [{'rotate': True}, {}]
    centerface.assert_called_once()
    assert _frames_equal(centerface.call_args[0][0], fallback)
    imsave_mock.assert_called_once()
    assert imsave_mock.call_args[0][0] == 'image_anonymized.tif'
    assert _frames_equal(imsave_mock.call_args[0][1], fallback)


def test_image_detect_resets_exif_orientation_when_keeping_metadata(monkeypatch):
    class FakeExif(dict):
        def load(self, data):
            assert data == b'raw-exif-with-orientation-6'
            self[274] = 6

        def tobytes(self):
            return f'exif-orientation-{self[274]}'.encode()

    fake_pil_image = types.SimpleNamespace(Exif=FakeExif)
    fake_pil = types.ModuleType('PIL')
    fake_pil.Image = fake_pil_image
    monkeypatch.setitem(sys.modules, 'PIL', fake_pil)
    monkeypatch.setitem(sys.modules, 'PIL.Image', types.ModuleType('PIL.Image'))
    sys.modules['PIL.Image'].Exif = FakeExif

    upright = _make_frame(4, contiguous=True)
    monkeypatch.setattr(deface_mod.iio, 'imread', lambda path, **kw: upright)
    monkeypatch.setattr(
        deface_mod.imageio.v3,
        'immeta',
        lambda path: {'exif': b'raw-exif-with-orientation-6'},
    )
    imsave_mock = MagicMock()
    monkeypatch.setattr(deface_mod.imageio, 'imsave', imsave_mock)

    deface_mod.image_detect(
        ipath='portrait.jpg',
        opath='portrait_anonymized.jpg',
        centerface=MagicMock(return_value=([], [])),
        threshold=0.2,
        replacewith='none',
        mask_scale=1.3,
        ellipse=True,
        draw_scores=False,
        enable_preview=False,
        keep_metadata=True,
    )

    imsave_mock.assert_called_once()
    assert imsave_mock.call_args[0][0] == 'portrait_anonymized.jpg'
    assert _frames_equal(imsave_mock.call_args[0][1], upright)
    assert imsave_mock.call_args[1] == {'exif': b'exif-orientation-1'}
