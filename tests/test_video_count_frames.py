import importlib
import sys
import types
from unittest.mock import MagicMock


def _import_deface_module():
    """Import deface.deface, providing minimal stubs only if optional runtime deps are unavailable."""
    try:
        return importlib.import_module('deface.deface')
    except Exception:
        pass

    def ensure_stub(name, attrs=None):
        try:
            mod = importlib.import_module(name)
            # Detect broken namespace packages (e.g., missing numpy files in tools_venv)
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
    np_mod = ensure_stub('numpy', {'ndarray': object, 'round': round})
    sys.modules['numpy'] = np_mod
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


def test_video_detect_falls_back_when_count_frames_raises_runtime_error(monkeypatch):
    frames = ['frame1', 'frame2']
    reader = MagicMock()
    reader.get_meta_data.return_value = {'size': (64, 64), 'fps': 30}
    reader.iter_data.return_value = iter(frames)
    reader.count_frames.side_effect = RuntimeError('Could not get number of frames')

    writer = MagicMock()
    centerface = MagicMock(return_value=([], []))
    tqdm_calls = []

    real_tqdm = deface_mod.tqdm.tqdm

    def spy_tqdm(*args, **kwargs):
        tqdm_calls.append(kwargs.get('total'))
        return real_tqdm(*args, **kwargs)

    monkeypatch.setattr(deface_mod.imageio, 'get_reader', MagicMock(return_value=reader))
    monkeypatch.setattr(deface_mod.imageio, 'get_writer', MagicMock(return_value=writer))
    monkeypatch.setattr(deface_mod.tqdm, 'tqdm', spy_tqdm)

    deface_mod.video_detect(
        ipath='input.mp4',
        opath='output.mp4',
        centerface=centerface,
        threshold=0.2,
        enable_preview=False,
        cam=False,
        nested=False,
        replacewith='none',
        mask_scale=1.3,
        ellipse=True,
        draw_scores=False,
        ffmpeg_config={'codec': 'libx264'},
        disable_progress_output=True,
    )

    assert tqdm_calls == [None]
    assert centerface.call_count == 2
    assert writer.append_data.call_count == 2
    reader.close.assert_called_once()
    writer.close.assert_called_once()


def test_video_detect_uses_frame_count_when_available(monkeypatch):
    frames = ['frame1', 'frame2']
    reader = MagicMock()
    reader.get_meta_data.return_value = {'size': (64, 64), 'fps': 30}
    reader.iter_data.return_value = iter(frames)
    reader.count_frames.return_value = 2

    writer = MagicMock()
    centerface = MagicMock(return_value=([], []))
    tqdm_calls = []

    real_tqdm = deface_mod.tqdm.tqdm

    def spy_tqdm(*args, **kwargs):
        tqdm_calls.append(kwargs.get('total'))
        return real_tqdm(*args, **kwargs)

    monkeypatch.setattr(deface_mod.imageio, 'get_reader', MagicMock(return_value=reader))
    monkeypatch.setattr(deface_mod.imageio, 'get_writer', MagicMock(return_value=writer))
    monkeypatch.setattr(deface_mod.tqdm, 'tqdm', spy_tqdm)

    deface_mod.video_detect(
        ipath='input.mp4',
        opath='output.mp4',
        centerface=centerface,
        threshold=0.2,
        enable_preview=False,
        cam=False,
        nested=False,
        replacewith='none',
        mask_scale=1.3,
        ellipse=True,
        draw_scores=False,
        ffmpeg_config={'codec': 'libx264'},
        disable_progress_output=True,
    )

    assert tqdm_calls == [2]
    assert writer.append_data.call_count == 2
    reader.close.assert_called_once()
    writer.close.assert_called_once()
