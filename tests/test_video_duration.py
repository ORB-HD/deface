import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import imageio_ffmpeg

from deface.deface import video_detect


def no_faces(frame, threshold):
    return [], []


class TestVideoDuration(unittest.TestCase):
    def test_variable_frame_rate_output_keeps_input_duration(self):
        with TemporaryDirectory() as directory:
            generated = str(Path(directory) / 'generated.mkv')
            source = str(Path(directory) / 'source.mp4')
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            # One extra frame between the 30 fps samples makes the nominal rate 120 fps.
            subprocess.run(
                [
                    ffmpeg,
                    '-v',
                    'error',
                    '-f',
                    'lavfi',
                    '-i',
                    'testsrc2=size=64x64:rate=120:duration=2',
                    '-vf',
                    r'select=not(mod(n\,4))+eq(n\,73)',
                    '-c:v',
                    'libx264',
                    '-pix_fmt',
                    'yuv420p',
                    generated,
                ],
                check=True,
            )
            # Stream-copy Matroska to MP4 so ImageIO can read the average frame rate.
            subprocess.run(
                [
                    ffmpeg,
                    '-v',
                    'error',
                    '-i',
                    generated,
                    '-c:v',
                    'copy',
                    '-video_track_timescale',
                    '16000',
                    source,
                ],
                check=True,
            )

            with imageio.get_reader(source, output_params=['-frames:v', '0']) as original:
                original_meta = original.get_meta_data()
                next(original.iter_data(), None)

            for fps in (None, 24):
                with self.subTest(fps=fps):
                    output = str(Path(directory) / f'output-{fps}.mp4')
                    video_detect(
                        source,
                        output,
                        centerface=no_faces,
                        threshold=0.2,
                        enable_preview=False,
                        cam=False,
                        nested=False,
                        replacewith='solid',
                        mask_scale=1.0,
                        ellipse=False,
                        draw_scores=False,
                        ffmpeg_config={} if fps is None else {'fps': fps},
                        disable_progress_output=True,
                    )

                    with imageio.get_reader(output, output_params=['-frames:v', '0']) as anonymized:
                        result_meta = anonymized.get_meta_data()
                        next(anonymized.iter_data(), None)
                    expected_fps = original_meta['fps'] if fps is None else fps
                    self.assertAlmostEqual(expected_fps, result_meta['fps'], delta=0.01)
                    if fps is None:
                        self.assertAlmostEqual(original_meta['duration'], result_meta['duration'], delta=0.1)


if __name__ == '__main__':
    unittest.main()
