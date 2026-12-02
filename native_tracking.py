"""Read a local video and run one Native tracking job on Helmholtz Model Zoo."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import cv2
import imageio_ffmpeg

from hmz_image import HMZClient


def select_clip(video, direction, start=None, end=None):
    if direction not in {'forward', 'backward'}:
        raise ValueError("Use 'forward' or 'backward'.")
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f'Cannot open video: {video}')
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        step = 1 if direction == 'forward' else -1
        start = start if start is not None else (1 if step == 1 else count)
        end = end if end is not None else (count if step == 1 else 1)
        if not (1 <= start <= count and 1 <= end <= count) or (end - start) * step < 0:
            raise ValueError(f'Choose a valid {direction} range within frames 1–{count}.')
        if fps <= 0:
            raise ValueError('Cannot determine the video frame rate.')
        if start > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
        ok, image = capture.read()
        if not ok:
            raise ValueError(f'Cannot read frame {start} from {video}.')
    finally:
        capture.release()
    return range(start, end + step, step), count, fps, image


def encode_clip(source, numbers, shape, fps, target):
    height, width = shape
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error',
               '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{width}x{height}',
               '-framerate', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-pix_fmt', 'yuv420p', '-crf', '18', str(target)]
    capture = cv2.VideoCapture(str(source))
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            with process.stdin:
                for index, number in enumerate(numbers):
                    if (index == 0 and number != 1) or (index > 0 and numbers.step < 0):
                        capture.set(cv2.CAP_PROP_POS_FRAMES, number - 1)
                    ok, image = capture.read()
                    if not ok or image.shape[:2] != shape:
                        raise ValueError(f'Cannot read frame {number} at the expected resolution.')
                    process.stdin.write(image.tobytes())
            if process.wait():
                raise RuntimeError('FFmpeg could not encode the selected clip.')
    finally:
        capture.release()


def download_results(client, output, run, *, wait_seconds=1800, report=print):
    job = run['hmz_job']
    archive = output / 'results.zip'
    if not archive.exists():
        deadline = time.monotonic() + wait_seconds
        while True:
            state = client.request('GET', f'job_status/{job["job_id"]}').json()['state']
            report(f'HMZ job {job["job_id"]}: {state}')
            if state == 'COMPLETED':
                break
            if state not in {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING'}:
                raise RuntimeError(f'HMZ job ended with state {state}.')
            if time.monotonic() >= deadline:
                raise TimeoutError('Job still active. Set RESUME_RUN to the tracking folder.')
            time.sleep(10)
        partial = output / 'results.zip.part'
        with client.request('GET', 'download_zip', params=job, stream=True) as response:
            with partial.open('wb') as target:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    target.write(chunk)
        partial.replace(archive)
    with ZipFile(archive) as results:
        with results.open('merged_video/merged_video.mp4') as source:
            with (output / 'tracked_grains.mp4').open('wb') as target:
                shutil.copyfileobj(source, target)
    run['complete'] = True
    (output / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    return output


def track(client, video, numbers, total_frames, fps, selection, output, *, report=print):
    if len(numbers) > 1000:
        raise ValueError('HMZ accepts up to 1000 frames per job. Choose a shorter range.')
    prompts = json.loads((selection / 'prompts.json').read_text())
    if prompts['source_frame'] != numbers[0]:
        raise ValueError('The prompt selection must come from the first frame of the tracking range.')
    points = ':'.join(
        f'{grain["id"]},0,{x},{y},{label}'
        for grain in prompts['grains']
        for (x, y), label in zip(grain['points'], grain['labels'])
    )
    output.mkdir(parents=True)
    run = {'video': video.name, 'complete': False,
           'source_frames': list(numbers), 'initialization': 'points'}
    metadata = output / 'run.json'
    metadata.write_text(json.dumps(run, indent=2) + '\n')
    with TemporaryDirectory(prefix='hmz-native-') as temporary:
        upload = video
        if numbers != range(1, total_frames + 1):
            upload = Path(temporary) / 'clip.mp4'
            encode_clip(video, numbers, tuple(prompts['image_shape']), fps, upload)
        report('Submitting video to HMZ…')
        with upload.open('rb') as handle:
            job = client.request(
                'POST', 'model_input/sam3',
                data={'model': 'sam3_tracker_video', 'input_points': points,
                      'max_frames': str(len(numbers)), 'frame_step': '1',
                      'merge_mask_into_image': 'merge_mask_into_image'},
                files={'video': (upload.name, handle, 'video/mp4')},
            ).json()
        run['hmz_job'] = {'job_id': job['job_id'], 'job_name': job['job_name']}
        metadata.write_text(json.dumps(run, indent=2) + '\n')
    return download_results(client, output, run, report=report)


def resume(client, output, *, report=print):
    run = json.loads((output / 'run.json').read_text())
    if run['complete']:
        return output
    if 'hmz_job' not in run:
        raise ValueError('This run has no accepted HMZ job to resume.')
    return download_results(client, output, run, report=report)
