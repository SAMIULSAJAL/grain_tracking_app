"""Local browser interface for Helmholtz Model Zoo Native tracking."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from uuid import uuid4

import cv2
import gradio as gr
import numpy as np

from hmz_image import HMZClient, ImagePredictor
from native_tracking import resume, select_clip, track


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
COLORS = [(51, 222, 200), (255, 131, 98), (166, 153, 255), (250, 209, 99)]


def account_url(username):
    username = username.strip()
    if not re.fullmatch(r'[A-Za-z0-9._-]+', username) or username in {'.', '..'}:
        raise gr.Error('Enter the username shown on your Helmholtz Model Zoo home page.')
    if not (ROOT / 'token.txt').is_file():
        raise gr.Error('Copy token.txt.example to token.txt and paste your own HMZ token there.')
    return f'https://hmz-hub.desy.de/user/{username}/api/v1'


def render_frame(state):
    image = cv2.cvtColor(state['frame'], cv2.COLOR_BGR2RGB)
    for grain in state['grains']:
        color = COLORS[(grain['id'] - 1) % len(COLORS)]
        if grain['id'] in state['masks']:
            mask = state['masks'][grain['id']].astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, color, 3)
        for (x, y), label in zip(grain['points'], grain['labels']):
            marker = cv2.MARKER_CROSS if label else cv2.MARKER_TILTED_CROSS
            cv2.drawMarker(image, (x, y), color if label else (255, 70, 70), marker, 23, 3)
    return image


def frame_inputs(video, direction):
    if not video:
        empty = gr.update(value=None, maximum=None, interactive=False)
        return empty, empty, gr.update(interactive=False)
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
    finally:
        capture.release()
    if count < 1:
        raise gr.Error('Could not read the frame count. Choose a readable MP4.')
    start, end = (count, 1) if direction == 'backward' else (1, count)
    return (
        gr.update(value=start, maximum=count, interactive=True),
        gr.update(value=end, maximum=count, interactive=True),
        gr.update(interactive=True),
    )


def load_video(video, direction, start, end):
    if not video:
        raise gr.Error('Choose an MP4 first.')
    try:
        numbers, count, fps, frame = select_clip(Path(video), direction, start, end)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from None
    state = {'video': video, 'numbers': numbers, 'count': count, 'fps': fps,
             'frame': frame, 'direction': direction, 'grains': [], 'masks': {}}
    return state, render_frame(state), gr.update(choices=[], value=None, interactive=False), (
        f'Frame {numbers[0]} · {len(numbers)} frames selected. Click inside a grain.'
    )


def add_point(state, mode, grain_id, event: gr.SelectData):
    if state is None:
        raise gr.Error('Load a frame first.')
    x, y = map(int, event.index)
    height, width = state['frame'].shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise gr.Error('Click inside the frame.')
    if mode == 'New grain':
        grain_id = len(state['grains']) + 1
        state['grains'].append({'id': grain_id, 'points': [], 'labels': []})
    elif grain_id is None:
        raise gr.Error('Add a grain first.')
    grain = next(item for item in state['grains'] if item['id'] == grain_id)
    grain['points'].append([x, y])
    grain['labels'].append(int(mode != 'Exclude point'))
    state['masks'] = {}
    choices = [(f'Grain {item["id"]}', item['id']) for item in state['grains']]
    return state, render_frame(state), gr.update(choices=choices, value=grain_id, interactive=True), 'Include point', (
        f'Point added to grain {grain_id}. Generate masks when ready.'
    )


def clear_points(state):
    if state is None:
        raise gr.Error('Load a frame first.')
    state.update(grains=[], masks={})
    return state, render_frame(state), gr.update(choices=[], value=None, interactive=False), 'New grain', 'Points cleared.'


def preview_masks(state, username, progress=gr.Progress()):
    if state is None or not state['grains']:
        raise gr.Error('Click inside a grain first.')
    predictor = ImagePredictor(account_url(username), ROOT / 'token.txt', state['frame'],
                               lambda message: progress(0, desc=message))
    state['masks'] = predictor(state['grains'])
    return state, render_frame(state), 'Review the masks before running tracking.'


def run_tracking(state, username, progress=gr.Progress()):
    if state is None or not state['masks']:
        raise gr.Error('Generate and review the current masks first.')
    if any(not mask.any() for mask in state['masks'].values()):
        raise gr.Error('Refine the points so each grain has a nonempty mask.')
    if len(state['numbers']) > 1000:
        raise gr.Error('Choose at most 1000 frames per Helmholtz job.')
    client = HMZClient(account_url(username), ROOT / 'token.txt')
    video = Path(state['video'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    folder = RUNS / f'run_{stamp}_{uuid4().hex[:8]}'
    selection = folder / 'initialization'
    output = folder / 'tracking'
    selection.mkdir(parents=True)
    prompts = {'video': video.name, 'source_frame': state['numbers'][0],
               'image_shape': list(state['frame'].shape[:2]), 'grains': state['grains']}
    (selection / 'prompts.json').write_text(json.dumps(prompts, indent=2) + '\n')
    if not cv2.imwrite(str(selection / 'preview.png'), cv2.cvtColor(render_frame(state), cv2.COLOR_RGB2BGR)):
        raise gr.Error(f'Could not save the selection preview in {selection}.')
    try:
        track(client, video, state['numbers'], state['count'], state['fps'], selection, output,
              report=lambda message: progress(0, desc=message))
    except Exception as error:
        raise gr.Error(f'{error}\nRun folder: {output}') from None
    return str(output / 'tracked_grains.mp4'), str(output / 'results.zip'), f'Saved to {output}'


def resume_tracking(folder, username, progress=gr.Progress()):
    output = (RUNS / folder.strip()).resolve()
    if not output.is_relative_to(RUNS) or output.name != 'tracking' or not (output / 'run.json').is_file():
        raise gr.Error('Enter the tracking folder shown for a previous run.')
    client = HMZClient(account_url(username), ROOT / 'token.txt')
    try:
        resume(client, output, report=lambda message: progress(0, desc=message))
    except Exception as error:
        raise gr.Error(str(error)) from None
    return str(output / 'tracked_grains.mp4'), str(output / 'results.zip'), f'Saved to {output}'


def build_app():
    with gr.Blocks(title='HMZ Native Grain Tracking') as app:
        state = gr.State()
        gr.Markdown('# HMZ Native Grain Tracking\nClick grains on a video frame and track them with SAM3 on Helmholtz Model Zoo.')
        with gr.Row():
            with gr.Column(scale=3):
                image = gr.Image(label='Starting frame', type='numpy', interactive=False, height=620)
                status = gr.Textbox(label='Status', interactive=False)
            with gr.Column(scale=2):
                username = gr.Textbox(label='HMZ username', info='Shown at the top right of Helmholtz Model Zoo Home.')
                video = gr.File(label='Video', file_types=['.mp4'], type='filepath')
                direction = gr.Radio(['forward', 'backward'], value='forward', label='Direction')
                with gr.Row():
                    start = gr.Number(label='Start frame', precision=0, minimum=1, interactive=False)
                    end = gr.Number(label='End frame', precision=0, minimum=1, interactive=False)
                load = gr.Button('Load starting frame', interactive=False)
                mode = gr.Radio(['New grain', 'Include point', 'Exclude point'], value='New grain', label='Click action')
                grain = gr.Dropdown(label='Grain', choices=[], interactive=False,
                                    info='Click the starting frame in New grain mode to add an entry.')
                with gr.Row():
                    clear = gr.Button('Clear points')
                    generate = gr.Button('Generate masks', variant='primary')
                run = gr.Button('Run Native tracking', variant='primary')
        with gr.Row():
            result = gr.Video(label='Tracked video')
            archive = gr.File(label='Download HMZ results')
        with gr.Accordion('Resume a submitted job', open=False):
            folder = gr.Textbox(label='Tracking folder')
            resume_button = gr.Button('Resume')
        gr.on([video.change, direction.change], frame_inputs,
              [video, direction], [start, end, load])
        load.click(load_video, [video, direction, start, end], [state, image, grain, status]).then(
            lambda: 'New grain', outputs=mode
        )
        image.select(add_point, [state, mode, grain], [state, image, grain, mode, status])
        clear.click(clear_points, state, [state, image, grain, mode, status])
        generate.click(preview_masks, [state, username], [state, image, status])
        run.click(run_tracking, [state, username], [result, archive, status])
        resume_button.click(resume_tracking, [folder, username], [result, archive, status])
    return app


if __name__ == '__main__':
    build_app().queue().launch(server_name='127.0.0.1', share=False, inbrowser=True)
