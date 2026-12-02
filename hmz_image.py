"""Remote SAM3 image inference for the initial-mask notebook."""
from io import BytesIO
import json
import time
from zipfile import ZipFile

import cv2
import numpy as np
import requests


class HMZClient:
    def __init__(self, base_url, token_file):
        self.base_url = base_url.rstrip('/')
        token = token_file.read_text().strip()
        if not token:
            raise ValueError('token.txt is empty.')
        self.headers = {'Authorization': f'Token {token}'}

    def request(self, method, endpoint, **kwargs):
        response = requests.request(method, f'{self.base_url}/{endpoint}',
                                    headers=self.headers, timeout=(10, 90),
                                    allow_redirects=False, **kwargs)
        if 300 <= response.status_code < 400:
            raise RuntimeError('HMZ redirected the request. Check that your personal HMZ server is running.')
        response.raise_for_status()
        return response


class ImagePredictor(HMZClient):
    def __init__(self, base_url, token_file, frame, report):
        super().__init__(base_url, token_file)
        ok, encoded = cv2.imencode('.png', frame)
        if not ok:
            raise ValueError('Could not encode the selected video frame.')
        self.image = encoded.tobytes()
        self.image_shape = frame.shape[:2]
        self.report = report
        self.jobs = {}

    def __call__(self, grains):
        grains = [grain for grain in grains if 1 in grain['labels']]
        if not grains:
            return {}
        result = self.candidates(grains)
        return {key: max(values, key=lambda item: item[1])[0]
                for key, values in result.items()}

    def candidates(self, grains):
        points = ':'.join(
            f'{grain["id"]},{x},{y},{label}'
            for grain in grains
            for (x, y), label in zip(grain['points'], grain['labels'])
        )
        if points not in self.jobs:
            self.report('Submitting frame to Helmholtz Model Zoo…')
            job = self.request(
                'POST', 'model_input/sam3',
                data={'model': 'sam3_tracker', 'input_points': points,
                      'multimask_output': 'multimask_output'},
                files={'image': ('frame.png', self.image, 'image/png')},
            ).json()
            self.jobs[points] = (job['job_id'], job['job_name'])
        job_id, job_name = self.jobs[points]
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            state = self.request('GET', f'job_status/{job_id}').json()['state']
            self.report(f'HMZ job {job_id}: {state}')
            if state == 'COMPLETED':
                break
            if state not in {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING'}:
                raise RuntimeError(f'HMZ job {job_id} ended with state {state}.')
            time.sleep(5)
        else:
            raise TimeoutError(f'HMZ job {job_id} is still pending. Click Generate masks to resume checking.')
        result = self.request('GET', 'download_zip',
                              params={'job_id': job_id, 'job_name': job_name})
        with ZipFile(BytesIO(result.content)) as archive:
            detections = json.loads(archive.read('detections/detections.json'))
            masks = {}
            for obj in detections['objects']:
                if not obj['masks']:
                    continue
                parsed = []
                for candidate in obj['masks']:
                    data = archive.read(f'mask/{candidate["mask_file"]}')
                    mask = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    if mask is None or mask.shape != self.image_shape:
                        raise ValueError('HMZ returned a mask with an unexpected shape.')
                    parsed.append((mask != 0, candidate['iou_score']))
                masks[int(obj['object_id'])] = parsed
        if masks.keys() != {grain['id'] for grain in grains}:
            raise ValueError('HMZ did not return a mask for every prompted grain.')
        return masks
