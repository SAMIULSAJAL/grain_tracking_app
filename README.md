# HMZ Native Grain Tracking

Run Native SAM3 tracking in a local browser app. The app reads your MP4 and sends inference requests directly to Helmholtz Model Zoo. It needs Python 3.12 and an HMZ account. Inference uses the remote GPU.

## Clone the repository

Open a terminal (PowerShell on Windows) and run:

```bash
git clone https://github.com/SAMIULSAJAL/grain_tracking_app.git
cd grain_tracking_app
```

## Set up your Helmholtz account

Sign in to [Helmholtz Model Zoo Home](https://hmz-hub.desy.de/hub/home). Copy the username shown at the **top right of Home**. Start your personal server if prompted. Create an API token on the [token page](https://hmz-hub.desy.de/hub/token). Copy the blank `token.txt.example` to `token.txt` in the cloned folder and paste only your token into it. Git ignores `token.txt`.

## Linux or macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

## Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

## Run tracking

The app opens in your browser. If it does not open automatically, use the local URL printed in your terminal. Everything runs from the browser controls.

1. Enter your HMZ username and choose an MP4 in the **Video** field.
2. The app fills in the full video range when you choose a video or change direction. Forward defaults to frame 1 through the final frame. Backward starts at the final frame and ends at frame 1. Edit either frame within those bounds, then click **Load starting frame**. HMZ permits up to 1000 frames per job.
3. Keep **New grain** selected and click inside a grain in the image. The **Grain** dropdown starts empty and becomes available after your first click. Use **Include point** and **Exclude point** to refine the selected grain, or switch back to **New grain** and click to add another.
4. Click **Generate masks**, review the outlines, then click **Run Native tracking**. Native uses the saved points to generate its starting masks.

The app displays the tracked video and provides the original HMZ results ZIP. It also saves the selection, outputs, and source-frame mapping under `runs/`. If polling stops after the job was accepted, use **Resume a submitted job** with its tracking folder. Stop the app with Ctrl+C in the terminal.

## Large videos

HMZ Native tracking has two limits: **1,000 frames per job** and a **1.9 GB inference-request limit** for the decoded, resized frames. A compressed MP4 can be small enough to upload and still exceed the inference limit.

For example, HMZ resized the 884-frame S36 video to 1008 × 1008 per frame and reported a maximum of **623 frames** for that request. Choose a shorter range (such as **1–623** forward or **884–262** backward), then load its starting frame and select your grains there. The maximum can vary with frame dimensions.

If you need to track the whole sequence continuously, a lower-resolution copy may fit in one job. Its output masks use that copy's resolution, so account for the change if you measure grain areas.
