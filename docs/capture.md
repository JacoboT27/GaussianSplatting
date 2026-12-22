# Capturing your own scene

Gaussian splatting reconstructs exactly what the photos show, so the capture decides the quality
more than any setting. These rules come from what COLMAP and the training loop need.

## What to shoot

- **A static scene.** Anything that moves between photos (people, pets, leaves in wind, your
  shadow) turns into floating haze.
- **Texture.** COLMAP finds camera poses by matching features between photos. Blank walls, glass,
  mirrors and shiny metal give it nothing to match.
- **Even, constant lighting.** Overcast daylight is ideal. Avoid the sun moving behind clouds
  halfway through.

## How to move

- **Orbit the subject** in one or two loops at different heights, keeping it in frame.
  For a room, walk around the edges pointing inward and then across.
- **Lots of overlap.** Each photo should share about 70% of its content with the previous one.
  That means a step of roughly 10 to 15 degrees around an object.
- **Don't just rotate in place.** Turning on the spot gives no parallax, so depth can't be
  recovered. Move the camera.
- **100 to 300 photos** for an object or a small room.

## Camera settings

- **Lock exposure, focus and white balance** (AE/AF lock on a phone). Changing brightness
  between photos is read as the scene changing colour.
- **No zoom changes.** Use one lens and one zoom level for the whole capture.
- **Turn off HDR and portrait or beauty modes.**
- **Sharp photos.** In low light, prefer photos over video, or move slowly.

## Video instead of photos

A video is easier to record and works well if you move slowly: about 1 to 2 minutes for a full
orbit, at 4K or 1080p. `main.py` extracts about 200 frames and keeps the sharpest frame in each
group of three, so a few blurry moments are fine.

```bash
python main.py my_video.mp4 --frames 200
```

## Check before training

```bash
python main.py path/to/scene --check-only
# or
python -m splat.capture.check path/to/scene
```

The report lists the image count, any images that are much blurrier than the rest, mixed
resolutions and, once poses exist, how many photos COLMAP managed to place. Aim for a
registration rate above 90%. It also draws the sparse 3D points back onto a few photos, as in
the image below. If the dots sit on the objects, the camera poses are right.

![Sparse points projected onto a photo](../assets/capture_check_points.jpg)
