# RareWorld dataset, version 1

Rendered MuJoCo episodes for the video world model described in `raresimdiff/docs/WORLD_MODEL.md` (code branch of this repository).
28,000 clips of 14,000 scenarios, 2,037,242 frames, 10 situations. **The dataset is complete when `SHA256SUMS` exists**; until then videos are still being added.

- `rollouts/shard_XXX.jsonl.gz`: 50 clips each; per clip the scenario, camera, robot and object states, commands and event signal of every frame
- `video/shard_XXX.tar`: per clip one H.264 video (384 x 224, 12.5 fps, yuv444p) and the camera matrices
- `index.json`: split, event, policy, outcome and length of every clip; `SHA256SUMS`: checksums

Everything is simulated: scene layouts from the trained RareSimDiff generator, physics from MuJoCo, pictures from the project's own 3D lab.
Five of the ten situations (person crossing, closing door, wet floor, delayed commands, stuck joint) follow hand-written rules, not the generator.
Place this folder at `raresimdiff/data/worldmodel_v1`.
