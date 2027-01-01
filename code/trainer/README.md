# Trainer fork

The paper's trainer is a fork of Spirula Studio (https://github.com/harry7557558/spirula-studio, GPL-3.0), given here
as two patches on its public v2026.10.6 (commit `b9c80422`). Fork changes: Copyright (c) 2026 the authors, GPL-3.0.

| patch | what | used for |
|---|---|---|
| `01-training.patch` | fixed equirectangular sky background (`--sky-pano`), sky codes in the masks (`--sky-mask-dir`, `--sky-erode`, `--sky-band`), sky alpha loss (`--sky-alpha-weight`), frame ranges, `spirula render`, normal baking | all training runs of the paper |
| `02-render-depth.patch` | `render --depth 1` (expected, median and inverse depth), `render --splat-weights` | OSPC only; does not touch the training |

```
git clone -c core.autocrlf=false https://github.com/harry7557558/spirula-studio.git
cd spirula-studio
git checkout b9c80422
git apply <this folder>/01-training.patch
git apply <this folder>/02-render-depth.patch
```

Then build it as its own documentation says. Applied to a clean copy of `b9c80422`, the two patches give the fork's source
files, all the same but for one comment line that named a local path.
