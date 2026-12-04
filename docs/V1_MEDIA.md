# Rebuild the v1.0.0 media

The overview follows the v0.8 edit at 1920 × 1080, 30 fps and 44 seconds. Its preview uses the same 1280 × 720, 10 fps conversion. The four task GIFs retain all 72 frames, their original palettes and their timing. The score glyphs come from the [v1.0.0 reference runs](../results/v1.0.0/runs/). If the displayed numbers agree with v0.8, the builder copies the original animation byte for byte.

PushT, Cube and Reacher show the same source episodes as v0.8 (4, 105 and 4324). The TwoRoom film segment uses the original selection rule on [official LeWM, Strict, evaluation seed 42](../results/v1.0.0/runs/official-tworoom-strict-42.json). The task GIF illustrates that same route. Success rates summarize all three evaluation seeds. The historical paper comparison retains its published values. The README hero uses the audited HDF5 loader measurements in the benchmark records.

Run the original Linux rendering environment with Pillow, NumPy, h5py, hdf5plugin, DejaVu Sans and FFmpeg with libx264. Under the cache root, place the original source datasets at `datasets/pusht_expert_train.hdf5`, `datasets/ogbench/cube_single_expert.hdf5` and `datasets/dmc/reacher_random.hdf5`.

```bash
python scripts/build_v1_media.py --cache-dir "$STABLEWM_HOME"
python scripts/build_readme_showcase_v1.py
python scripts/build_v1_comparison.py
```

The [release assets](../assets/v1.0.0/) include the four task GIFs, overview MP4 and GIF preview, posters, README hero, headline figure and two checkpoint comparison figures.
