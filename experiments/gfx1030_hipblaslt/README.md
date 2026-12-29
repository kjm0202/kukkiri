# LTX on gfx1030 with direct rocBLAS INT8

Branch `exp/gfx1030-rocblas` uses direct rocBLAS INT8 for eligible Int8Linear layers on gfx1030.
The stored weights stay INT8. Small inputs of up to 16 rows keep the original path.
Set `KUKKIRI_GFX1030_LINEAR=auto` to restore the original device selection.
The benchmark explicitly selects `rocblas` and checks dispatch counts and output length.

The Windows runner sets `ROCBLAS_USE_HIPBLASLT=0` before importing PyTorch. For the regular CLI set it in the launching shell first. This uses the loaded rocblas.dll and the current HIP stream.

Run from the repository root using the Kukkiri ROCm 10.2 environment, FFmpeg
and ffprobe. Use one visible RX 6800 XT. Device 1 is the discrete GPU on
the test machine. Reuse the same input for all branches and pick unused
output names. The experiment directory name is shared for compatibility.

```powershell
$env:HIP_VISIBLE_DEVICES = '1'
$exp = 'experiments\gfx1030_hipblaslt'
$dir = 'build\hipblaslt'
python "$exp\run.py" "$dir\input-192.mp4" "$dir\rocblas-192-10.mp4" --backend rocblas
python "$exp\linear_probe.py" rocblas "$dir\rocblas-192-10.json"
python "$exp\probe.py" --shapes "$dir\rocblas-192-10.json"
python "$exp\quality.py" $dir --pairs
```

Use output names `rocblas-<frames>-<trial>.mp4` with 72 or 192 frames.
SSIM and PSNR compare the encoded result against the left panel of
`docs/media/strawberry.mp4`. Use `--skip-top 48` to exclude panel labels.

## RX 6800 XT optimization trials

These overrides are for this branch's Windows benchmark process only. Direct rocBLAS stays active for the INT8 linear products. Kukkiri's standard launcher does not install the experiment overrides. Use an RX 6800 XT exposed as the only HIP device. Keep model files and FFmpeg from the original setup. The benchmark expects the stock `kiyo-ltx-v1.2` adapter at strength 1, a 512px restoration canvas and high sensitivity.

Use the same two input files for each trial. The accompanying benchmark archive includes the H.264 inputs. The source for all full-reference measurements is the left panel of the repository's `docs/media/strawberry.mp4`. The following commands assume the archive has been unpacked in `build/rocblas`. Use a new output directory so previous measurements stay intact.

```powershell
$env:HIP_VISIBLE_DEVICES = '1' # Use the physical device number for your gfx1030
$env:ROCBLAS_USE_HIPBLASLT = '0'
$exp = 'experiments\gfx1030_hipblaslt'
$src = 'build\rocblas\inputs'
$dir = 'build\rocblas-repeat'
$opts = 'balanced'
foreach ($n in 72,192) {
    python "$exp\run.py" "$src\input-$n.mp4" "$dir\base-$n-1.mp4"
    if ($LASTEXITCODE) { throw 'Baseline failed' }
    python "$exp\run.py" "$src\input-$n.mp4" "$dir\balanced-$n-1.mp4" --variant $opts
    if ($LASTEXITCODE) { throw 'Optimized trial failed' }
}
python "$exp\compare_trials.py" $dir
python "$exp\aggregate.py" $dir
python "$exp\center.py" $dir
python "$exp\pairs.py" $dir --input "$src\input-192.mp4"
```

Use unique names such as `boost-72-2.mp4`. Each isolated child saves a JSON record and a log. A successful run verifies all frames and counts direct calls by matrix shape. During a run the parent requests a temporary Windows idle-sleep exemption. The previous state is restored on exit. The Windows sampler records process dedicated GPU memory approximately every 100 ms. The per-window CPU clock and GPU events cover different boundaries. Do not sum nested model-load clocks. The CLI reports integer seconds and the wall clock also includes interpreter startup and shutdown.

`compare_trials.py` recognizes `<label>-<72|192>-<trial>.mp4` where the label contains letters, digits or underscores. Each length needs `base-<length>-1.mp4`. The script caches completed metrics by name in `summary.csv`. Use `--refresh` after replacing files. `aggregate.py` reconciles the JSON records with the measurements and writes `details.csv` and `groups.csv`. Both retain an `exclusions.json` audit trail when provided. Use a mapping from trial stems to reasons. Excluded trials remain in the details table and are omitted from group statistics. Group statistics include first runs. Report them separately when studying cache effects. `center.py` adds `center.csv` and `frames.csv` for the fixed central 384px square of each 192-frame video. `pairs.py` compares all pairs of complete 192-frame outputs for the main presets, including repeated baselines. Its optional `--input` also scores the unprocessed mosaic for context. The `check` option repeats operations on the same tensors, so keep these timings out of speed comparisons.

### Experiment switches

Join compatible switches with `+`. The default is `base`. The following standalone shortcuts expand to the complete option string stored in the JSON. To customize a preset, pass its explicit options.

| Shortcut | Options |
| --- | --- |
| `balanced` | `mapmerge+stage+fused+epilogue+reuse+att32+foldmixed+prefetch` |
| `speed` | `mapmerge+stage+fused+epilogue+reuse+pack16+foldmixed+prefetch` |
| `torchops` | `mapmerge+stage+inplace+reuse+att32+foldmixed+prefetch` |
| `origvae` | `mapmerge+stage+fused+epilogue+reuse+att32+prefetch` |
| `lite` | `mapmerge+inplace+reuse+att32+foldmixed` |

All presets keep the original direct rocBLAS INT8 products. `balanced` retains FP32 attention math. `speed` uses FP16 attention. `origvae` keeps the stock VAE with the remaining settings of `balanced`. `torchops` replaces the custom quantization and rescaling kernels in `balanced` with PyTorch operations. `lite` also omits the pinned transfer buffers and prefetch. Every preset except `origvae` uses the mixed-precision folded VAE.

| Switch | Operation |
| --- | --- |
| `copy8` | Transfer signed INT8 weights before converting and merging LoRA on the GPU. |
| `mapmerge` | Also use Kukkiri's mapped reader. Assign private tensors for merged CPU weights and keep mapped views read-only. |
| `stage` | Use a reusable 64 MiB pinned host buffer during `copy8` or `mapmerge`. |
| `mapped` | Keep LoRA separate on mapped weights. This changes the linear arithmetic. Optional `lora16` or `lora32` measures that additional computation with `fused`. |
| `inplace` | Reuse private FP32 intermediates for quantization and rescaling. |
| `fused` | Use HIPRTC for finite BF16 row quantization and INT32 rescaling on the current stream. Requires the tested Windows wheel with `hiprtc0717.dll` and `amdhip64_7.dll`. |
| `epilogue` | Finish BF16 rounding and bias in the fused kernel for merged layers. |
| `reuse` | Quantize shared projections once per attention call, input identity and HIP stream. |
| `att32`, `att16` | Evaluate unmasked attention in groups of two heads with explicit batched products and softmax. |
| `pack16` | Prepack FP16 Q, K and V and evaluate groups of four heads. |
| `foldmixed`, `fold32`, `foldbf16` | Fold the temporal extent of eligible 3×3×3 VAE convolutions into channels and use 2D convolution. Use eight output frames per group for the mixed and FP32 cases, sixteen for the BF16 probe. `foldmixed` uses FP32 in the later encoder and FP16 in the decoder and early encoder. |
| `prefetch` | Set a 1 GiB host pinning budget for Kukkiri's streamed blocks with `mapmerge`. |
| `keep12` | Keep twelve transformer blocks on the GPU. |
| `small` | Use FP16 for projections of width 64 or less. This is the only deliberate exception to full direct INT8 coverage. |
| `tuned` | Load a solution table from the output directory. Regenerate it locally after any library or GPU change. |
| `check` | Compare merged weights, scales, quantized inputs, linear output transforms and/or attention with their original functions on the same activations. |

Attention overrides only cover the measured BF16 batch-one, 32-head, 4096-wide workloads. Other lengths and masked calls use the original method. The folded operations change rounding even with FP32 accumulation. Other videos, model revisions and GPUs need independent validation. Full FP16 Conv3d (`conv16`) gave nonfinite values in the VAE probe and should be avoided.

### Independent checks

```powershell
python -m pytest -q "$exp\test_rocblas_bench.py"
python "$exp\micro.py" quant --reps 5
python "$exp\micro.py" attention --reps 5
python "$exp\micro.py" packed --reps 5
python "$exp\micro.py" epilogue --reps 7
python "$exp\startup.py"
$vae = python -c "from kukkiri import weights; v='ltx-v1.2'; print(weights.ltx_paths(weights.default_dir(v),v)[1])"
python "$exp\vae_probe.py" $vae "$src\input-72.mp4" "$dir\vae-detail.csv" --modes base foldmixed fold32 foldmixed16 foldbf16 --reps 3
python "$exp\solutions.py" "$dir\base-72-1.json" "$dir\base-192-1.json" --reps 5 | Out-File -Encoding utf8 "$dir\solutions.csv"
python "$exp\tuned.py" "$dir\solutions.csv"
```

The solution scan compares the full INT32 result against rocBLAS automatic selection before timing. Its medians come from separate, randomized microbenchmarks. Actual video timings include memory transfers, attention, VAE and orchestration overhead. The Python wrappers patch module functions within a fresh child process. They are unsuitable for a long-lived GUI or a multi-GPU server.

### First-run controls

The Windows ROCm branch sets `MIOPEN_DISABLE_CACHE=1` unless overridden. The separate MIOpen user find database can still change between processes. To test first and subsequent invocations, give each strategy its own initially unused folder and reuse it only within the pair. Both the MIOpen user DB and the disk cache are redirected to subfolders of `--miopen-dir`. The runner records the names and sizes of the user find database before and after the run. It never removes existing database files. This does not isolate the OS file cache or the GPU driver cache.

```powershell
python "$exp\run.py" "$src\input-72.mp4" "$dir\freshbalanced-72-1.mp4" --variant $opts --miopen-dir "$dir\miopen\optimized-a"
python "$exp\run.py" "$src\input-72.mp4" "$dir\warmbalanced-72-1.mp4" --variant $opts --miopen-dir "$dir\miopen\optimized-a"
```

### Strawberry results on one RX 6800 XT

Windows 11, driver 32.0.21045.35002, PyTorch 2.14.0+rocm10.2.0, Kukkiri baseline `fef8310`. Values are independent medians over three valid processes per row using the existing MIOpen search database. The inputs are 768×768 at 24 fps. The LTX restoration canvas is 512×512. All presets in this table used direct rocBLAS for all 1,152 or 3,456 eligible products.

| Frames | Preset | LTX s | CLI s | Wall s | Peak PDH GiB | SSIM | PSNR dB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | `base` | 65.17 | 98 | 101.31 | 10.25 | 0.807854 | 25.763 |
| 72 | `balanced` | 21.41 | 47 | 52.30 | 5.51 | 0.807662 | 25.736 |
| 72 | `speed` | 18.87 | 44 | 49.12 | 5.53 | 0.807657 | 25.745 |
| 72 | `torchops` | 23.18 | 48 | 53.14 | 5.86 | 0.807748 | 25.732 |
| 192 | `base` | 195.21 | 230 | 233.07 | 14.49 | 0.841736 | 26.562 |
| 192 | `balanced` | 65.72 | 92 | 97.83 | 7.23 | 0.841826 | 26.579 |
| 192 | `speed` | 57.54 | 84 | 89.61 | 6.99 | 0.842144 | 26.600 |
| 192 | `torchops` | 71.40 | 97 | 102.19 | 7.48 | 0.841950 | 26.576 |

- `balanced` matched all 576 reference FP32 attention outputs in a 192-frame verification run. It still changes the VAE. The `speed` checks changed all 192 and 576 attention outputs at 72 and 192 frames. Maximum per-call relative L2 errors were 0.500% and 0.576%, respectively. Scores against the source panel do not establish pixel equality.
- For a control with only the original VAE restored, `origvae` took 169.05 s for 192 frames in one run. The fused kernels saved about 5.68 s of LTX time against the otherwise matching PyTorch quantization preset.
- With new, separate MIOpen user databases, the first and second 72-frame LTX times were 158.08 / 65.33 s for `base` and 41.62 / 21.39 s for `balanced`. Each pair is a single observation. These runs are separate from the table.
- The wall timer includes HIPRTC preparation. The CLI timer begins later. PDH samples only this process. The results on this 16 GiB GPU do not establish an 8 GiB operating budget. The benchmark does not change launcher defaults.
