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
