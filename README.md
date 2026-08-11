[![Build Status](https://github.com/lincbrain/Fibers.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/lincbrain/Fibers.jl/actions/workflows/CI.yml?query=branch%3Amaster)

<img src="docs/fibers-logo-dark.png" width=400>

### Load this package

If you want julia (and this package) to use multi-threading for faster computation, you have to explicitly tell it to. You can do that either by starting julia  with ```julia --thread auto```, or by setting the environment variable ```JULIA_NUM_THREADS``` to ```auto``` before starting julia. (This will use the total number of CPU threads available on your computer. Alternatively, you can specify a number of threads in place of ```auto```.)

```julia
julia> using Fibers
```

### Read .mgh, .mgz, .nii, .nii.gz volumes

```julia
julia> aa = mri_read("/usr/local/freesurfer/dev/subjects/fsaverage/mri/aparc+aseg.mgz");

julia> fa = mri_read("/usr/local/freesurfer/dev/trctrain/hcp/MGH35_HCP_FA_template.nii.gz");
```

### Display volume and header summary info in the terminal

```julia
julia> disp(aa)

julia> disp(fa)
```

### Display a slice view of the volume in a pop-up window

By default this will be an axial view, middle slice, first frame. See ```?fs.show``` for how to change what is displayed.

```julia
julia> show(aa)

julia> show(fa)
```

### Write .mgh, .mgz, .nii, .nii.gz volumes

```julia
julia> mri_write(aa, "/tmp/aparc+aseg.nii.gz")

julia> mri_write(fa, "/tmp/MGH35_HCP_FA_template.mgz")
```

### Read Bruker scan directories

```julia
julia> ph = mri_read("/opt/nmrdata/PV-7.0.0/ayendiki/Phantom.cO1/5/");
```

### Read a .trk tractography streamline file

```julia
julia> tr = trk_read("/usr/local/freesurfer/dev/trctrain/hcp/mgh_1001/syn/acomm.bbr.prep.trk");
```

### Write a .trk tractography streamline file

```julia
julia> trk_write(tr, "/tmp/acomm.trk")
```

## DeconvolutionEngine

Below are examples of how to use DeconvolutionEngine functions. Most of these functions have additional options so please refer to the documentation next to each function for more ways to use them.

### load files

```julia
julia> diffusion_dirs, diffusion_signals, b_val, affine = Fibers.DeconvolutionEngine.LoadDWI.load_single_shell_dwi(<DWI file>, <bval file>, <bvec file>)
```

```julia
julia> diffusion_dirs, diffusion_signals, bvals, affine = Fibers.DeconvolutionEngine.LoadDWI.load_multi_shell_dwi(<DWI file>, <bval file>, <bvec file>)
```

### Generate single shell response function

```julia
# can also pass in all the files you would pass into load_single_shell_dwi
julia> response = Fibers.DeconvolutionEngine.Tournier.tournier(diffusion_dirs, diffusion_signals, bvals)
```

### Generate multi shell multi tissue response function

```julia
# can also pass in all the files you would pass into load_multi_shell_dwi
julia> responses = Fibers.DeconvolutionEngine.Dhollander.dhollander(diffusion_dirs, diffusion_signals, bvals)
```

### Generate Cartesian multi tissue response function

```julia
# can also pass in all the files you would pass into load_multi_shell_dwi
julia> responses = Fibers.DeconvolutionEngine.Dhollander.dhollander(diffusion_dirs, diffusion_signals, bvals, spherical=false)
```

### Generate single shell CSD

```julia
julia> mask = Fibers.DeconvolutionEngine.Mask.get_mask(diffusion_signals, bvals)
julia> fods = Fibers.DeconvolutionEngine.CSD.dwi2fod(response, diffusion_signals, diffusion_dirs, mask)
```

### Generate multi shell multi tissue CSD or Cartesian multi tissue

```julia
julia> mask = Fibers.DeconvolutionEngine.Mask.get_mask(diffusion_signals, bvals)
julia> fods = Fibers.DeconvolutionEngine.MSMT_CSD.dwi2fod(response, diffusion_signals, diffusion_dirs, mask)
```

### Tutorial

[A gentle introduction to diffusion MRI](https://github.com/freesurfer/FreeSurfer.jl/blob/master/docs/tutorial.ipynb)

### Acknowledgements

Development of this package is supported by the NIH National Institute of Neurologic Disorders and Stroke (grants UM1-NS132358, R01-NS119911, R01-NS127353).

