# demucs.cpp (modified copy)

Inference code for the Demucs v4 (hybrid transformer) model, taken from
[demucs.cpp](https://github.com/sevagh/demucs.cpp) by Sevag H, MIT License
(see `LICENSE`, kept verbatim). This is not an external dependency: only the
files below were copied, and they were modified for this project.

- Upstream commit: `4edae497a114de1ccb17ac9b4a2b8fc0144714d7` ("Remove website
  references from the docs").
- Copied from upstream `src/`: `conv.hpp`, `crosstransformer.{cpp,hpp}`,
  `dsp.{cpp,hpp}`, `encdec.{cpp,hpp}`, `layers.{cpp,hpp}`, `model.hpp`,
  `model_apply.cpp`, `model_inference.cpp`, `model_load.cpp`, `tensor.hpp`.
- Not copied: `lstm.{cpp,hpp}` (v3 only), the CLI programs, libnyquist, the
  WebAssembly build, the tests and scripts.

Each file starts with a note saying whether it was modified. Some files are
new, written for this project: `conv.cpp` (convolution kernels),
`team.{cpp,hpp}` (threads) and `profile.hpp` (opt-in profiling).

## Changes

1. **v3 removed:** the Demucs v3 (`hdemucs_mmi`) model and its code
   (`demucscpp_v3` namespace, LSTM, local attention).
2. **Weights by name** (`model_load.cpp`): `load_demucs_model()` takes the
   tensors by state dict name (`tensor_view`: float16 data and shape) instead
   of reading a ggml file, so the app loads the official safetensors directly.
   Every tensor's shape is checked dimension by dimension (upstream only
   compared element counts), every expected tensor must be present, and errors
   are `model_load_error` exceptions instead of messages and `false`.
3. **Parallel segments** (`model_apply.cpp`): the 7.8 s segments are separated
   by `inference_options::threads` workers, each with its own buffers; the
   result is bit-identical whatever the number of workers (`model_apply.cpp`
   is compiled with `-ffp-contract=off`, as fused multiply-adds would make the
   overlap-add depend on the order in which segments finish).
4. **Last segment padding** (`model_apply.cpp`): a segment shorter than 7.8 s
   (the last one) is padded with the audio around it, as PyTorch Demucs does
   (`TensorChunk.padded`), instead of zeros. With this the output matches
   PyTorch's to float precision (55–64 dB SDR on the loud stems).
5. **Time shift:** chosen with a seeded `std::mt19937`
   (`inference_options::seed`) instead of `rand()`, or fixed
   (`inference_options::shift_offset`).
6. **DC offset:** shared out between the sources (`mean / nb_sources`) instead
   of added to each one, so the stems sum to the mix.
7. **Progress and errors:** progress callbacks without string formatting, and a
   callback may throw to cancel (the exception is rethrown once all workers
   stop). No console output; `exit()` calls replaced by exceptions.
8. **Speed** (first round: separation 3.4x faster than upstream, same output: the
   SDR against PyTorch is unchanged to 0.01 dB or better):
   - convolutions (`conv.hpp`, `conv.cpp`): blocked im2col instead of a
     whole-tensor one (up to 300 MB per call), transposed convolutions
     without upstream's mostly-zero im2col matrix, 1-D convolutions on the
     tensors' own layout instead of shuffling to and from the 2-D one, GELU
     with Eigen's vectorised `erf`;
   - group/layer norm (`layers.cpp`): memory-order passes with double
     accumulators instead of per-slice copies and a square root per element;
     biased variance, as PyTorch computes it (upstream divided by n - 1; this
     brought the output 2-8 dB closer to PyTorch's);
   - attention (`layers.cpp`): heads as column blocks (no copies), scores
     computed transposed so each softmax runs over a contiguous column, no
     replicated temporaries; vectorised GLU.
9. **Threads within a segment** (`team.hpp`, for live use): every loop of the
   inference can be split between the threads of a `thread_team`, and the
   frequency and time branches run at the same time. The pieces don't depend
   on the number of threads, so the output is bit-identical with any number.
   Ryzen 9 7900, one segment: 2.55 s with 1 thread, 0.77 s with 4, 0.61 s with
   6, 0.52 s with 12 (then the memory is the limit).
10. **Speed, second round** (one segment on one core: 3.55 s -> 2.55 s; a song on
   12 cores: 1.9x faster; the output differs from before by rounding only,
   -84 dB or less):
   - weights used as stored instead of copied for each convolution;
   - transformer layers processed in groups of 96 tokens, each going through
     as many steps as possible while in the cache; the end of the DConv blocks
     in one pass;
   - spectrograms read and written where the model has them, without upstream's
     second padding, unused frames and intermediate copies (`dsp.cpp`).
11. **Only the end of a segment** (`model_inference()`'s `tail_frames`, for live
   use): the decoder can work on the last part only (0.52 s -> 0.40 s with 3 s).
   This changes the norms' statistics, so the result is slightly different.
12. **Profiling** (`profile.hpp`): `-DDEMUCS_PROFILE` times named scopes and
   checkpoints (single-threaded runs); without it the macros compile to nothing.
