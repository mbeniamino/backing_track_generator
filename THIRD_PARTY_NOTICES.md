# Third-party notices

Benji's Backing Track Generator is MIT licensed (see `LICENSE`). It contains or uses
the following software. This file is installed with the application and shown
in Help › About.

## Included in the source and the binaries

### demucs.cpp — MIT

Parts of [demucs.cpp](https://github.com/sevagh/demucs.cpp), modified
(`third_party/demucs_cpp/`).

```
MIT License

Copyright (c) 2023 Sevag H

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### beat_this — MIT

The beat detection (`src/core/beat_this.*`) is a C++ port of the inference
code of [beat_this](https://github.com/CPJKU/beat_this) by Francesco Foscarin
and Jan Schlüter (Institute of Computational Perception, JKU Linz). Its
weights are listed below.

```
MIT License

Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### BS-RoFormer, rotary-embedding-torch — MIT

beat_this' transformer is adapted from Phil Wang's
[BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) and uses his
[rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch);
the port follows both.

```
MIT License

Copyright (c) 2021 Phil Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Eigen — MPL-2.0

[Eigen](https://eigen.tuxfamily.org) headers (`third_party/eigen/`),
unmodified. Mozilla Public License 2.0; some files also under BSD or
Apache-2.0 terms. Source: https://gitlab.com/libeigen/eigen (commit
`dd8c71e6`), and in this project's source. Full license texts:
`third_party/eigen/COPYING.MPL2`, `COPYING.BSD`, `COPYING.APACHE`.

## Model weights (downloaded on first use, not included)

### Demucs (htdemucs_6s) — MIT

The separation model is [Demucs](https://github.com/facebookresearch/demucs)
by Alexandre Défossez (Meta Platforms, Inc.), MIT License; demucs.cpp is a port
of its inference code. Weights: https://huggingface.co/adefossez/HTDemucs-6s

```
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### beat_this (final0) — MIT

The beat detection model's weights: beat_this' "final0" checkpoint, from
https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt
(the official download of beat_this; MIT License, as its code above).

## Linked libraries (dynamically; not included in the source)

- **Qt 6** — LGPL-3.0 (https://www.qt.io/licensing). Source: https://download.qt.io
- **libsndfile** — LGPL-2.1 (https://libsndfile.github.io/libsndfile/)
- **PortAudio** — MIT-style, below (http://www.portaudio.com)
- **PipeWire** (MIT), **lilv** and **LV2** (ISC), **libX11** (MIT) — the live app only, as
  system libraries. LV2 plugins are separate programs, loaded from the system at the
  user's choice, each under its own license.
- **ffmpeg** — run as a separate program when installed, for formats libsndfile can't read.

### PortAudio

```
PortAudio Portable Real-Time Audio Library
Copyright (c) 1999-2006 Ross Bencina and Phil Burk

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files
(the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR
ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The text above constitutes the entire PortAudio license; however,
the PortAudio community also makes the following non-binding requests:

Any person wishing to distribute modifications to the Software is
requested to send the modifications to the original developer so that
they can be incorporated into the canonical version. It is also
requested that these non-binding requests be included along with the
license above.
```

## In the AppImage

The AppImage also contains the libraries above and the ones they use, as
shared libraries in its `usr/lib` (`--appimage-extract` unpacks them; each can
be replaced with a compatible build). PortAudio is version 19.7.0, built
unmodified without JACK support
(https://files.portaudio.com/archives/pa_stable_v190700_20210406.tgz). The
others are the unmodified builds of the Linux distribution the AppImage was
built on; their source is that distribution's source packages. They are:
Qt 6 (LGPL-3.0: Core, Gui, Widgets, Network, DBus, Wayland client, XCB, and
their plugins); libsndfile (LGPL-2.1) with libFLAC, libogg, libvorbis, libopus
(BSD-3-Clause), mpg123 (LGPL-2.1) and LAME (LGPL-2.0); OpenSSL (Apache-2.0);
ICU (Unicode License v3); GLib and libproxy (LGPL-2.1); libcurl (curl license),
nghttp2, nghttp3, ngtcp2 (MIT), libssh2 (BSD-3-Clause), libpsl (MIT), libidn2
and libunistring (LGPL-3.0 or GPL-2.0), Kerberos (MIT license), keyutils
(LGPL-2.1); libsystemd, libmount, libblkid (LGPL-2.1); D-Bus (AFL-2.1 or
GPL-2.0); libffi, libxkbcommon, libXau, libXdmcp, the xcb utility libraries,
libwayland-cursor, md4c, duktape (MIT-style); libpng (libpng license); PCRE2,
double-conversion, zstd, brotli, libb2, bzip2 (BSD-style or MIT); liburing
(MIT or LGPL-2.1); libgomp (GPL-3.0 with the GCC Runtime Library Exception);
graphite2 (MPL-2.0 or LGPL-2.1).
