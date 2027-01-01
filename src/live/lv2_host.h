#pragma once

// LV2 plugins as effects, with lilv. Supported: audio effects with 1 or 2
// inputs and outputs (more inputs, e.g. side chains, get silence), control
// ports, atom ports (file parameters: patch:writable properties with a path,
// e.g. Neural Amp Modeler's model), the worker, options, state and buf-size
// extensions, and X11 plugin windows (XWayland on Wayland).

#include "effect.h"

#include <memory>
#include <vector>

namespace btg::live {

class Lv2Host
{
public:
    Lv2Host(); // finds the installed plugins ($LV2_PATH, ~/.lv2, /usr/lib/lv2, ...)
    ~Lv2Host();
    Lv2Host(const Lv2Host &) = delete;
    Lv2Host &operator=(const Lv2Host &) = delete;

    // The usable effects, by name.
    const std::vector<EffectInfo> &effects() const;

    // Load one, ready to process. Throws EffectError. The host must outlive it.
    // `blockFrames`: the usual block size (larger ones work, up to MaxBlock).
    EffectPtr load(const QString &uri, double sampleRate, int blockFrames);

    struct World;

private:
    std::unique_ptr<World> m_world;
};

} // namespace btg::live
