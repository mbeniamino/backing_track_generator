#pragma once

// An audio effect for the captured input, whatever its plugin format, and the
// chain that runs them in the audio callback.

#include "errors.h"

#include <QString>

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

namespace btg::live {

constexpr int MaxBlock = 8192; // frames an effect processes at once, at most

class EffectError : public Error
{
public:
    using Error::Error;
};

struct EffectInfo
{
    QString format; // "LV2"
    QString id; // unique within the format (LV2: the plugin's URI)
    QString name, maker, category;
    int inputs = 0, outputs = 0; // audio
};

struct EffectParam
{
    enum class Kind { Number, Integer, Toggle, Choice, File };
    int index = 0; // for Effect::value / setValue
    QString name, unit;
    Kind kind = Kind::Number;
    float min = 0, max = 1, def = 0;
    bool logarithmic = false;
    std::vector<std::pair<float, QString>> choices;
    QString fileId; // Kind::File: for setFile
};

class Effect
{
public:
    virtual ~Effect() = default;

    virtual const EffectInfo &info() const = 0;
    virtual const std::vector<EffectParam> &params() const = 0;
    virtual float value(int index) const = 0;
    virtual void setValue(int index, float value) = 0;
    virtual QString file(const QString &fileId) const = 0;
    virtual void setFile(const QString &fileId, const QString &path) = 0;
    virtual int latencyFrames() const = 0; // reported by the plugin

    // The plugin's state (parameters, files, internal data) as text.
    virtual QString saveState() = 0;
    virtual void restoreState(const QString &state) = 0;

    // The plugin's own window.
    virtual bool hasWindow() const = 0;
    virtual void showWindow() = 0;
    virtual void hideWindow() = 0;
    virtual bool windowVisible() const = 0;

    // Audio thread: process `frames` (<= MaxBlock) of left and right in place.
    // `stereo` says if they differ, and is updated: mono stays mono through
    // mono effects, which then run only once.
    virtual void process(float *left, float *right, int frames, bool &stereo) = 0;

    std::atomic<bool> bypass{false};
};

using EffectPtr = std::shared_ptr<Effect>;

// The effects of the captured input. The list is changed by the GUI thread;
// process() runs in the audio callback and never waits: it only tries the
// lock, which the GUI holds just while it swaps the list.
class EffectChain
{
public:
    void set(std::vector<EffectPtr> effects)
    {
        std::lock_guard lock(m_mutex);
        m_effects.swap(effects);
    } // the removed effects are destroyed here (by the caller's thread), unlocked

    std::vector<EffectPtr> effects() const
    {
        std::lock_guard lock(m_mutex);
        return m_effects;
    }

    void process(float *left, float *right, int frames, bool &stereo)
    {
        std::unique_lock lock(m_mutex, std::try_to_lock);
        if (!lock) {
            std::fill_n(left, frames, 0.0f);
            std::fill_n(right, frames, 0.0f);
            return;
        }
        for (const EffectPtr &e : m_effects)
            if (!e->bypass.load(std::memory_order_relaxed))
                e->process(left, right, frames, stereo);
    }

private:
    mutable std::mutex m_mutex;
    std::vector<EffectPtr> m_effects;
};

} // namespace btg::live
