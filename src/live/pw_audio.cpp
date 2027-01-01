#include "pw_audio.h"

#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>

#include <pipewire/device.h>
#include <pipewire/extensions/metadata.h>
#include <pipewire/filter.h>
#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <spa/param/props.h>
#include <spa/param/route.h>
#include <spa/pod/builder.h>
#include <spa/pod/iter.h>
#include <spa/pod/parser.h>
#include <spa/utils/result.h>

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <set>

namespace btg::live {

namespace {

constexpr int GainRampFrames = 480;
const char *const Group = "btg-live"; // all our nodes run from one clock: the output device's

QString str(const char *s)
{
    return s ? QString::fromUtf8(s) : QString();
}

void raise(std::atomic<float> &peak, float value)
{
    if (value > peak.load(std::memory_order_relaxed))
        peak.store(value, std::memory_order_relaxed);
}

} // namespace

struct PwAudio::Impl
{
    struct Node
    {
        QString name, description, mediaClass;
        int priority = 0;
    };
    struct Port
    {
        std::uint32_t node = 0;
        bool input = false;
        int index = 0; // among the node's ports of this direction
        QString name, channel;
    };
    struct Link
    {
        pw_proxy *proxy = nullptr;
    };

    struct Volume
    {
        std::vector<float> channels; // linear
        bool mute = false;
        float level() const { return channels.empty() ? 0.0f : *std::max_element(channels.begin(), channels.end()); }
        bool same(const Volume &o) const
        {
            return channels.empty() == o.channels.empty() && mute == o.mute && std::abs(level() - o.level()) < 1e-5f;
        }
    };

    explicit Impl(PwAudio *q) : q(q) {}

    PwAudio *q;
    pw_thread_loop *loop = nullptr;
    pw_context *context = nullptr;
    pw_core *core = nullptr;
    pw_registry *registry = nullptr;
    pw_metadata *metadata = nullptr;
    std::uint32_t metadataId = SPA_ID_INVALID;
    spa_hook coreListener{}, registryListener{}, metadataListener{};
    QString error;
    int syncSeq = -1;

    std::map<std::uint32_t, Node> nodes;
    std::map<std::uint32_t, Port> ports;
    QString configuredSink, effectiveSink; // the default sink: chosen by the user; in use
    int rate = 48000;

    // running
    bool running = false;
    QString output, previousConfigured;
    std::shared_ptr<SongPipeline> songs;
    std::shared_ptr<EffectChain> effects;
    Volume sinkShown; // the volume our sink shows
    bool sinkReady = false; // it shows the device's
    pw_stream *sink = nullptr, *player = nullptr;
    pw_filter *filter = nullptr;
    spa_hook sinkListener{}, playerListener{}, filterListener{};
    void *inPorts[2] = {}, *outPorts[2] = {};
    std::map<std::pair<std::uint32_t, std::uint32_t>, Link> links; // by output, input port
    QString input;
    int inputChannel = -1;
    int requestedBlock = 0;

    // the output device's volume
    pw_node *deviceNode = nullptr;
    pw_device *card = nullptr; // its sound card, which has the volume (none: the node has)
    spa_hook deviceListener{}, cardListener{};
    std::uint32_t deviceId = SPA_ID_INVALID;
    int routeIndex = -1, routeDevice = -1;
    Volume device;

    // shared with the audio callbacks
    std::atomic<float> gain{1.0f}, level{1.0f}, inPeak{0.0f}, outPeak{0.0f}, load{0.0f};
    std::atomic<bool> stereoInput{false};
    std::atomic<int> block{0}, blockRate{0};
    float gainNow = 0.0f, levelNow = 0.0f;
    std::vector<float> left = std::vector<float>(MaxBlock), right = std::vector<float>(MaxBlock);

    struct Lock
    {
        explicit Lock(pw_thread_loop *l) : loop(l) { pw_thread_loop_lock(loop); }
        ~Lock() { pw_thread_loop_unlock(loop); }
        pw_thread_loop *loop;
    };

    bool connect();
    void startNodes();
    void stopNodes();
    void updateLinks();
    void changed() { QMetaObject::invokeMethod(q, &PwAudio::devicesChanged, Qt::QueuedConnection); }
    void fail(const QString &message)
    {
        QMetaObject::invokeMethod(q, [q = q, message] { Q_EMIT q->failed(message); }, Qt::QueuedConnection);
    }
    std::uint32_t nodeId(const QString &name) const
    {
        for (const auto &[id, n] : nodes)
            if (n.name == name)
                return id;
        return SPA_ID_INVALID;
    }
    std::vector<std::uint32_t> portsOf(std::uint32_t node, bool input) const
    {
        std::vector<std::uint32_t> out;
        for (const auto &[id, p] : ports)
            if (p.node == node && p.input == input)
                out.push_back(id);
        // The channels' order (global ids come in any order).
        std::sort(out.begin(), out.end(), [this](auto a, auto b) { return ports.at(a).index < ports.at(b).index; });
        return out;
    }

    static void onGlobal(void *data, std::uint32_t id, std::uint32_t permissions, const char *type,
                         std::uint32_t version, const spa_dict *props);
    static void onGlobalRemove(void *data, std::uint32_t id);
    static int onMetadata(void *data, std::uint32_t subject, const char *key, const char *type, const char *value);
    static void onSink(void *data);
    static void onPlayer(void *data);
    static void onFilter(void *data, spa_io_position *position);
    static bool readVolume(const spa_pod *param, Volume &v);
    static const spa_pod *buildProps(spa_pod_builder *b, const Volume &v, bool unity);
    void mirrorVolume();
    void setDeviceVolume(float level, bool mute);
    void dropDevice();
    void watchDevice();
    static void onDeviceInfo(void *data, const pw_node_info *info);
    void volumeChanged() { QMetaObject::invokeMethod(q, &PwAudio::outputVolumeChanged, Qt::QueuedConnection); }
    static void onSinkParam(void *data, std::uint32_t id, const spa_pod *param);
    static void onStreamState(void *data, pw_stream_state old, pw_stream_state state, const char *error);
};

// ----- audio callbacks (real-time threads) --------------------------------------------------

void PwAudio::Impl::onSink(void *data)
{
    auto *d = static_cast<Impl *>(data);
    while (pw_buffer *b = pw_stream_dequeue_buffer(d->sink)) {
        const spa_data &s = b->buffer->datas[0];
        if (s.data && s.chunk->size > 0) {
            const std::uint32_t offset = std::min(s.chunk->offset, s.maxsize);
            const std::uint32_t size = std::min(s.chunk->size, s.maxsize - offset);
            d->songs->push(reinterpret_cast<const float *>(static_cast<const char *>(s.data) + offset),
                           int(size / (2 * sizeof(float))));
        }
        pw_stream_queue_buffer(d->sink, b);
    }
}

void PwAudio::Impl::onPlayer(void *data)
{
    auto *d = static_cast<Impl *>(data);
    pw_buffer *b = pw_stream_dequeue_buffer(d->player);
    if (!b)
        return;
    spa_data &s = b->buffer->datas[0];
    if (s.data) {
        int frames = int(s.maxsize / (2 * sizeof(float)));
        if (b->requested)
            frames = std::min(frames, int(b->requested));
        d->songs->pull(static_cast<float *>(s.data), frames);
        s.chunk->offset = 0;
        s.chunk->stride = 2 * sizeof(float);
        s.chunk->size = std::uint32_t(frames) * 2 * sizeof(float);
    }
    pw_stream_queue_buffer(d->player, b);
}

void PwAudio::Impl::onFilter(void *data, spa_io_position *position)
{
    auto *d = static_cast<Impl *>(data);
    const int total = int(position->clock.duration);
    const int rate = int(position->clock.rate.denom);
    d->block.store(total, std::memory_order_relaxed);
    d->blockRate.store(rate, std::memory_order_relaxed);
    const auto t0 = std::chrono::steady_clock::now();
    const float *in[2];
    float *out[2];
    for (int c = 0; c < 2; ++c) {
        in[c] = static_cast<const float *>(pw_filter_get_dsp_buffer(d->inPorts[c], std::uint32_t(total)));
        out[c] = static_cast<float *>(pw_filter_get_dsp_buffer(d->outPorts[c], std::uint32_t(total)));
    }
    const bool stereoIn = d->stereoInput.load(std::memory_order_relaxed);
    const float gain = d->gain.load(std::memory_order_relaxed), level = d->level.load(std::memory_order_relaxed);
    constexpr float step = 1.0f / GainRampFrames;
    float inPeak = 0, outPeak = 0;
    for (int at = 0; at < total; at += MaxBlock) {
        const int n = std::min(MaxBlock, total - at);
        float *l = d->left.data(), *r = d->right.data();
        for (int i = 0; i < n; ++i) {
            d->gainNow += std::clamp(gain - d->gainNow, -step, step);
            l[i] = in[0] ? in[0][at + i] * d->gainNow : 0.0f;
            r[i] = !stereoIn ? l[i] : in[1] ? in[1][at + i] * d->gainNow : 0.0f;
            inPeak = std::max({inPeak, std::abs(l[i]), std::abs(r[i])});
        }
        bool stereo = stereoIn;
        d->effects->process(l, r, n, stereo);
        for (int i = 0; i < n; ++i) {
            d->levelNow += std::clamp(level - d->levelNow, -step, step);
            l[i] *= d->levelNow;
            r[i] *= d->levelNow;
            outPeak = std::max({outPeak, std::abs(l[i]), std::abs(r[i])});
        }
        if (out[0])
            std::copy_n(l, n, out[0] + at);
        if (out[1])
            std::copy_n(r, n, out[1] + at);
    }
    raise(d->inPeak, inPeak);
    raise(d->outPeak, outPeak);
    const double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (total > 0 && rate > 0)
        raise(d->load, float(spent * rate / total));
}

// ----- PipeWire's thread ------------------------------------------------------------------------

void PwAudio::Impl::onGlobal(void *data, std::uint32_t id, std::uint32_t, const char *type, std::uint32_t,
                             const spa_dict *props)
{
    auto *d = static_cast<Impl *>(data);
    if (!props)
        return;
    auto get = [props](const char *key) { return str(spa_dict_lookup(props, key)); };
    if (!std::strcmp(type, PW_TYPE_INTERFACE_Node)) {
        Node n;
        n.name = get(PW_KEY_NODE_NAME);
        n.description = get(PW_KEY_NODE_DESCRIPTION);
        if (n.description.isEmpty())
            n.description = n.name;
        n.mediaClass = get(PW_KEY_MEDIA_CLASS);
        n.priority = get(PW_KEY_PRIORITY_SESSION).toInt();
        d->nodes[id] = n;
        d->watchDevice();
        d->changed();
    } else if (!std::strcmp(type, PW_TYPE_INTERFACE_Port)) {
        Port p;
        p.node = get(PW_KEY_NODE_ID).toUInt();
        p.input = get(PW_KEY_PORT_DIRECTION) == QLatin1String("in");
        p.index = get(PW_KEY_PORT_ID).toInt();
        p.name = get(PW_KEY_PORT_NAME);
        p.channel = get(PW_KEY_AUDIO_CHANNEL);
        d->ports[id] = p;
        d->updateLinks();
        d->changed();
    } else if (!std::strcmp(type, PW_TYPE_INTERFACE_Metadata) && !d->metadata
               && get(PW_KEY_METADATA_NAME) == QLatin1String("default")) {
        static const pw_metadata_events events = [] {
            pw_metadata_events e{};
            e.version = PW_VERSION_METADATA_EVENTS;
            e.property = &Impl::onMetadata;
            return e;
        }();
        d->metadata = static_cast<pw_metadata *>(
            pw_registry_bind(d->registry, id, type, PW_VERSION_METADATA, 0));
        d->metadataId = id;
        pw_metadata_add_listener(d->metadata, &d->metadataListener, &events, d);
    }
}

void PwAudio::Impl::onGlobalRemove(void *data, std::uint32_t id)
{
    auto *d = static_cast<Impl *>(data);
    if (id == d->metadataId) { // the session manager restarted
        spa_hook_remove(&d->metadataListener);
        pw_proxy_destroy(reinterpret_cast<pw_proxy *>(d->metadata));
        d->metadata = nullptr;
        d->metadataId = SPA_ID_INVALID;
    }
    if (d->nodes.erase(id) + d->ports.erase(id) > 0) {
        d->watchDevice();
        d->updateLinks();
        d->changed();
    }
}

int PwAudio::Impl::onMetadata(void *data, std::uint32_t subject, const char *key, const char *, const char *value)
{
    auto *d = static_cast<Impl *>(data);
    if (subject != PW_ID_CORE || !key)
        return 0;
    const bool configured = !std::strcmp(key, "default.configured.audio.sink");
    if (!configured && std::strcmp(key, "default.audio.sink"))
        return 0;
    const QString name = QJsonDocument::fromJson(QByteArray(value ? value : "")).object()
                             .value(QLatin1String("name")).toString();
    (configured ? d->configuredSink : d->effectiveSink) = name;
    d->changed();
    return 0;
}

// Volumes and mute in a Props object; false: none there.
bool PwAudio::Impl::readVolume(const spa_pod *param, Volume &v)
{
    if (!param || !spa_pod_is_object(param))
        return false;
    bool found = false;
    const auto *object = reinterpret_cast<const spa_pod_object *>(param);
    const spa_pod_prop *prop;
    SPA_POD_OBJECT_FOREACH (object, prop) {
        if (prop->key == SPA_PROP_mute) {
            found = spa_pod_get_bool(&prop->value, &v.mute) == 0 || found;
        } else if (prop->key == SPA_PROP_channelVolumes) {
            float values[SPA_AUDIO_MAX_CHANNELS];
            const std::uint32_t n = spa_pod_copy_array(&prop->value, SPA_TYPE_Float, values, SPA_AUDIO_MAX_CHANNELS);
            if (n > 0) {
                v.channels.assign(values, values + n);
                found = true;
            }
        }
    }
    return found;
}

// `unity`: keep the audio at full level whatever the volume.
const spa_pod *PwAudio::Impl::buildProps(spa_pod_builder *b, const Volume &v, bool unity)
{
    spa_pod_frame frame;
    spa_pod_builder_push_object(b, &frame, SPA_TYPE_OBJECT_Props, SPA_PARAM_Props);
    spa_pod_builder_prop(b, SPA_PROP_mute, 0);
    spa_pod_builder_bool(b, v.mute);
    spa_pod_builder_prop(b, SPA_PROP_channelVolumes, 0);
    spa_pod_builder_array(b, sizeof(float), SPA_TYPE_Float, std::uint32_t(v.channels.size()), v.channels.data());
    if (unity) {
        const std::vector<float> ones(v.channels.size(), 1.0f);
        spa_pod_builder_prop(b, SPA_PROP_softMute, 0);
        spa_pod_builder_bool(b, false);
        spa_pod_builder_prop(b, SPA_PROP_softVolumes, 0);
        spa_pod_builder_array(b, sizeof(float), SPA_TYPE_Float, std::uint32_t(ones.size()), ones.data());
    }
    return static_cast<const spa_pod *>(spa_pod_builder_pop(b, &frame));
}

// Show the device's volume on our sink.
void PwAudio::Impl::mirrorVolume()
{
    if (!sink)
        return;
    sinkShown.mute = device.mute;
    sinkShown.channels.assign(2, device.channels.empty() ? 1.0f : device.level());
    std::uint8_t buf[2048];
    spa_pod_builder b = SPA_POD_BUILDER_INIT(buf, sizeof buf);
    pw_stream_set_param(sink, SPA_PARAM_Props, buildProps(&b, sinkShown, true));
}

// Our sink's volume was set, e.g. with the volume keys: it is the device's.
void PwAudio::Impl::onSinkParam(void *data, std::uint32_t id, const spa_pod *param)
{
    auto *d = static_cast<Impl *>(data);
    Volume v = d->sinkShown;
    if (id != SPA_PARAM_Props || !readVolume(param, v) || v.same(d->sinkShown))
        return;
    if (d->sinkReady && !d->device.channels.empty())
        d->setDeviceVolume(v.level(), v.mute);
    d->mirrorVolume(); // also makes the audio full level again
}

// Set the device's volume (linear), keeping its balance.
void PwAudio::Impl::setDeviceVolume(float level, bool mute)
{
    if (!deviceNode || device.channels.empty())
        return;
    const float now = device.level();
    for (float &c : device.channels)
        c = now > 0 ? c * level / now : level;
    device.mute = mute;
    std::uint8_t buf[2048];
    spa_pod_builder b = SPA_POD_BUILDER_INIT(buf, sizeof buf);
    if (card && routeIndex >= 0) { // a sound card's: as desktops do, so it is also remembered
        spa_pod_frame frame;
        spa_pod_builder_push_object(&b, &frame, SPA_TYPE_OBJECT_ParamRoute, SPA_PARAM_Route);
        spa_pod_builder_prop(&b, SPA_PARAM_ROUTE_index, 0);
        spa_pod_builder_int(&b, routeIndex);
        spa_pod_builder_prop(&b, SPA_PARAM_ROUTE_device, 0);
        spa_pod_builder_int(&b, routeDevice);
        spa_pod_builder_prop(&b, SPA_PARAM_ROUTE_props, 0);
        buildProps(&b, device, false);
        spa_pod_builder_prop(&b, SPA_PARAM_ROUTE_save, 0);
        spa_pod_builder_bool(&b, true);
        const auto *pod = static_cast<const spa_pod *>(spa_pod_builder_pop(&b, &frame));
        pw_device_set_param(card, SPA_PARAM_Route, 0, pod);
    } else {
        pw_node_set_param(deviceNode, SPA_PARAM_Props, 0, buildProps(&b, device, false));
    }
}

void PwAudio::Impl::dropDevice()
{
    if (card) {
        spa_hook_remove(&cardListener);
        pw_proxy_destroy(reinterpret_cast<pw_proxy *>(card));
    }
    if (deviceNode) {
        spa_hook_remove(&deviceListener);
        pw_proxy_destroy(reinterpret_cast<pw_proxy *>(deviceNode));
    }
    card = nullptr;
    deviceNode = nullptr;
    deviceId = SPA_ID_INVALID;
    routeIndex = routeDevice = -1;
    device = {};
}

// Follow the output device's volume, as it comes and goes.
void PwAudio::Impl::watchDevice()
{
    const std::uint32_t id = output.isEmpty() ? SPA_ID_INVALID : nodeId(output);
    if (id == deviceId)
        return;
    dropDevice();
    volumeChanged();
    if (id == SPA_ID_INVALID)
        return;
    deviceId = id;
    deviceNode = static_cast<pw_node *>(pw_registry_bind(registry, id, PW_TYPE_INTERFACE_Node, PW_VERSION_NODE, 0));
    static const pw_node_events nodeEvents = [] {
        pw_node_events e{};
        e.version = PW_VERSION_NODE_EVENTS;
        e.info = &Impl::onDeviceInfo;
        e.param = [](void *data, int, std::uint32_t id, std::uint32_t, std::uint32_t, const spa_pod *param) {
            auto *d = static_cast<Impl *>(data);
            if (id != SPA_PARAM_Props || !readVolume(param, d->device))
                return;
            if (!d->device.same(d->sinkShown))
                d->mirrorVolume();
            d->volumeChanged();
        };
        return e;
    }();
    pw_node_add_listener(deviceNode, &deviceListener, &nodeEvents, this);
    std::uint32_t ids[] = {SPA_PARAM_Props};
    pw_node_subscribe_params(deviceNode, ids, 1);
}

// Which sound card, and which of its outputs, the device is.
void PwAudio::Impl::onDeviceInfo(void *data, const pw_node_info *info)
{
    auto *d = static_cast<Impl *>(data);
    if (d->card || !info->props)
        return;
    const char *cardId = spa_dict_lookup(info->props, PW_KEY_DEVICE_ID);
    const char *output = spa_dict_lookup(info->props, "card.profile.device");
    if (!cardId || !output)
        return;
    d->routeDevice = std::atoi(output);
    d->card = static_cast<pw_device *>(pw_registry_bind(d->registry, std::uint32_t(std::atoi(cardId)),
                                                        PW_TYPE_INTERFACE_Device, PW_VERSION_DEVICE, 0));
    static const pw_device_events cardEvents = [] {
        pw_device_events e{};
        e.version = PW_VERSION_DEVICE_EVENTS;
        e.param = [](void *data, int, std::uint32_t id, std::uint32_t, std::uint32_t, const spa_pod *param) {
            auto *d = static_cast<Impl *>(data);
            std::int32_t index = -1, device = -1;
            if (id == SPA_PARAM_Route && param
                && spa_pod_parse_object(param, SPA_TYPE_OBJECT_ParamRoute, nullptr, SPA_PARAM_ROUTE_index,
                                        SPA_POD_Int(&index), SPA_PARAM_ROUTE_device, SPA_POD_Int(&device)) >= 0
                && device == d->routeDevice)
                d->routeIndex = index;
        };
        return e;
    }();
    pw_device_add_listener(d->card, &d->cardListener, &cardEvents, d);
    std::uint32_t ids[] = {SPA_PARAM_Route};
    pw_device_subscribe_params(d->card, ids, 1);
}

void PwAudio::Impl::onStreamState(void *data, pw_stream_state, pw_stream_state state, const char *error)
{
    if (state == PW_STREAM_STATE_ERROR)
        static_cast<Impl *>(data)->fail(QStringLiteral("PipeWire: %1").arg(str(error)));
}

// Link the filter to the chosen input and output, as their ports come and go.
void PwAudio::Impl::updateLinks()
{
    std::set<std::pair<std::uint32_t, std::uint32_t>> wanted;
    const std::uint32_t self = filter ? pw_filter_get_node_id(filter) : SPA_ID_INVALID;
    if (self != SPA_ID_INVALID) {
        const std::vector<std::uint32_t> ins = portsOf(self, true), outs = portsOf(self, false);
        if (const std::uint32_t source = nodeId(input); source != SPA_ID_INVALID && ins.size() == 2) {
            const std::vector<std::uint32_t> from = portsOf(source, false);
            const bool pair = inputChannel < 0 && from.size() >= 2;
            stereoInput = pair;
            if (pair) {
                wanted.insert({from[0], ins[0]});
                wanted.insert({from[1], ins[1]});
            } else if (!from.empty()) {
                wanted.insert({from[std::size_t(std::clamp(inputChannel, 0, int(from.size()) - 1))], ins[0]});
            }
        }
        if (const std::uint32_t target = nodeId(output); target != SPA_ID_INVALID && outs.size() == 2) {
            const std::vector<std::uint32_t> to = portsOf(target, true);
            if (to.size() == 1) {
                wanted.insert({outs[0], to[0]});
                wanted.insert({outs[1], to[0]});
            } else if (to.size() >= 2) {
                wanted.insert({outs[0], to[0]});
                wanted.insert({outs[1], to[1]});
            }
        }
    }
    for (auto it = links.begin(); it != links.end();) {
        if (wanted.contains(it->first)) {
            ++it;
            continue;
        }
        pw_proxy_destroy(it->second.proxy);
        it = links.erase(it);
    }
    for (const auto &pair : wanted) {
        if (links.contains(pair))
            continue;
        pw_properties *props = pw_properties_new(PW_KEY_OBJECT_LINGER, "false", nullptr);
        pw_properties_setf(props, PW_KEY_LINK_OUTPUT_PORT, "%u", pair.first);
        pw_properties_setf(props, PW_KEY_LINK_INPUT_PORT, "%u", pair.second);
        pw_properties_setf(props, PW_KEY_LINK_OUTPUT_NODE, "%u", ports[pair.first].node);
        pw_properties_setf(props, PW_KEY_LINK_INPUT_NODE, "%u", ports[pair.second].node);
        auto *proxy = static_cast<pw_proxy *>(
            pw_core_create_object(core, "link-factory", PW_TYPE_INTERFACE_Link, PW_VERSION_LINK, &props->dict, 0));
        pw_properties_free(props);
        if (proxy)
            links[pair] = {proxy};
    }
}

bool PwAudio::Impl::connect()
{
    pw_init(nullptr, nullptr);
    loop = pw_thread_loop_new("btg-live", nullptr);
    context = pw_context_new(pw_thread_loop_get_loop(loop), nullptr, 0);
    if (!context || pw_thread_loop_start(loop) < 0) {
        error = QStringLiteral("PipeWire could not be initialised.");
        return false;
    }
    Lock lock(loop);
    core = pw_context_connect(context, nullptr, 0);
    if (!core) {
        error = QStringLiteral("No connection to PipeWire: is it running?");
        return false;
    }
    static const pw_core_events coreEvents = [] {
        pw_core_events e{};
        e.version = PW_VERSION_CORE_EVENTS;
        e.done = [](void *data, std::uint32_t id, int seq) {
            auto *d = static_cast<Impl *>(data);
            if (id == PW_ID_CORE && seq == d->syncSeq)
                pw_thread_loop_signal(d->loop, false);
        };
        e.error = [](void *data, std::uint32_t id, int, int res, const char *message) {
            if (id == PW_ID_CORE && res == -EPIPE)
                static_cast<Impl *>(data)->fail(QStringLiteral("The connection to PipeWire was lost (%1).")
                                                    .arg(str(message)));
        };
        e.info = [](void *data, const pw_core_info *info) {
            if (info->props)
                if (const char *r = spa_dict_lookup(info->props, "default.clock.rate"))
                    static_cast<Impl *>(data)->rate = std::max(8000, std::atoi(r));
        };
        return e;
    }();
    pw_core_add_listener(core, &coreListener, &coreEvents, this);
    registry = pw_core_get_registry(core, PW_VERSION_REGISTRY, 0);
    static const pw_registry_events registryEvents = [] {
        pw_registry_events e{};
        e.version = PW_VERSION_REGISTRY_EVENTS;
        e.global = &Impl::onGlobal;
        e.global_remove = &Impl::onGlobalRemove;
        return e;
    }();
    pw_registry_add_listener(registry, &registryListener, &registryEvents, this);
    // Two round trips: the globals, then the default metadata's properties.
    for (int i = 0; i < 2; ++i) {
        syncSeq = pw_core_sync(core, PW_ID_CORE, 0);
        if (pw_thread_loop_timed_wait(loop, 3) != 0)
            break;
    }
    return true;
}

void PwAudio::Impl::startNodes()
{
    const std::string target = output.toStdString();
    auto common = [&](pw_properties *p) {
        pw_properties_set(p, PW_KEY_NODE_GROUP, Group);
        pw_properties_set(p, PW_KEY_NODE_ALWAYS_PROCESS, "true"); // silence counts too: the delay stays constant
        pw_properties_set(p, PW_KEY_APP_NAME, "Live Backing Track");
        return p;
    };
    if (songs) {
        static const pw_stream_events sinkEvents = [] {
            pw_stream_events e{};
            e.version = PW_VERSION_STREAM_EVENTS;
            e.state_changed = [](void *data, pw_stream_state old, pw_stream_state state, const char *error) {
                auto *d = static_cast<Impl *>(data);
                if (state == PW_STREAM_STATE_PAUSED && !d->sinkReady) { // it exists now
                    d->sinkReady = true;
                    d->mirrorVolume();
                }
                onStreamState(data, old, state, error);
            };
            e.param_changed = &Impl::onSinkParam;
            e.process = &Impl::onSink;
            return e;
        }();
        static const pw_stream_events playerEvents = [] {
            pw_stream_events e{};
            e.version = PW_VERSION_STREAM_EVENTS;
            e.state_changed = &Impl::onStreamState;
            e.process = &Impl::onPlayer;
            return e;
        }();
        std::uint8_t buf[1024];
        spa_pod_builder builder = SPA_POD_BUILDER_INIT(buf, sizeof buf);
        spa_audio_info_raw format{};
        format.format = SPA_AUDIO_FORMAT_F32;
        format.rate = SongRate;
        format.channels = 2;
        format.position[0] = SPA_AUDIO_CHANNEL_FL;
        format.position[1] = SPA_AUDIO_CHANNEL_FR;
        const spa_pod *params[1] = {spa_format_audio_raw_build(&builder, SPA_PARAM_EnumFormat, &format)};
        const auto flags = pw_stream_flags(PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS);

        sink = pw_stream_new(core, "Live Backing Track",
                             common(pw_properties_new(PW_KEY_MEDIA_CLASS, "Audio/Sink", PW_KEY_NODE_NAME,
                                                      SinkName.toUtf8().constData(), PW_KEY_NODE_DESCRIPTION,
                                                      "Live Backing Track", PW_KEY_NODE_VIRTUAL, "true",
                                                      PW_KEY_PRIORITY_SESSION, "1", "state.restore-props", "false",
                                                      nullptr)));
        pw_stream_add_listener(sink, &sinkListener, &sinkEvents, this);
        // The songs' output must never follow the default sink (ours: a feedback loop).
        player = pw_stream_new(core, "Live Backing Track",
                               common(pw_properties_new(PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_MEDIA_CATEGORY, "Playback",
                                                        PW_KEY_NODE_NAME, "btg-live-songs", PW_KEY_NODE_DESCRIPTION,
                                                        "Live Backing Track: songs", PW_KEY_TARGET_OBJECT,
                                                        target.c_str(), "node.dont-fallback", "true", "node.linger",
                                                        "true", "state.restore-target", "false", nullptr)));
        pw_stream_add_listener(player, &playerListener, &playerEvents, this);
        int res = pw_stream_connect(sink, PW_DIRECTION_INPUT, PW_ID_ANY, flags, params, 1);
        if (res >= 0)
            res = pw_stream_connect(player, PW_DIRECTION_OUTPUT, PW_ID_ANY,
                                    pw_stream_flags(flags | PW_STREAM_FLAG_AUTOCONNECT), params, 1);
        if (res < 0)
            throw Error(QStringLiteral("PipeWire: %1").arg(str(spa_strerror(res))));
    }

    static const pw_filter_events filterEvents = [] {
        pw_filter_events e{};
        e.version = PW_VERSION_FILTER_EVENTS;
        e.state_changed = [](void *data, pw_filter_state, pw_filter_state state, const char *message) {
            auto *d = static_cast<Impl *>(data);
            if (state == PW_FILTER_STATE_ERROR)
                d->fail(QStringLiteral("PipeWire: %1").arg(str(message)));
            else if (state == PW_FILTER_STATE_PAUSED) // it has its id
                d->updateLinks();
        };
        e.process = &Impl::onFilter;
        return e;
    }();
    pw_properties *p = common(pw_properties_new(PW_KEY_NODE_NAME, "btg-live-input", PW_KEY_NODE_DESCRIPTION,
                                                "Live Backing Track: input", PW_KEY_MEDIA_TYPE, "Audio",
                                                PW_KEY_MEDIA_CATEGORY, "Filter", PW_KEY_MEDIA_ROLE, "DSP", nullptr));
    if (requestedBlock > 0)
        pw_properties_setf(p, PW_KEY_NODE_LATENCY, "%d/%d", requestedBlock, rate);
    filter = pw_filter_new(core, "Live Backing Track: input", p);
    pw_filter_add_listener(filter, &filterListener, &filterEvents, this);
    const char *const names[2][2] = {{"in_1", "in_2"}, {"out_FL", "out_FR"}};
    for (int c = 0; c < 2; ++c) {
        auto port = [&](pw_direction direction, const char *name) {
            return pw_filter_add_port(filter, direction, PW_FILTER_PORT_FLAG_MAP_BUFFERS, 1,
                                      pw_properties_new(PW_KEY_FORMAT_DSP, "32 bit float mono audio",
                                                        PW_KEY_PORT_NAME, name, nullptr),
                                      nullptr, 0);
        };
        inPorts[c] = port(PW_DIRECTION_INPUT, names[0][c]);
        outPorts[c] = port(PW_DIRECTION_OUTPUT, names[1][c]);
    }
    if (const int res = pw_filter_connect(filter, PW_FILTER_FLAG_RT_PROCESS, nullptr, 0); res < 0)
        throw Error(QStringLiteral("PipeWire: %1").arg(str(spa_strerror(res))));
}

void PwAudio::Impl::stopNodes()
{
    for (auto &[pair, link] : links)
        pw_proxy_destroy(link.proxy);
    links.clear();
    if (filter)
        pw_filter_destroy(filter);
    if (player)
        pw_stream_destroy(player);
    if (sink)
        pw_stream_destroy(sink);
    filter = nullptr;
    player = sink = nullptr;
    sinkReady = false;
    sinkShown = {};
    gainNow = levelNow = 0.0f;
    block = 0;
}

// ----- the GUI thread -------------------------------------------------------------------------------

PwAudio::PwAudio() : m_impl(std::make_unique<Impl>(this))
{
    m_impl->connect();
}

PwAudio::~PwAudio()
{
    Impl *d = m_impl.get();
    if (d->core)
        stop();
    if (d->loop)
        pw_thread_loop_stop(d->loop);
    d->dropDevice();
    if (d->metadata)
        pw_proxy_destroy(reinterpret_cast<pw_proxy *>(d->metadata));
    if (d->registry)
        pw_proxy_destroy(reinterpret_cast<pw_proxy *>(d->registry));
    if (d->core)
        pw_core_disconnect(d->core);
    if (d->context)
        pw_context_destroy(d->context);
    if (d->loop)
        pw_thread_loop_destroy(d->loop);
}

QString PwAudio::connectionError() const { return m_impl->error; }

std::vector<AudioDevice> PwAudio::outputs() const
{
    std::vector<AudioDevice> out;
    if (!m_impl->core)
        return out;
    Impl::Lock lock(m_impl->loop);
    for (const auto &[id, n] : m_impl->nodes)
        if (n.mediaClass == QLatin1String("Audio/Sink") && n.name != SinkName)
            out.push_back({n.name, n.description, {}});
    return out;
}

std::vector<AudioDevice> PwAudio::inputs() const
{
    std::vector<AudioDevice> out;
    if (!m_impl->core)
        return out;
    Impl::Lock lock(m_impl->loop);
    for (const auto &[id, n] : m_impl->nodes) {
        if (!n.mediaClass.startsWith(QLatin1String("Audio/Source")) || n.mediaClass.endsWith(QLatin1String("Internal")))
            continue;
        AudioDevice device{n.name, n.description, {}};
        for (std::uint32_t port : m_impl->portsOf(id, false)) {
            const Impl::Port &p = m_impl->ports.at(port);
            device.channels << (p.channel.isEmpty() ? p.name : p.channel);
        }
        out.push_back(std::move(device));
    }
    return out;
}

QString PwAudio::defaultOutput() const
{
    if (!m_impl->core)
        return {};
    Impl::Lock lock(m_impl->loop);
    for (const QString &name : {m_impl->effectiveSink, m_impl->configuredSink})
        if (!name.isEmpty() && name != SinkName && m_impl->nodeId(name) != SPA_ID_INVALID)
            return name;
    QString best;
    int priority = -1;
    for (const auto &[id, n] : m_impl->nodes)
        if (n.mediaClass == QLatin1String("Audio/Sink") && n.name != SinkName && n.priority > priority) {
            best = n.name;
            priority = n.priority;
        }
    return best;
}

int PwAudio::graphRate() const { return m_impl->rate; }

void PwAudio::start(const QString &output, std::shared_ptr<SongPipeline> songs, std::shared_ptr<EffectChain> effects)
{
    stop();
    Impl *d = m_impl.get();
    if (!d->core)
        throw Error(d->error);
    Impl::Lock lock(d->loop);
    if (output == SinkName || d->nodeId(output) == SPA_ID_INVALID)
        throw Error(QStringLiteral("The output device isn't available."));
    d->output = output;
    d->watchDevice();
    d->songs = std::move(songs);
    d->effects = std::move(effects);
    try {
        d->startNodes();
    } catch (...) {
        d->stopNodes();
        throw;
    }
    d->running = true;
    if (d->songs && d->metadata) {
        d->previousConfigured = d->configuredSink == SinkName ? QString() : d->configuredSink;
        const QByteArray value = QJsonDocument(QJsonObject{{QStringLiteral("name"), SinkName}}).toJson(QJsonDocument::Compact);
        pw_metadata_set_property(d->metadata, PW_ID_CORE, "default.configured.audio.sink", "Spa:String:JSON",
                                 value.constData());
    }
}

void PwAudio::stop()
{
    Impl *d = m_impl.get();
    if (!d->running)
        return;
    std::shared_ptr<SongPipeline> songs;
    {
        Impl::Lock lock(d->loop);
        // Give the default back, unless the user has chosen another one meanwhile.
        if (d->songs && d->metadata && d->configuredSink == SinkName) {
            const QString previous = d->previousConfigured.isEmpty() ? d->output : d->previousConfigured;
            const QByteArray value =
                QJsonDocument(QJsonObject{{QStringLiteral("name"), previous}}).toJson(QJsonDocument::Compact);
            pw_metadata_set_property(d->metadata, PW_ID_CORE, "default.configured.audio.sink", "Spa:String:JSON",
                                     value.constData());
        }
        d->stopNodes();
        d->running = false;
        songs.swap(d->songs);
        d->effects.reset();
        // Wait until the server has it all: the program may be about to end.
        d->syncSeq = pw_core_sync(d->core, PW_ID_CORE, 0);
        pw_thread_loop_timed_wait(d->loop, 2);
    }
} // `songs` may end here, outside the lock

bool PwAudio::running() const { return m_impl->running; }

void PwAudio::setOutput(const QString &name)
{
    Impl *d = m_impl.get();
    if (!d->core || d->running)
        return; // while running: start()
    Impl::Lock lock(d->loop);
    d->output = name;
    d->watchDevice();
}

float PwAudio::outputVolume() const
{
    if (!m_impl->core)
        return -1;
    Impl::Lock lock(m_impl->loop);
    return m_impl->device.channels.empty() ? -1.0f : std::cbrt(m_impl->device.level());
}

bool PwAudio::outputMuted() const
{
    if (!m_impl->core)
        return false;
    Impl::Lock lock(m_impl->loop);
    return m_impl->device.mute;
}

void PwAudio::setOutputVolume(float volume)
{
    if (!m_impl->core)
        return;
    Impl::Lock lock(m_impl->loop);
    m_impl->setDeviceVolume(volume * volume * volume, m_impl->device.mute);
    m_impl->mirrorVolume();
}

void PwAudio::setOutputMuted(bool mute)
{
    if (!m_impl->core)
        return;
    Impl::Lock lock(m_impl->loop);
    m_impl->setDeviceVolume(m_impl->device.level(), mute);
    m_impl->mirrorVolume();
}

void PwAudio::setInput(const QString &name, int channel)
{
    Impl *d = m_impl.get();
    if (!d->core)
        return;
    Impl::Lock lock(d->loop);
    d->input = name;
    d->inputChannel = channel;
    d->updateLinks();
}

void PwAudio::setInputGain(float gain) { m_impl->gain = gain; }
void PwAudio::setInputLevel(float gain) { m_impl->level = gain; }

void PwAudio::setBlockFrames(int frames)
{
    Impl *d = m_impl.get();
    d->requestedBlock = frames;
    if (!d->filter)
        return;
    Impl::Lock lock(d->loop);
    const std::string value = frames > 0 ? std::to_string(frames) + "/" + std::to_string(d->rate) : std::string();
    const spa_dict_item item = SPA_DICT_ITEM_INIT(PW_KEY_NODE_LATENCY, frames > 0 ? value.c_str() : nullptr);
    const spa_dict dict = SPA_DICT_INIT(&item, 1);
    pw_filter_update_properties(d->filter, nullptr, &dict);
}

float PwAudio::takeInputPeak() { return m_impl->inPeak.exchange(0.0f); }
float PwAudio::takeOutputPeak() { return m_impl->outPeak.exchange(0.0f); }
int PwAudio::blockFrames() const { return m_impl->block; }
int PwAudio::inputRate() const { return m_impl->blockRate; }
float PwAudio::takeLoad() { return m_impl->load.exchange(0.0f); }

} // namespace btg::live
