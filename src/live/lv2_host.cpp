#include "lv2_host.h"

#include "plugin_window.h"
#include "ring.h"

#include <QMap>
#include <QRegularExpression>
#include <QUrl>

#include <lilv/lilv.h>
#include <lv2/atom/atom.h>
#include <lv2/atom/forge.h>
#include <lv2/atom/util.h>
#include <lv2/buf-size/buf-size.h>
#include <lv2/data-access/data-access.h>
#include <lv2/instance-access/instance-access.h>
#include <lv2/log/log.h>
#include <lv2/options/options.h>
#include <lv2/parameters/parameters.h>
#include <lv2/patch/patch.h>
#include <lv2/port-props/port-props.h>
#include <lv2/resize-port/resize-port.h>
#include <lv2/state/state.h>
#include <lv2/ui/ui.h>
#include <lv2/units/units.h>
#include <lv2/urid/urid.h>
#include <lv2/worker/worker.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <condition_variable>
#include <deque>
#include <optional>
#include <thread>
#include <unordered_map>

namespace btg::live {

namespace {

constexpr const char *IsSideChain = LV2_CORE_PREFIX "isSideChain"; // missing from lv2.h
constexpr std::uint32_t AtomBytes = 1 << 16; // atom port buffers, at least
constexpr std::size_t MessageBytes = 1 << 18; // rings of messages to / from the audio thread

QString text(const LilvNode *n)
{
    return n ? QString::fromUtf8(lilv_node_as_string(n)) : QString();
}

QString takeText(LilvNode *n)
{
    const QString s = text(n);
    lilv_node_free(n);
    return s;
}

// Held during everything plugins do outside the audio callback (loading, their
// workers' jobs, state): many use FFTW, whose planner isn't thread-safe and is
// shared by the whole process. Recursive: restoring a state may run a job.
std::recursive_mutex &pluginMutex()
{
    static std::recursive_mutex m;
    return m;
}

// Plugins' log messages are dropped.
int noLog(LV2_Log_Handle, LV2_URID, const char *, ...)
{
    return 0;
}

class UridMap
{
public:
    UridMap()
    {
        map.handle = this;
        map.map = [](LV2_URID_Map_Handle h, const char *uri) { return static_cast<UridMap *>(h)->id(uri); };
        unmap.handle = this;
        unmap.unmap = [](LV2_URID_Unmap_Handle h, LV2_URID urid) { return static_cast<UridMap *>(h)->uri(urid); };
    }
    LV2_URID id(const char *uri)
    {
        std::lock_guard lock(m_mutex);
        const auto [it, added] = m_ids.try_emplace(uri, LV2_URID(m_uris.size() + 1));
        if (added)
            m_uris.push_back(&it->first); // stable: unordered_map's nodes don't move
        return it->second;
    }
    const char *uri(LV2_URID id)
    {
        std::lock_guard lock(m_mutex);
        return id >= 1 && id <= m_uris.size() ? m_uris[id - 1]->c_str() : nullptr;
    }

    LV2_URID_Map map;
    LV2_URID_Unmap unmap;

private:
    std::mutex m_mutex;
    std::unordered_map<std::string, LV2_URID> m_ids;
    std::vector<const std::string *> m_uris;
};

// Messages with a size in front, through a ring of bytes.
struct MessageHeader
{
    std::uint32_t port, protocol, size;
};

class MessageRing
{
public:
    explicit MessageRing(std::size_t bytes) : m_ring(bytes) {}
    bool write(std::uint32_t port, std::uint32_t protocol, std::uint32_t size, const void *data)
    {
        const MessageHeader h{port, protocol, size};
        if (m_ring.writable() < sizeof h + size)
            return false;
        m_ring.write(reinterpret_cast<const char *>(&h), sizeof h);
        m_ring.write(static_cast<const char *>(data), size);
        return true;
    }
    // The next message, into `body`, if it is complete and fits.
    bool read(MessageHeader &h, char *body, std::size_t capacity)
    {
        if (!m_ring.peek(reinterpret_cast<char *>(&h), sizeof h) || m_ring.readable() < sizeof h + h.size
            || h.size > capacity)
            return false;
        m_ring.read(reinterpret_cast<char *>(&h), sizeof h);
        m_ring.read(body, h.size);
        return true;
    }

private:
    Ring<char> m_ring;
};

} // namespace

// ----- the plugins installed -----------------------------------------------------------

struct Lv2Host::World
{
    LilvWorld *world = lilv_world_new();
    UridMap urids;
    std::vector<EffectInfo> effects;
    std::map<QString, const LilvPlugin *> byUri;

    LilvNode *node(const char *uri)
    {
        auto it = m_nodes.find(uri);
        if (it == m_nodes.end())
            it = m_nodes.emplace(uri, lilv_new_uri(world, uri)).first;
        return it->second;
    }
    ~World()
    {
        for (auto &[uri, n] : m_nodes)
            lilv_node_free(n);
        lilv_world_free(world);
    }

private:
    std::map<std::string, LilvNode *> m_nodes;
};

namespace {

const char *const SupportedFeatures[] = {
    LV2_URID__map, LV2_URID__unmap, LV2_WORKER__schedule, LV2_OPTIONS__options, LV2_BUF_SIZE__boundedBlockLength,
    LV2_STATE__mapPath, LV2_STATE__freePath, LV2_LOG__log, LV2_CORE__inPlaceBroken, LV2_CORE__isLive,
    LV2_CORE__hardRTCapable, LV2_STATE__threadSafeRestore, LV2_STATE__loadDefaultState,
};

bool usable(Lv2Host::World &w, const LilvPlugin *p, EffectInfo &info)
{
    LilvNodes *required = lilv_plugin_get_required_features(p);
    bool ok = true;
    LILV_FOREACH (nodes, i, required) {
        const char *f = lilv_node_as_uri(lilv_nodes_get(required, i));
        ok = ok && std::any_of(std::begin(SupportedFeatures), std::end(SupportedFeatures),
                               [f](const char *s) { return !std::strcmp(s, f); });
    }
    lilv_nodes_free(required);
    if (!ok)
        return false;

    for (std::uint32_t i = 0; i < lilv_plugin_get_num_ports(p); ++i) {
        const LilvPort *port = lilv_plugin_get_port_by_index(p, i);
        const bool in = lilv_port_is_a(p, port, w.node(LV2_CORE__InputPort));
        const bool optional = lilv_port_has_property(p, port, w.node(LV2_CORE__connectionOptional));
        if (lilv_port_is_a(p, port, w.node(LV2_CORE__AudioPort))) {
            const bool side = lilv_port_has_property(p, port, w.node(IsSideChain));
            if (!side)
                ++(in ? info.inputs : info.outputs);
        } else if (!lilv_port_is_a(p, port, w.node(LV2_CORE__ControlPort))
                   && !lilv_port_is_a(p, port, w.node(LV2_ATOM__AtomPort)) && !optional) {
            return false; // CV, old event ports, ...
        }
    }
    return info.inputs >= 1 && info.outputs >= 1;
}

} // namespace

// ----- a loaded plugin --------------------------------------------------------------------

namespace {

class Lv2Effect;

// One instance: a mono plugin on a stereo signal needs two. Each has its
// worker thread, for work the plugin can't do in the audio callback (loading
// files, computing filters).
class Instance
{
public:
    Instance(Lv2Effect &effect, const LilvPlugin *plugin, double rate, const std::vector<LV2_Feature> &features);
    ~Instance();

    LilvInstance *lilv() const { return m_instance; }
    LV2_Handle handle() const { return lilv_instance_get_handle(m_instance); }
    void run(int frames); // audio thread

    // State restoring may schedule work too, from another thread: it is then
    // done directly.
    std::atomic<bool> direct{false};

    std::vector<float> controls; // by port
    std::vector<std::vector<std::uint64_t>> atoms; // by port (8-byte aligned)

private:
    static LV2_Worker_Status schedule(LV2_Worker_Schedule_Handle h, std::uint32_t size, const void *data);
    static LV2_Worker_Status respond(LV2_Worker_Respond_Handle h, std::uint32_t size, const void *data);
    void work();

    LV2_Worker_Schedule m_schedule;
    LilvInstance *m_instance = nullptr;
    const LV2_Worker_Interface *m_worker = nullptr;
    MessageRing m_requests{MessageBytes}, m_responses{MessageBytes};
    std::vector<char> m_responseBuf;
    std::atomic<std::uint32_t> m_pending{0};
    std::atomic<bool> m_stop{false};
    std::thread m_thread;
};

class Lv2Effect : public Effect
{
public:
    Lv2Effect(Lv2Host::World &world, const LilvPlugin *plugin, EffectInfo info, double rate, int blockFrames);
    ~Lv2Effect() override;

    const EffectInfo &info() const override { return m_info; }
    const std::vector<EffectParam> &params() const override { return m_params; }
    float value(int index) const override { return m_values[index].load(std::memory_order_relaxed); }
    void setValue(int index, float value) override { m_values[index].store(value, std::memory_order_relaxed); }
    QString file(const QString &id) const override { return m_files.value(id); }
    void setFile(const QString &id, const QString &path) override;
    int latencyFrames() const override
    {
        return m_latencyPort < 0 ? 0 : int(m_values[m_latencyPort].load(std::memory_order_relaxed));
    }
    QString saveState() override;
    void restoreState(const QString &state) override;
    bool hasWindow() const override { return !m_uiUri.isEmpty() && PluginWindow::available(); }
    void showWindow() override;
    void hideWindow() override;
    bool windowVisible() const override { return m_window != nullptr; }
    void process(float *left, float *right, int frames, bool &stereo) override;

private:
    friend class Instance;
    struct Port
    {
        enum class Type { Control, Audio, Atom, Other } type = Type::Other;
        bool input = false, main = false; // main: the signal (not a side chain)
        std::uint32_t atomBytes = AtomBytes;
        std::string symbol;
    };

    void readPorts();
    void readFileParams();
    void connect(Instance &instance);
    void runInstance(Instance &instance, const float *const in[2], float *const out[2], int frames, bool primary);
    void idleWindow();
    std::vector<const LV2_Feature *> featureList(const std::vector<LV2_Feature> &features) const;
    static const void *getPortValue(const char *symbol, void *self, std::uint32_t *size, std::uint32_t *type);
    static void setPortValue(const char *symbol, void *self, const void *value, std::uint32_t size,
                             std::uint32_t type);

    Lv2Host::World &m_world;
    const LilvPlugin *m_plugin;
    EffectInfo m_info;
    const double m_rate;
    float m_rateOption;
    std::int32_t m_minBlock = 1, m_maxBlock = MaxBlock, m_nominalBlock, m_sequenceBytes = AtomBytes;
    std::vector<LV2_Options_Option> m_options;
    LV2_Log_Log m_log;
    LV2_State_Map_Path m_mapPath;
    LV2_State_Free_Path m_freePath;
    std::vector<LV2_Feature> m_features;

    std::vector<Port> m_ports;
    std::vector<EffectParam> m_params;
    std::vector<std::atomic<float>> m_values; // control ports, by port
    int m_latencyPort = -1, m_enabledPort = -1, m_controlPort = -1;
    QMap<QString, QString> m_files;
    std::vector<std::unique_ptr<Instance>> m_instances;
    std::mutex m_processMutex; // held by process(); tried, not waited for, there
    std::vector<std::vector<float>> m_audio; // buffers of the audio ports
    MessageRing m_toPlugin{MessageBytes}, m_fromPlugin{MessageBytes};
    std::vector<char> m_messageBuf;
    std::atomic<bool> m_windowOpen{false};

    // the plugin's window
    QString m_uiUri, m_uiBinary, m_uiBundle;
    std::unique_ptr<PluginWindow> m_window;
    void *m_uiLibrary = nullptr;
    const LV2UI_Descriptor *m_uiDescriptor = nullptr;
    LV2UI_Handle m_ui = nullptr;
    const LV2UI_Idle_Interface *m_uiIdle = nullptr;
    std::vector<float> m_uiValues; // what the window shows
    std::vector<char> m_uiBuf;

    LV2_URID u(const char *uri) { return m_world.urids.id(uri); }
    LV2_URID m_atomEventTransfer, m_atomSequence, m_atomChunk, m_atomFloat;
};

Instance::Instance(Lv2Effect &effect, const LilvPlugin *plugin, double rate, const std::vector<LV2_Feature> &features)
    : m_responseBuf(MessageBytes)
{
    m_schedule = {this, &Instance::schedule};
    const LV2_Feature scheduleFeature{LV2_WORKER__schedule, &m_schedule};
    std::vector<const LV2_Feature *> list = effect.featureList(features);
    list.insert(list.end() - 1, &scheduleFeature);
    m_instance = lilv_plugin_instantiate(plugin, rate, list.data());
    if (!m_instance)
        throw EffectError(QStringLiteral("%1 could not be loaded.").arg(effect.info().name));
    m_worker = static_cast<const LV2_Worker_Interface *>(
        lilv_instance_get_extension_data(m_instance, LV2_WORKER__interface));
    if (m_worker && !m_worker->work)
        m_worker = nullptr;
    if (m_worker)
        m_thread = std::thread([this] { work(); });
}

Instance::~Instance()
{
    if (m_thread.joinable()) {
        m_stop = true;
        m_pending.fetch_add(1);
        m_pending.notify_one();
        m_thread.join();
    }
    if (m_instance) {
        std::lock_guard lock(pluginMutex());
        lilv_instance_deactivate(m_instance);
        lilv_instance_free(m_instance);
    }
}

LV2_Worker_Status Instance::schedule(LV2_Worker_Schedule_Handle h, std::uint32_t size, const void *data)
{
    auto *self = static_cast<Instance *>(h);
    if (!self->m_worker)
        return LV2_WORKER_ERR_UNKNOWN;
    if (self->direct) { // from restore(), not the audio thread
        std::lock_guard lock(pluginMutex());
        return self->m_worker->work(self->handle(), &Instance::respond, self, size, data);
    }
    if (!self->m_requests.write(0, 0, size, data))
        return LV2_WORKER_ERR_NO_SPACE;
    self->m_pending.fetch_add(1);
    self->m_pending.notify_one();
    return LV2_WORKER_SUCCESS;
}

LV2_Worker_Status Instance::respond(LV2_Worker_Respond_Handle h, std::uint32_t size, const void *data)
{
    return static_cast<Instance *>(h)->m_responses.write(0, 0, size, data) ? LV2_WORKER_SUCCESS
                                                                         : LV2_WORKER_ERR_NO_SPACE;
}

void Instance::work()
{
    std::vector<char> body(MessageBytes);
    std::uint32_t seen = 0;
    while (!m_stop) {
        m_pending.wait(seen);
        seen = m_pending.load();
        MessageHeader h;
        while (!m_stop && m_requests.read(h, body.data(), body.size())) {
            std::lock_guard lock(pluginMutex());
            m_worker->work(handle(), &Instance::respond, this, h.size, body.data());
        }
    }
}

void Instance::run(int frames)
{
    lilv_instance_run(m_instance, std::uint32_t(frames));
    if (!m_worker)
        return;
    MessageHeader h;
    while (m_responses.read(h, m_responseBuf.data(), m_responseBuf.size()))
        if (m_worker->work_response)
            m_worker->work_response(handle(), h.size, m_responseBuf.data());
    if (m_worker->end_run)
        m_worker->end_run(handle());
}

Lv2Effect::Lv2Effect(Lv2Host::World &world, const LilvPlugin *plugin, EffectInfo info, double rate, int blockFrames)
    : m_world(world), m_plugin(plugin), m_info(std::move(info)), m_rate(rate), m_rateOption(float(rate)),
      m_nominalBlock(blockFrames), m_values(lilv_plugin_get_num_ports(plugin)), m_messageBuf(MessageBytes),
      m_uiBuf(MessageBytes)
{
    std::lock_guard pluginLock(pluginMutex());
    m_atomEventTransfer = u(LV2_ATOM__eventTransfer);
    m_atomSequence = u(LV2_ATOM__Sequence);
    m_atomChunk = u(LV2_ATOM__Chunk);
    m_atomFloat = u(LV2_ATOM__Float);
    const LV2_URID intType = u(LV2_ATOM__Int);
    auto option = [&](const char *key, LV2_URID type, const void *value) {
        m_options.push_back({LV2_OPTIONS_INSTANCE, 0, u(key), 4, type, value});
    };
    option(LV2_BUF_SIZE__minBlockLength, intType, &m_minBlock);
    option(LV2_BUF_SIZE__maxBlockLength, intType, &m_maxBlock);
    option(LV2_BUF_SIZE__nominalBlockLength, intType, &m_nominalBlock);
    option(LV2_BUF_SIZE__sequenceSize, intType, &m_sequenceBytes);
    option(LV2_PARAMETERS__sampleRate, m_atomFloat, &m_rateOption);
    m_options.push_back({LV2_OPTIONS_INSTANCE, 0, 0, 0, 0, nullptr});

    m_log = {this, &noLog,
             [](LV2_Log_Handle, LV2_URID, const char *, va_list) { return 0; }};
    // Files are referred to by their absolute paths.
    m_mapPath = {this, [](LV2_State_Map_Path_Handle, const char *p) { return strdup(p); },
                 [](LV2_State_Map_Path_Handle, const char *p) { return strdup(p); }};
    m_freePath = {this, [](LV2_State_Free_Path_Handle, char *p) { free(p); }};
    m_features = {{LV2_URID__map, &world.urids.map},
                  {LV2_URID__unmap, &world.urids.unmap},
                  {LV2_OPTIONS__options, m_options.data()},
                  {LV2_BUF_SIZE__boundedBlockLength, nullptr},
                  {LV2_LOG__log, &m_log},
                  {LV2_STATE__mapPath, &m_mapPath},
                  {LV2_STATE__freePath, &m_freePath}};

    readPorts();
    readFileParams();

    // A mono plugin needs a second instance for stereo signals.
    const int count = m_info.inputs == 1 && m_info.outputs == 1 ? 2 : 1;
    for (int i = 0; i < count; ++i) {
        m_instances.push_back(std::make_unique<Instance>(*this, plugin, rate, m_features));
        connect(*m_instances.back());
    }
    // The plugin's default state (e.g. its default files), if it has one.
    if (LilvState *state = lilv_state_new_from_world(world.world, &world.urids.map, lilv_plugin_get_uri(plugin))) {
        for (auto &instance : m_instances) {
            instance->direct = true;
            lilv_state_restore(state, instance->lilv(), &Lv2Effect::setPortValue, this, 0,
                               featureList(m_features).data());
            instance->direct = false;
        }
        lilv_state_free(state);
    }
    for (auto &instance : m_instances)
        lilv_instance_activate(instance->lilv());

    LilvUIs *uis = lilv_plugin_get_uis(plugin);
    LILV_FOREACH (uis, i, uis) {
        const LilvUI *ui = lilv_uis_get(uis, i);
        if (!lilv_ui_is_a(ui, world.node(LV2_UI__X11UI)))
            continue;
        m_uiUri = text(lilv_ui_get_uri(ui));
        char *binary = lilv_node_get_path(lilv_ui_get_binary_uri(ui), nullptr);
        char *bundle = lilv_node_get_path(lilv_ui_get_bundle_uri(ui), nullptr);
        m_uiBinary = QString::fromUtf8(binary);
        m_uiBundle = QString::fromUtf8(bundle);
        lilv_free(binary);
        lilv_free(bundle);
        break;
    }
    lilv_uis_free(uis);
}

Lv2Effect::~Lv2Effect()
{
    hideWindow();
    // m_uiLibrary stays loaded: toolkits don't always survive being unloaded.
}

std::vector<const LV2_Feature *> Lv2Effect::featureList(const std::vector<LV2_Feature> &features) const
{
    std::vector<const LV2_Feature *> list;
    for (const LV2_Feature &f : features)
        list.push_back(&f);
    list.push_back(nullptr);
    return list;
}

void Lv2Effect::readPorts()
{
    const std::uint32_t count = lilv_plugin_get_num_ports(m_plugin);
    std::vector<float> mins(count), maxs(count), defs(count);
    lilv_plugin_get_port_ranges_float(m_plugin, mins.data(), maxs.data(), defs.data());
    m_ports.resize(count);
    m_audio.resize(count);
    auto has = [&](const LilvPort *p, const char *uri) {
        return lilv_port_has_property(m_plugin, p, m_world.node(uri));
    };
    if (const LilvPort *p = lilv_plugin_get_port_by_designation(m_plugin, m_world.node(LV2_CORE__InputPort),
                                                               m_world.node(LV2_CORE__enabled)))
        m_enabledPort = int(lilv_port_get_index(m_plugin, p));
    if (const LilvPort *p = lilv_plugin_get_port_by_designation(m_plugin, m_world.node(LV2_CORE__InputPort),
                                                               m_world.node(LV2_CORE__control)))
        m_controlPort = int(lilv_port_get_index(m_plugin, p));
    if (lilv_plugin_has_latency(m_plugin))
        m_latencyPort = int(lilv_plugin_get_latency_port_index(m_plugin));

    for (std::uint32_t i = 0; i < count; ++i) {
        const LilvPort *p = lilv_plugin_get_port_by_index(m_plugin, i);
        Port &port = m_ports[i];
        port.symbol = lilv_node_as_string(lilv_port_get_symbol(m_plugin, p));
        port.input = lilv_port_is_a(m_plugin, p, m_world.node(LV2_CORE__InputPort));
        if (lilv_port_is_a(m_plugin, p, m_world.node(LV2_CORE__AudioPort))) {
            port.type = Port::Type::Audio;
            port.main = !has(p, IsSideChain);
            m_audio[i].assign(MaxBlock, 0.0f);
        } else if (lilv_port_is_a(m_plugin, p, m_world.node(LV2_ATOM__AtomPort))) {
            port.type = Port::Type::Atom;
            LilvNode *size = lilv_port_get(m_plugin, p, m_world.node(LV2_RESIZE_PORT__minimumSize));
            if (size && lilv_node_is_int(size))
                port.atomBytes = std::max(AtomBytes, std::uint32_t(lilv_node_as_int(size)));
            lilv_node_free(size);
            if (port.input && m_controlPort < 0)
                m_controlPort = int(i);
        } else if (lilv_port_is_a(m_plugin, p, m_world.node(LV2_CORE__ControlPort))) {
            port.type = Port::Type::Control;
            const bool perRate = has(p, LV2_CORE__sampleRate); // bounds are fractions of the sample rate
            const float scale = perRate ? float(m_rate) : 1.0f;
            EffectParam param;
            param.index = int(i);
            param.min = std::isfinite(mins[i]) ? mins[i] * scale : 0.0f;
            param.max = std::isfinite(maxs[i]) ? maxs[i] * scale : 1.0f;
            param.def = std::isfinite(defs[i]) ? defs[i] * scale : param.min;
            m_values[i] = param.def;
            if (!port.input)
                continue;
            if (int(i) == m_enabledPort) {
                m_values[i] = 1.0f; // bypassing is the chain's
                continue;
            }
            if (has(p, LV2_PORT_PROPS__notOnGUI))
                continue;
            param.name = takeText(lilv_port_get_name(m_plugin, p));
            param.logarithmic = has(p, LV2_PORT_PROPS__logarithmic) && param.min > 0;
            if (LilvScalePoints *points = lilv_port_get_scale_points(m_plugin, p)) {
                LILV_FOREACH (scale_points, s, points) {
                    const LilvScalePoint *sp = lilv_scale_points_get(points, s);
                    param.choices.emplace_back(lilv_node_as_float(lilv_scale_point_get_value(sp)),
                                               text(lilv_scale_point_get_label(sp)));
                }
                lilv_scale_points_free(points);
                std::sort(param.choices.begin(), param.choices.end());
            }
            if (has(p, LV2_CORE__toggled))
                param.kind = EffectParam::Kind::Toggle;
            else if (has(p, LV2_CORE__enumeration) && !param.choices.empty())
                param.kind = EffectParam::Kind::Choice;
            else if (has(p, LV2_CORE__integer))
                param.kind = EffectParam::Kind::Integer;
            if (LilvNode *unit = lilv_port_get(m_plugin, p, m_world.node(LV2_UNITS__unit))) {
                static const std::map<QString, QString> units{
                    {QStringLiteral(LV2_UNITS__db), QStringLiteral("dB")},
                    {QStringLiteral(LV2_UNITS__hz), QStringLiteral("Hz")},
                    {QStringLiteral(LV2_UNITS__khz), QStringLiteral("kHz")},
                    {QStringLiteral(LV2_UNITS__ms), QStringLiteral("ms")},
                    {QStringLiteral(LV2_UNITS__s), QStringLiteral("s")},
                    {QStringLiteral(LV2_UNITS__pc), QStringLiteral("%")},
                };
                if (const auto it = units.find(text(unit)); it != units.end())
                    param.unit = it->second;
                lilv_node_free(unit);
            }
            m_params.push_back(std::move(param));
        }
    }
}

// patch:writable properties holding a path: files to choose.
void Lv2Effect::readFileParams()
{
    if (m_controlPort < 0)
        return;
    LilvNodes *writable = lilv_world_find_nodes(m_world.world, lilv_plugin_get_uri(m_plugin),
                                                m_world.node(LV2_PATCH__writable), nullptr);
    LILV_FOREACH (nodes, i, writable) {
        const LilvNode *property = lilv_nodes_get(writable, i);
        LilvNode *range = lilv_world_get(m_world.world, property,
                                         m_world.node("http://www.w3.org/2000/01/rdf-schema#range"), nullptr);
        if (range && lilv_node_equals(range, m_world.node(LV2_ATOM__Path))) {
            EffectParam param;
            param.kind = EffectParam::Kind::File;
            param.fileId = text(property);
            param.name = takeText(lilv_world_get(m_world.world, property,
                                                 m_world.node("http://www.w3.org/2000/01/rdf-schema#label"), nullptr));
            if (param.name.isEmpty())
                param.name = QStringLiteral("File");
            m_params.push_back(std::move(param));
        }
        lilv_node_free(range);
    }
    lilv_nodes_free(writable);
}

void Lv2Effect::connect(Instance &instance)
{
    instance.controls.resize(m_ports.size());
    instance.atoms.resize(m_ports.size());
    for (std::uint32_t i = 0; i < m_ports.size(); ++i) {
        void *data = nullptr;
        switch (m_ports[i].type) {
        case Port::Type::Control:
            instance.controls[i] = m_values[i];
            data = &instance.controls[i];
            break;
        case Port::Type::Audio:
            data = m_audio[i].data();
            break;
        case Port::Type::Atom: {
            instance.atoms[i].assign(m_ports[i].atomBytes / 8 + 1, 0);
            auto *seq = reinterpret_cast<LV2_Atom_Sequence *>(instance.atoms[i].data());
            lv2_atom_sequence_clear(seq);
            seq->atom.type = m_atomSequence;
            data = seq;
            break;
        }
        case Port::Type::Other:
            break;
        }
        lilv_instance_connect_port(instance.lilv(), i, data);
    }
}

// ----- audio thread -----

void Lv2Effect::process(float *left, float *right, int frames, bool &stereo)
{
    std::unique_lock lock(m_processMutex, std::try_to_lock);
    if (!lock)
        return; // its state is being changed: pass the signal through
    float *io[2] = {left, right};
    const float *const in[2] = {left, right};
    // Messages (from the window, file choices) are given to every instance.
    for (auto &instance : m_instances)
        for (std::size_t i = 0; i < m_ports.size(); ++i)
            if (m_ports[i].type == Port::Type::Atom) {
                auto *seq = reinterpret_cast<LV2_Atom_Sequence *>(instance->atoms[i].data());
                if (m_ports[i].input) {
                    lv2_atom_sequence_clear(seq);
                    seq->atom.type = m_atomSequence;
                } else { // tells the plugin how much room there is
                    seq->atom.type = m_atomChunk;
                    seq->atom.size = m_ports[i].atomBytes - sizeof(LV2_Atom);
                }
            }
    MessageHeader h;
    while (m_toPlugin.read(h, m_messageBuf.data(), m_messageBuf.size())) {
        if (h.port >= m_ports.size() || m_ports[h.port].type != Port::Type::Atom || h.size < sizeof(LV2_Atom))
            continue;
        const auto *atom = reinterpret_cast<const LV2_Atom *>(m_messageBuf.data());
        for (auto &instance : m_instances) {
            auto *seq = reinterpret_cast<LV2_Atom_Sequence *>(instance->atoms[h.port].data());
            const std::uint32_t room = m_ports[h.port].atomBytes - sizeof(LV2_Atom);
            const std::uint32_t at = lv2_atom_pad_size(seq->atom.size);
            const std::uint32_t total = std::uint32_t(sizeof(LV2_Atom_Event)) + atom->size;
            if (at + lv2_atom_pad_size(total) > room)
                continue;
            auto *event = reinterpret_cast<LV2_Atom_Event *>(reinterpret_cast<char *>(&seq->body) + at);
            event->time.frames = 0;
            std::memcpy(&event->body, atom, sizeof(LV2_Atom) + atom->size);
            seq->atom.size = at + lv2_atom_pad_size(total);
        }
    }

    if (m_info.inputs == 1 && m_info.outputs == 1) {
        float *const l[2] = {left, nullptr}, *const r[2] = {right, nullptr};
        const float *const inL[2] = {left, left}, *const inR[2] = {right, right};
        runInstance(*m_instances[0], inL, l, frames, true);
        if (stereo)
            runInstance(*m_instances[1], inR, r, frames, false);
        else
            std::copy_n(left, frames, right);
        return;
    }
    runInstance(*m_instances[0], in, io, frames, true);
    stereo = m_info.outputs > 1;
    if (!stereo)
        std::copy_n(left, frames, right);
}

void Lv2Effect::runInstance(Instance &instance, const float *const in[2], float *const out[2], int frames, bool primary)
{
    int input = 0;
    for (std::size_t i = 0; i < m_ports.size(); ++i) {
        const Port &port = m_ports[i];
        if (port.type == Port::Type::Control && port.input) {
            instance.controls[i] = m_values[i].load(std::memory_order_relaxed);
        } else if (port.type == Port::Type::Audio && port.input) {
            if (port.main && input < 2) {
                if (m_info.inputs == 1 && m_info.outputs > 1) // stereo into a mono input
                    for (int k = 0; k < frames; ++k)
                        m_audio[i][k] = 0.5f * (in[0][k] + in[1][k]);
                else
                    std::copy_n(in[input], frames, m_audio[i].data());
                ++input;
            } else {
                std::fill_n(m_audio[i].data(), frames, 0.0f);
            }
        }
    }
    instance.run(frames);

    int output = 0;
    for (std::size_t i = 0; i < m_ports.size(); ++i) {
        const Port &port = m_ports[i];
        if (port.input)
            continue;
        if (port.type == Port::Type::Audio) {
            if (port.main && output < 2 && out[output]) {
                // Nothing a plugin does may reach the speakers as NaN or infinity.
                const float *x = m_audio[i].data();
                for (int k = 0; k < frames; ++k)
                    out[output][k] = std::isfinite(x[k]) ? x[k] : 0.0f;
                ++output;
            }
        } else if (primary && port.type == Port::Type::Control) {
            m_values[i].store(instance.controls[i], std::memory_order_relaxed);
        } else if (primary && port.type == Port::Type::Atom && m_windowOpen.load(std::memory_order_relaxed)) {
            const auto *seq = reinterpret_cast<const LV2_Atom_Sequence *>(instance.atoms[i].data());
            if (seq->atom.type != m_atomSequence)
                continue;
            LV2_ATOM_SEQUENCE_FOREACH (seq, event)
                m_fromPlugin.write(std::uint32_t(i), m_atomEventTransfer,
                                   std::uint32_t(sizeof(LV2_Atom)) + event->body.size, &event->body);
        }
    }
}

// ----- files and state -----

void Lv2Effect::setFile(const QString &id, const QString &path)
{
    const QByteArray bytes = path.toUtf8();
    std::vector<std::uint64_t> buf((std::size_t(bytes.size()) + 512) / 8);
    LV2_Atom_Forge forge;
    lv2_atom_forge_init(&forge, &m_world.urids.map);
    lv2_atom_forge_set_buffer(&forge, reinterpret_cast<std::uint8_t *>(buf.data()), buf.size() * 8);
    LV2_Atom_Forge_Frame frame;
    lv2_atom_forge_object(&forge, &frame, 0, u(LV2_PATCH__Set));
    lv2_atom_forge_key(&forge, u(LV2_PATCH__property));
    lv2_atom_forge_urid(&forge, u(id.toUtf8().constData()));
    lv2_atom_forge_key(&forge, u(LV2_PATCH__value));
    lv2_atom_forge_path(&forge, bytes.constData(), std::uint32_t(bytes.size()) + 1);
    lv2_atom_forge_pop(&forge, &frame);
    const auto *atom = reinterpret_cast<const LV2_Atom *>(buf.data());
    m_toPlugin.write(std::uint32_t(m_controlPort), m_atomEventTransfer, std::uint32_t(sizeof(LV2_Atom)) + atom->size,
                     atom);
    m_files[id] = path;
}

const void *Lv2Effect::getPortValue(const char *symbol, void *data, std::uint32_t *size, std::uint32_t *type)
{
    auto *self = static_cast<Lv2Effect *>(data);
    for (std::size_t i = 0; i < self->m_ports.size(); ++i)
        if (self->m_ports[i].type == Port::Type::Control && self->m_ports[i].symbol == symbol) {
            thread_local float value;
            value = self->m_values[i].load();
            *size = sizeof value;
            *type = self->m_atomFloat;
            return &value;
        }
    *size = *type = 0;
    return nullptr;
}

void Lv2Effect::setPortValue(const char *symbol, void *data, const void *value, std::uint32_t size, std::uint32_t type)
{
    auto *self = static_cast<Lv2Effect *>(data);
    float v = 0;
    if (type == self->m_atomFloat && size == sizeof(float))
        v = *static_cast<const float *>(value);
    else if (type == self->u(LV2_ATOM__Double) && size == sizeof(double))
        v = float(*static_cast<const double *>(value));
    else if ((type == self->u(LV2_ATOM__Int) || type == self->u(LV2_ATOM__Bool)) && size == sizeof(std::int32_t))
        v = float(*static_cast<const std::int32_t *>(value));
    else
        return;
    for (std::size_t i = 0; i < self->m_ports.size(); ++i)
        if (self->m_ports[i].type == Port::Type::Control && self->m_ports[i].input && int(i) != self->m_enabledPort
            && self->m_ports[i].symbol == symbol)
            self->m_values[i] = v;
}

QString Lv2Effect::saveState()
{
    std::lock_guard pluginLock(pluginMutex());
    auto features = featureList(m_features);
    LilvState *state = lilv_state_new_from_instance(m_plugin, m_instances[0]->lilv(), &m_world.urids.map, nullptr,
                                                    nullptr, nullptr, nullptr, &Lv2Effect::getPortValue, this,
                                                    LV2_STATE_IS_POD, features.data());
    if (!state)
        return {};
    char *s = lilv_state_to_string(m_world.world, &m_world.urids.map, &m_world.urids.unmap, state, "urn:btg:state",
                                   nullptr);
    const QString out = QString::fromUtf8(s);
    lilv_free(s);
    lilv_state_free(state);
    return out;
}

void Lv2Effect::restoreState(const QString &text)
{
    std::lock_guard pluginLock(pluginMutex());
    LilvState *state = lilv_state_new_from_string(m_world.world, &m_world.urids.map, text.toUtf8().constData());
    if (!state)
        throw EffectError(QStringLiteral("The saved settings of %1 can't be read.").arg(m_info.name));
    {
        std::lock_guard lock(m_processMutex); // the signal passes through meanwhile
        auto features = featureList(m_features);
        for (auto &instance : m_instances) {
            instance->direct = true;
            lilv_state_restore(state, instance->lilv(), &Lv2Effect::setPortValue, this, 0, features.data());
            instance->direct = false;
        }
    }
    // The file names, to show them.
    for (const EffectParam &p : m_params)
        if (p.kind == EffectParam::Kind::File) {
            // (lilv has no getter for properties: look the path up in the text)
            const QRegularExpression path(QLatin1Char('<') + QRegularExpression::escape(p.fileId)
                                          + QStringLiteral(R"re(>\s+(?:<(file:[^>]*)>|"((?:[^"\\]|\\.)*)"))re"));
            if (const QRegularExpressionMatch m = path.match(text); m.hasMatch())
                m_files[p.fileId] = m.hasCaptured(1)
                                        ? QUrl::fromEncoded(m.captured(1).toUtf8()).toLocalFile()
                                        : m.captured(2);
        }
    lilv_state_free(state);
}

// ----- the plugin's window -----

void Lv2Effect::showWindow()
{
    if (m_window || !hasWindow())
        return;
    if (!m_uiLibrary) {
        m_uiLibrary = dlopen(m_uiBinary.toLocal8Bit().constData(), RTLD_NOW | RTLD_LOCAL);
        if (!m_uiLibrary)
            throw EffectError(QStringLiteral("The window of %1 can't be opened: %2")
                                  .arg(m_info.name, QString::fromLocal8Bit(dlerror())));
        const auto entry = reinterpret_cast<LV2UI_DescriptorFunction>(dlsym(m_uiLibrary, "lv2ui_descriptor"));
        for (std::uint32_t i = 0; entry; ++i) {
            const LV2UI_Descriptor *d = entry(i);
            if (!d)
                break;
            if (m_uiUri == QString::fromUtf8(d->URI))
                m_uiDescriptor = d;
        }
    }
    if (!m_uiDescriptor)
        throw EffectError(QStringLiteral("%1 has no usable window.").arg(m_info.name));

    m_window = std::make_unique<PluginWindow>(m_info.name);
    if (!m_window->id()) {
        m_window.reset();
        throw EffectError(QStringLiteral("No X server for the window of %1.").arg(m_info.name));
    }
    // Kept as long as the window: some plugins use the features' data later.
    struct Kept : QObject
    {
        LV2UI_Resize resize;
        LV2UI_Port_Map portMap;
        LV2_Extension_Data_Feature dataAccess;
    };
    auto *kept = new Kept;
    kept->setParent(m_window.get());
    kept->resize = {m_window.get(), [](LV2UI_Feature_Handle h, int w, int hgt) {
                            static_cast<PluginWindow *>(h)->resize(w, hgt);
                            return 0;
                        }};
    kept->portMap = {this, [](LV2UI_Feature_Handle h, const char *symbol) -> std::uint32_t {
                               auto *self = static_cast<Lv2Effect *>(h);
                               for (std::size_t i = 0; i < self->m_ports.size(); ++i)
                                   if (self->m_ports[i].symbol == symbol)
                                       return std::uint32_t(i);
                               return LV2UI_INVALID_PORT_INDEX;
                           }};
    kept->dataAccess = {lilv_instance_get_descriptor(m_instances[0]->lilv())->extension_data};
    std::vector<LV2_Feature> features = m_features;
    features.push_back({LV2_UI__parent, reinterpret_cast<void *>(m_window->id())});
    features.push_back({LV2_UI__resize, &kept->resize});
    features.push_back({LV2_UI__portMap, &kept->portMap});
    features.push_back({LV2_UI__idleInterface, nullptr});
    features.push_back({LV2_INSTANCE_ACCESS_URI, m_instances[0]->handle()});
    features.push_back({LV2_DATA_ACCESS_URI, &kept->dataAccess});

    LV2UI_Widget widget = nullptr;
    const auto write = [](LV2UI_Controller c, std::uint32_t port, std::uint32_t size, std::uint32_t protocol,
                          const void *buffer) {
        auto *self = static_cast<Lv2Effect *>(c);
        if (port >= self->m_ports.size())
            return;
        if (protocol == 0 && size == sizeof(float)) {
            self->m_values[port] = *static_cast<const float *>(buffer);
            if (port < self->m_uiValues.size())
                self->m_uiValues[port] = self->m_values[port];
        } else if (protocol == self->m_atomEventTransfer) {
            self->m_toPlugin.write(port, protocol, size, buffer);
        }
    };
    m_ui = m_uiDescriptor->instantiate(m_uiDescriptor, m_info.id.toUtf8().constData(),
                                       m_uiBundle.toUtf8().constData(), write, this, &widget,
                                       featureList(features).data());
    if (!m_ui) {
        m_window.reset();
        throw EffectError(QStringLiteral("The window of %1 couldn't be created.").arg(m_info.name));
    }
    m_uiIdle = m_uiDescriptor->extension_data
                   ? static_cast<const LV2UI_Idle_Interface *>(m_uiDescriptor->extension_data(LV2_UI__idleInterface))
                   : nullptr;
    m_uiValues.assign(m_ports.size(), std::numeric_limits<float>::quiet_NaN()); // send every value
    m_windowOpen = true;
    m_window->setIdle([this] { idleWindow(); });
    QObject::connect(m_window.get(), &PluginWindow::closeRequested, m_window.get(), [this] { hideWindow(); },
                     Qt::QueuedConnection);
    m_window->show();
}

void Lv2Effect::idleWindow()
{
    if (!m_ui)
        return;
    if (m_uiDescriptor->port_event) {
        for (std::size_t i = 0; i < m_ports.size(); ++i) {
            if (m_ports[i].type != Port::Type::Control)
                continue;
            const float v = m_values[i];
            if (v != m_uiValues[i]) { // also true for NaN: the first time
                m_uiValues[i] = v;
                m_uiDescriptor->port_event(m_ui, std::uint32_t(i), sizeof v, 0, &v);
            }
        }
        MessageHeader h;
        while (m_fromPlugin.read(h, m_uiBuf.data(), m_uiBuf.size()))
            m_uiDescriptor->port_event(m_ui, h.port, h.size, h.protocol, m_uiBuf.data());
    }
    if (m_uiIdle && m_uiIdle->idle(m_ui))
        QMetaObject::invokeMethod(m_window.get(), [this] { hideWindow(); }, Qt::QueuedConnection);
}

void Lv2Effect::hideWindow()
{
    m_windowOpen = false;
    if (m_ui)
        m_uiDescriptor->cleanup(m_ui);
    m_ui = nullptr;
    m_uiIdle = nullptr;
    if (m_window) {
        m_window->setIdle({});
        m_window.release()->deleteLater(); // possibly called from one of its signals
    }
}

} // namespace

// ----- Lv2Host -----------------------------------------------------------------------------

Lv2Host::Lv2Host() : m_world(std::make_unique<World>())
{
    lilv_world_load_all(m_world->world);
    const LilvPlugins *plugins = lilv_world_get_all_plugins(m_world->world);
    LILV_FOREACH (plugins, i, plugins) {
        const LilvPlugin *p = lilv_plugins_get(plugins, i);
        EffectInfo info;
        info.format = QStringLiteral("LV2");
        if (!usable(*m_world, p, info))
            continue;
        info.id = text(lilv_plugin_get_uri(p));
        info.name = takeText(lilv_plugin_get_name(p));
        info.maker = takeText(lilv_plugin_get_author_name(p));
        info.category = text(lilv_plugin_class_get_label(lilv_plugin_get_class(p)));
        m_world->byUri[info.id] = p;
        m_world->effects.push_back(std::move(info));
    }
    std::sort(m_world->effects.begin(), m_world->effects.end(), [](const EffectInfo &a, const EffectInfo &b) {
        return a.name.compare(b.name, Qt::CaseInsensitive) < 0;
    });
}

Lv2Host::~Lv2Host() = default;

const std::vector<EffectInfo> &Lv2Host::effects() const
{
    return m_world->effects;
}

EffectPtr Lv2Host::load(const QString &uri, double sampleRate, int blockFrames)
{
    const auto it = m_world->byUri.find(uri);
    if (it == m_world->byUri.end())
        throw EffectError(QStringLiteral("The plugin %1 isn't installed.").arg(uri));
    const auto info = std::find_if(m_world->effects.begin(), m_world->effects.end(),
                                   [&](const EffectInfo &e) { return e.id == uri; });
    return std::make_shared<Lv2Effect>(*m_world, it->second, *info, sampleRate, blockFrames);
}

} // namespace btg::live
