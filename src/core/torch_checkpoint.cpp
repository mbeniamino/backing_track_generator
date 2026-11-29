#include "torch_checkpoint.h"

#include <QFileInfo>

#include <cstring>

namespace btg {

namespace {

std::uint64_t le(const uchar *p, int bytes)
{
    std::uint64_t v = 0;
    for (int i = bytes - 1; i >= 0; --i)
        v = (v << 8) | p[i];
    return v;
}

} // namespace

std::int64_t TorchCheckpoint::Tensor::numel() const
{
    std::int64_t n = 1;
    for (auto d : shape)
        n *= d;
    return n;
}

TorchCheckpoint::TorchCheckpoint(const QString &path) : m_file(path)
{
    if (!m_file.open(QIODevice::ReadOnly))
        throw CheckpointError(QStringLiteral("Could not open %1: %2").arg(path, m_file.errorString()));
    m_size = m_file.size();
    m_base = m_size > 0 ? m_file.map(0, m_size) : nullptr;
    if (!m_base)
        throw CheckpointError(QStringLiteral("Could not read %1").arg(path));
    readZip();
    std::string pkl;
    for (const auto &[name, e] : m_entries)
        if (name.size() >= 8 && name.compare(name.size() - 8, 8, "data.pkl") == 0)
            pkl = name;
    if (pkl.empty())
        throw CheckpointError(QStringLiteral("%1 is not a PyTorch checkpoint.").arg(QFileInfo(path).fileName()));
    m_prefix = pkl.substr(0, pkl.size() - 8);
    unpickle(m_entries.at(pkl));
}

// ----- zip -----------------------------------------------------------------------

void TorchCheckpoint::readZip()
{
    auto bad = [](const char *why) { return CheckpointError(QStringLiteral("Bad checkpoint archive (%1).").arg(QLatin1String(why))); };
    // end of central directory: the last 0x06054b50 record
    qint64 eocd = -1;
    for (qint64 i = m_size - 22; i >= std::max<qint64>(0, m_size - 22 - 65536); --i)
        if (le(m_base + i, 4) == 0x06054b50) {
            eocd = i;
            break;
        }
    if (eocd < 0)
        throw bad("no zip directory");
    std::uint64_t count = le(m_base + eocd + 10, 2);
    std::uint64_t cdOffset = le(m_base + eocd + 16, 4);
    if (count == 0xffff || cdOffset == 0xffffffff) { // zip64
        const qint64 loc = eocd - 20;
        if (loc < 0 || le(m_base + loc, 4) != 0x07064b50)
            throw bad("no zip64 locator");
        const std::uint64_t z64 = le(m_base + loc + 8, 8);
        if (z64 + 56 > std::uint64_t(m_size) || le(m_base + z64, 4) != 0x06064b50)
            throw bad("bad zip64 directory");
        count = le(m_base + z64 + 32, 8);
        cdOffset = le(m_base + z64 + 48, 8);
    }
    std::uint64_t p = cdOffset;
    for (std::uint64_t i = 0; i < count; ++i) {
        if (p + 46 > std::uint64_t(m_size) || le(m_base + p, 4) != 0x02014b50)
            throw bad("bad directory entry");
        const uchar *h = m_base + p;
        const int method = int(le(h + 10, 2));
        std::uint64_t size = le(h + 24, 4); // compressed = uncompressed when stored
        const std::uint64_t nameLen = le(h + 28, 2), extraLen = le(h + 30, 2), commentLen = le(h + 32, 2);
        std::uint64_t local = le(h + 42, 4);
        const std::string name(reinterpret_cast<const char *>(h + 46), nameLen);
        // zip64 extra field: the 0xffffffff values follow, in order
        for (std::uint64_t e = 46 + nameLen; e + 4 <= 46 + nameLen + extraLen;) {
            const std::uint64_t id = le(h + e, 2), len = le(h + e + 2, 2);
            if (id == 0x0001) {
                std::uint64_t q = e + 4;
                if (le(h + 24, 4) == 0xffffffff) { // uncompressed size then compressed size
                    q += 8;
                    size = le(h + q, 8);
                    q += 8;
                } else if (le(h + 20, 4) == 0xffffffff) {
                    q += 8;
                }
                if (le(h + 42, 4) == 0xffffffff)
                    local = le(h + q, 8);
            }
            e += 4 + len;
        }
        if (method != 0)
            throw bad("compressed entries");
        if (local + 30 > std::uint64_t(m_size) || le(m_base + local, 4) != 0x04034b50)
            throw bad("bad local header");
        const std::uint64_t data = local + 30 + le(m_base + local + 26, 2) + le(m_base + local + 28, 2);
        if (data + size > std::uint64_t(m_size))
            throw bad("truncated");
        m_entries[name] = Entry{m_base + data, size};
        p += 46 + nameLen + extraLen + commentLen;
    }
}

const TorchCheckpoint::Entry &TorchCheckpoint::entry(const std::string &name) const
{
    const auto it = m_entries.find(m_prefix + name);
    if (it == m_entries.end())
        throw CheckpointError(QStringLiteral("Checkpoint entry missing: %1").arg(QString::fromStdString(name)));
    return it->second;
}

// ----- pickle --------------------------------------------------------------------------

void TorchCheckpoint::unpickle(const Entry &pkl)
{
    const uchar *p = pkl.data, *end = pkl.data + pkl.size;
    std::vector<ValuePtr> stack;
    std::vector<std::size_t> marks;
    std::map<std::uint64_t, ValuePtr> memo;
    auto bad = [](const QString &why) { return CheckpointError(QStringLiteral("Unsupported checkpoint content (%1).").arg(why)); };
    auto need = [&](std::size_t n) {
        if (std::size_t(end - p) < n)
            throw bad(QStringLiteral("truncated"));
    };
    auto make = [](auto v, bool tuple = false) {
        auto val = std::make_shared<Value>();
        val->v = std::move(v);
        val->isTuple = tuple;
        return val;
    };
    auto pop = [&]() {
        if (stack.empty())
            throw bad(QStringLiteral("stack underflow"));
        ValuePtr v = stack.back();
        stack.pop_back();
        return v;
    };
    auto popMark = [&]() {
        if (marks.empty() || marks.back() > stack.size())
            throw bad(QStringLiteral("mark"));
        const std::size_t m = marks.back();
        marks.pop_back();
        List items(stack.begin() + std::ptrdiff_t(m), stack.end());
        stack.resize(m);
        return items;
    };
    auto asList = [&](const ValuePtr &v) -> List & {
        if (auto *l = std::get_if<List>(&v->v))
            return *l;
        throw bad(QStringLiteral("expected a tuple"));
    };
    auto asInt = [&](const ValuePtr &v) -> std::int64_t {
        if (auto *i = std::get_if<std::int64_t>(&v->v))
            return *i;
        throw bad(QStringLiteral("expected an int"));
    };
    auto readLine = [&]() {
        const uchar *nl = static_cast<const uchar *>(std::memchr(p, '\n', std::size_t(end - p)));
        if (!nl)
            throw bad(QStringLiteral("truncated"));
        std::string s(reinterpret_cast<const char *>(p), std::size_t(nl - p));
        p = nl + 1;
        return s;
    };
    auto setItems = [&](ValuePtr dict, const List &items) {
        auto *d = std::get_if<Dict>(&dict->v);
        if (!d || items.size() % 2)
            throw bad(QStringLiteral("setitems"));
        for (std::size_t i = 0; i < items.size(); i += 2)
            d->emplace_back(items[i], items[i + 1]);
    };

    while (p < end) {
        const uchar op = *p++;
        switch (op) {
        case 0x80: need(1); ++p; break; // PROTO
        case 0x95: need(8); p += 8; break; // FRAME
        case '.': // STOP
            if (stack.size() != 1)
                throw bad(QStringLiteral("stack at stop"));
            m_root = stack.back();
            return;
        case '}': stack.push_back(make(Dict{})); break; // EMPTY_DICT
        case ']': stack.push_back(make(List{})); break; // EMPTY_LIST
        case ')': stack.push_back(make(List{}, true)); break; // EMPTY_TUPLE
        case '(': marks.push_back(stack.size()); break; // MARK
        case 'N': stack.push_back(make(std::monostate{})); break;
        case 0x88: stack.push_back(make(true)); break; // NEWTRUE
        case 0x89: stack.push_back(make(false)); break; // NEWFALSE
        case 'K': need(1); stack.push_back(make(std::int64_t(*p))); p += 1; break; // BININT1
        case 'M': need(2); stack.push_back(make(std::int64_t(le(p, 2)))); p += 2; break; // BININT2
        case 'J': need(4); stack.push_back(make(std::int64_t(std::int32_t(le(p, 4))))); p += 4; break; // BININT
        case 0x8a: { // LONG1
            need(1);
            const int n = *p++;
            need(std::size_t(n));
            std::int64_t v = 0;
            for (int i = n - 1; i >= 0; --i)
                v = (v << 8) | p[i];
            if (n > 0 && n < 8 && (p[n - 1] & 0x80))
                v -= std::int64_t(1) << (8 * n);
            p += n;
            stack.push_back(make(v));
            break;
        }
        case 'G': { // BINFLOAT, big-endian double
            need(8);
            std::uint64_t bits = 0;
            for (int i = 0; i < 8; ++i)
                bits = (bits << 8) | p[i];
            double d;
            std::memcpy(&d, &bits, 8);
            stack.push_back(make(d));
            p += 8;
            break;
        }
        case 'X': case 0x8c: { // BINUNICODE, SHORT_BINUNICODE
            const int lenBytes = op == 'X' ? 4 : 1;
            need(std::size_t(lenBytes));
            const std::size_t n = std::size_t(le(p, lenBytes));
            p += lenBytes;
            need(n);
            stack.push_back(make(std::string(reinterpret_cast<const char *>(p), n)));
            p += n;
            break;
        }
        case 'c': { // GLOBAL module\nname\n
            Global g;
            g.module = readLine();
            g.name = readLine();
            stack.push_back(make(g));
            break;
        }
        case 0x93: { // STACK_GLOBAL
            const ValuePtr name = pop(), module = pop();
            const auto *n = std::get_if<std::string>(&name->v), *m = std::get_if<std::string>(&module->v);
            if (!n || !m)
                throw bad(QStringLiteral("stack global"));
            stack.push_back(make(Global{*m, *n}));
            break;
        }
        case 't': stack.push_back(make(popMark(), true)); break; // TUPLE
        case 0x85: { auto a = pop(); stack.push_back(make(List{a}, true)); break; } // TUPLE1
        case 0x86: { auto b = pop(), a = pop(); stack.push_back(make(List{a, b}, true)); break; } // TUPLE2
        case 0x87: { auto c = pop(), b = pop(), a = pop(); stack.push_back(make(List{a, b, c}, true)); break; } // TUPLE3
        case 'a': { auto v = pop(); asList(stack.back()).push_back(v); break; } // APPEND
        case 'e': { auto items = popMark(); auto &l = asList(stack.back()); l.insert(l.end(), items.begin(), items.end()); break; } // APPENDS
        case 's': { auto v = pop(), k = pop(); setItems(stack.back(), {k, v}); break; } // SETITEM
        case 'u': { auto items = popMark(); setItems(stack.back(), items); break; } // SETITEMS
        case 'q': need(1); memo[*p++] = stack.back(); break; // BINPUT
        case 'r': need(4); memo[le(p, 4)] = stack.back(); p += 4; break; // LONG_BINPUT
        case 0x94: memo[memo.size()] = stack.back(); break; // MEMOIZE
        case 'h': case 'j': { // BINGET, LONG_BINGET
            const int n = op == 'h' ? 1 : 4;
            need(std::size_t(n));
            const auto it = memo.find(le(p, n));
            if (it == memo.end())
                throw bad(QStringLiteral("memo"));
            stack.push_back(it->second);
            p += n;
            break;
        }
        case 'Q': { // BINPERSID: ('storage', type, key, location, numel)
            const ValuePtr pid = pop();
            const List &t = asList(pid);
            const auto *kind = t.size() == 5 ? std::get_if<std::string>(&t[0]->v) : nullptr;
            const auto *type = t.size() == 5 ? std::get_if<Global>(&t[1]->v) : nullptr;
            const auto *key = t.size() == 5 ? std::get_if<std::string>(&t[2]->v) : nullptr;
            if (!kind || *kind != "storage" || !type || !key)
                throw bad(QStringLiteral("persistent id"));
            stack.push_back(make(Storage{*key, type->name}));
            break;
        }
        case 'R': { // REDUCE
            const ValuePtr args = pop(), callable = pop();
            const auto *g = std::get_if<Global>(&callable->v);
            const List &a = asList(args);
            if (g && g->module == "collections" && g->name == "OrderedDict" && a.empty()) {
                stack.push_back(make(Dict{}));
            } else if (g && g->module == "torch._utils" && g->name == "_rebuild_tensor_v2" && a.size() >= 4) {
                TensorRef r;
                const auto *st = std::get_if<Storage>(&a[0]->v);
                if (!st)
                    throw bad(QStringLiteral("tensor storage"));
                r.storage = *st;
                r.offset = asInt(a[1]);
                for (const ValuePtr &d : asList(a[2]))
                    r.shape.push_back(asInt(d));
                for (const ValuePtr &d : asList(a[3]))
                    r.stride.push_back(asInt(d));
                stack.push_back(make(r));
            } else {
                throw bad(QStringLiteral("call to %1.%2").arg(QString::fromStdString(g ? g->module : "?"),
                                                              QString::fromStdString(g ? g->name : "?")));
            }
            break;
        }
        default:
            throw bad(QStringLiteral("pickle opcode 0x%1").arg(op, 2, 16, QLatin1Char('0')));
        }
    }
    throw bad(QStringLiteral("no stop"));
}

// ----- access ------------------------------------------------------------------------------

TorchCheckpoint::ValuePtr TorchCheckpoint::item(const ValuePtr &dict, const std::string &key)
{
    if (!dict)
        return nullptr;
    if (const auto *d = std::get_if<Dict>(&dict->v))
        for (const auto &[k, v] : *d)
            if (const auto *s = std::get_if<std::string>(&k->v); s && *s == key)
                return v;
    return nullptr;
}

TorchCheckpoint::Tensor TorchCheckpoint::materialize(const TensorRef &ref) const
{
    const Entry &e = entry("data/" + ref.storage.key);
    const bool isFloat = ref.storage.dtype == "FloatStorage";
    const bool isLong = ref.storage.dtype == "LongStorage";
    if (!isFloat && !isLong)
        throw CheckpointError(QStringLiteral("Unsupported tensor type %1").arg(QString::fromStdString(ref.storage.dtype)));
    const std::size_t elem = isFloat ? 4 : 8;
    Tensor t;
    t.shape = ref.shape;
    const std::int64_t n = t.numel();
    t.data.resize(std::size_t(n));
    // element offsets of a row-major walk over the shape, through the strides
    std::vector<std::int64_t> index(ref.shape.size(), 0);
    for (std::int64_t i = 0; i < n; ++i) {
        std::int64_t off = ref.offset;
        for (std::size_t d = 0; d < index.size(); ++d)
            off += index[d] * ref.stride[d];
        if (off < 0 || std::uint64_t(off + 1) * elem > e.size)
            throw CheckpointError(QStringLiteral("Tensor data out of range"));
        if (isFloat) {
            float f;
            std::memcpy(&f, e.data + off * 4, 4);
            t.data[std::size_t(i)] = f;
        } else {
            std::int64_t v;
            std::memcpy(&v, e.data + off * 8, 8);
            t.data[std::size_t(i)] = float(v);
        }
        for (std::int64_t d = std::int64_t(index.size()) - 1; d >= 0; --d) {
            if (++index[std::size_t(d)] < ref.shape[std::size_t(d)])
                break;
            index[std::size_t(d)] = 0;
        }
    }
    return t;
}

std::map<std::string, TorchCheckpoint::Tensor> TorchCheckpoint::tensors(const std::string &key) const
{
    const ValuePtr dict = item(m_root, key);
    const auto *d = dict ? std::get_if<Dict>(&dict->v) : nullptr;
    if (!d)
        throw CheckpointError(QStringLiteral("The checkpoint has no %1.").arg(QString::fromStdString(key)));
    std::map<std::string, Tensor> out;
    for (const auto &[k, v] : *d) {
        const auto *name = std::get_if<std::string>(&k->v);
        const auto *ref = std::get_if<TensorRef>(&v->v);
        if (name && ref)
            out.emplace(*name, materialize(*ref));
    }
    return out;
}

} // namespace btg
