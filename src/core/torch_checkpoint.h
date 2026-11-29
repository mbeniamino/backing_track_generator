#pragma once

// Reading a PyTorch checkpoint (torch.save's zip format) without PyTorch: the
// zip's stored (uncompressed) entries, and a minimal pickle machine covering
// what torch.save writes for tensors, dicts, lists, numbers and strings. Used
// for the beat_this checkpoint; anything else in the pickle is an error.

#include "errors.h"

#include <QFile>
#include <QString>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace btg {

class CheckpointError : public Error
{
public:
    using Error::Error;
};

class TorchCheckpoint
{
public:
    struct Tensor
    {
        std::vector<std::int64_t> shape;
        std::vector<float> data; // contiguous, row-major (int64 tensors converted)
        std::int64_t numel() const;
    };

    // A pickled value: the subset needed to walk a checkpoint.
    struct Value;
    using ValuePtr = std::shared_ptr<Value>;
    struct Global
    {
        std::string module, name;
    };
    struct Storage
    {
        std::string key, dtype; // dtype: "FloatStorage", "LongStorage", ...
    };
    struct TensorRef
    {
        Storage storage;
        std::int64_t offset = 0;
        std::vector<std::int64_t> shape, stride;
    };
    using List = std::vector<ValuePtr>;
    using Dict = std::vector<std::pair<ValuePtr, ValuePtr>>; // insertion order
    struct Value
    {
        std::variant<std::monostate, bool, std::int64_t, double, std::string, List, Dict, Global, Storage, TensorRef> v;
        bool isTuple = false;
    };

    // Throws CheckpointError if the file can't be read or isn't a checkpoint we understand.
    explicit TorchCheckpoint(const QString &path);
    TorchCheckpoint(const TorchCheckpoint &) = delete;
    TorchCheckpoint &operator=(const TorchCheckpoint &) = delete;

    const ValuePtr &root() const { return m_root; }
    // root[key] (a dict lookup by string key); null if absent.
    static ValuePtr item(const ValuePtr &dict, const std::string &key);
    // The tensors of the dict root[key] (e.g. "state_dict"), by name.
    std::map<std::string, Tensor> tensors(const std::string &key = "state_dict") const;
    Tensor materialize(const TensorRef &ref) const;

private:
    struct Entry
    {
        const uchar *data;
        std::uint64_t size;
    };
    void readZip();
    void unpickle(const Entry &pkl);
    const Entry &entry(const std::string &name) const;

    QFile m_file;
    const uchar *m_base = nullptr;
    qint64 m_size = 0;
    std::string m_prefix; // the archive's top folder, e.g. "final0/"
    std::map<std::string, Entry> m_entries;
    ValuePtr m_root;
};

} // namespace btg
