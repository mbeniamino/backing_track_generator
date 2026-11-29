#pragma once

#include "errors.h"

#include <QFile>
#include <QMap>
#include <QString>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace btg {

class ModelError : public Error
{
public:
    using Error::Error;
};

// A read-only, memory-mapped safetensors file
// (https://huggingface.co/docs/safetensors): an 8-byte little-endian header
// length, a JSON header, then the tensor data.
class SafeTensors
{
public:
    struct Tensor
    {
        QString dtype; // "F16", "F32", ...
        std::vector<std::int64_t> shape;
        const unsigned char *data = nullptr; // valid while the SafeTensors lives
        std::size_t size = 0; // bytes
    };

    // Throws ModelError if the file can't be read or isn't a valid safetensors file.
    explicit SafeTensors(const QString &path);
    SafeTensors(const SafeTensors &) = delete;
    SafeTensors &operator=(const SafeTensors &) = delete;

    const std::map<std::string, Tensor> &tensors() const { return m_tensors; }
    // The "__metadata__" string map.
    const QMap<QString, QString> &metadata() const { return m_metadata; }

private:
    QFile m_file;
    std::map<std::string, Tensor> m_tensors;
    QMap<QString, QString> m_metadata;
};

} // namespace btg
