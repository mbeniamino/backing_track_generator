#include "safetensors.h"

#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <cstring>

namespace btg {

namespace {

std::size_t dtypeSize(const QString &dtype)
{
    static const QMap<QString, std::size_t> sizes{
        {QStringLiteral("F64"), 8}, {QStringLiteral("F32"), 4}, {QStringLiteral("F16"), 2},
        {QStringLiteral("BF16"), 2}, {QStringLiteral("I64"), 8}, {QStringLiteral("I32"), 4},
        {QStringLiteral("I16"), 2}, {QStringLiteral("I8"), 1}, {QStringLiteral("U8"), 1},
        {QStringLiteral("BOOL"), 1},
    };
    return sizes.value(dtype, 0);
}

} // namespace

SafeTensors::SafeTensors(const QString &path) : m_file(path)
{
    const QString name = QFileInfo(path).fileName();
    auto invalid = [&](const QString &why) {
        return ModelError(QStringLiteral("%1 is not a valid model file (%2).").arg(name, why));
    };

    if (!m_file.open(QIODevice::ReadOnly))
        throw ModelError(QStringLiteral("Could not open %1: %2").arg(path, m_file.errorString()));
    const qint64 fileSize = m_file.size();
    if (fileSize < 8)
        throw invalid(QStringLiteral("too short"));
    const uchar *base = m_file.map(0, fileSize);
    if (!base)
        throw ModelError(QStringLiteral("Could not read %1: %2").arg(path, m_file.errorString()));

    std::uint64_t headerLen = 0;
    for (int i = 7; i >= 0; --i)
        headerLen = (headerLen << 8) | base[i];
    if (headerLen > std::uint64_t(fileSize - 8) || headerLen > (100u << 20))
        throw invalid(QStringLiteral("bad header length"));

    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(
        QByteArray::fromRawData(reinterpret_cast<const char *>(base + 8), qsizetype(headerLen)), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject())
        throw invalid(QStringLiteral("bad header"));

    const unsigned char *data = base + 8 + headerLen;
    const std::uint64_t dataSize = std::uint64_t(fileSize) - 8 - headerLen;
    const QJsonObject header = doc.object();
    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == QLatin1String("__metadata__")) {
            const QJsonObject meta = it.value().toObject();
            for (auto m = meta.begin(); m != meta.end(); ++m)
                m_metadata.insert(m.key(), m.value().toString());
            continue;
        }
        const QJsonObject t = it.value().toObject();
        Tensor tensor;
        tensor.dtype = t.value(QLatin1String("dtype")).toString();
        const std::size_t elementSize = dtypeSize(tensor.dtype);
        if (elementSize == 0)
            throw invalid(QStringLiteral("unknown dtype %1").arg(tensor.dtype));
        std::uint64_t elements = 1;
        for (const QJsonValue &d : t.value(QLatin1String("shape")).toArray()) {
            const qint64 n = d.toInteger(-1);
            if (n < 0)
                throw invalid(QStringLiteral("bad shape of %1").arg(it.key()));
            tensor.shape.push_back(n);
            elements *= std::uint64_t(n);
        }
        const QJsonArray offsets = t.value(QLatin1String("data_offsets")).toArray();
        const qint64 begin = offsets.size() == 2 ? offsets[0].toInteger(-1) : -1;
        const qint64 end = offsets.size() == 2 ? offsets[1].toInteger(-1) : -1;
        if (begin < 0 || end < begin || std::uint64_t(end) > dataSize
            || std::uint64_t(end - begin) != elements * elementSize)
            throw invalid(QStringLiteral("bad data offsets of %1").arg(it.key()));
        tensor.data = data + begin;
        tensor.size = std::size_t(end - begin);
        m_tensors.emplace(it.key().toStdString(), std::move(tensor));
    }
}

} // namespace btg
