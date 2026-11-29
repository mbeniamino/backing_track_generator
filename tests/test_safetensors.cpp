#include "safetensors.h"
#include "separation.h"

#include <QTemporaryDir>
#include <QTest>

#include <cstring>

using namespace btg;

namespace {

void writeFile(const QString &path, const QByteArray &header, const QByteArray &data)
{
    QFile f(path);
    QVERIFY(f.open(QIODevice::WriteOnly));
    const quint64 n = quint64(header.size());
    for (int i = 0; i < 8; ++i)
        f.putChar(char((n >> (8 * i)) & 0xff));
    f.write(header);
    f.write(data);
}

} // namespace

class TestSafeTensors : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void readsTensorsAndMetadata()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath(QStringLiteral("t.safetensors"));
        const QByteArray header = R"({"__metadata__":{"klass":"x"},)"
                                  R"("a":{"dtype":"F16","shape":[2,1,3],"data_offsets":[0,12]},)"
                                  R"("b":{"dtype":"F32","shape":[1],"data_offsets":[12,16]}})";
        QByteArray data(16, '\0');
        const float one = 1.0f;
        std::memcpy(data.data() + 12, &one, 4);
        writeFile(path, header, data);

        const SafeTensors st(path);
        QCOMPARE(st.metadata().value(QStringLiteral("klass")), QStringLiteral("x"));
        QCOMPARE(st.tensors().size(), std::size_t(2));
        const auto &a = st.tensors().at("a");
        QCOMPARE(a.dtype, QStringLiteral("F16"));
        QCOMPARE(a.shape, (std::vector<std::int64_t>{2, 1, 3}));
        QCOMPARE(a.size, std::size_t(12));
        float b;
        std::memcpy(&b, st.tensors().at("b").data, 4);
        QCOMPARE(b, 1.0f);
    }

    void rejectsBadFiles_data()
    {
        QTest::addColumn<QByteArray>("header");
        QTest::addColumn<int>("dataSize");
        QTest::newRow("not json") << QByteArray("{nope") << 0;
        QTest::newRow("offsets past the end") << QByteArray(R"({"a":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}})") << 4;
        QTest::newRow("size mismatch") << QByteArray(R"({"a":{"dtype":"F16","shape":[3],"data_offsets":[0,8]}})") << 8;
        QTest::newRow("unknown dtype") << QByteArray(R"({"a":{"dtype":"Q4","shape":[1],"data_offsets":[0,1]}})") << 1;
    }

    void rejectsBadFiles()
    {
        QFETCH(QByteArray, header);
        QFETCH(int, dataSize);
        QTemporaryDir dir;
        const QString path = dir.filePath(QStringLiteral("bad.safetensors"));
        writeFile(path, header, QByteArray(dataSize, '\0'));
        QVERIFY_THROWS_EXCEPTION(ModelError, SafeTensors{path});
    }

    void rejectsTruncatedFile()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath(QStringLiteral("short.safetensors"));
        QFile f(path);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("\xff\xff\xff\xff", 4);
        f.close();
        QVERIFY_THROWS_EXCEPTION(ModelError, SafeTensors{path});
        QVERIFY_THROWS_EXCEPTION(ModelError, SafeTensors{dir.filePath(QStringLiteral("missing"))});
    }

    void bagModels()
    {
        QCOMPARE(SeparationModel::bagModels(QStringLiteral("models: ['5c90dfd2']\n")),
                 QStringList{QStringLiteral("5c90dfd2")});
        QCOMPARE(SeparationModel::bagModels(QStringLiteral("models: [\"a\", 'b']\nweights: [[1]]\n")),
                 (QStringList{QStringLiteral("a"), QStringLiteral("b")}));
        QCOMPARE(SeparationModel::bagModels(QStringLiteral("models:\n- a1\n- b2\nsegment: 44\n")),
                 (QStringList{QStringLiteral("a1"), QStringLiteral("b2")}));
        QVERIFY(SeparationModel::bagModels(QStringLiteral("nothing: here")).isEmpty());
    }
};

QTEST_GUILESS_MAIN(TestSafeTensors)
#include "test_safetensors.moc"
