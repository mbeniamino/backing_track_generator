#pragma once

// A minimal stand-in for the Hugging Face Hub (point HF_ENDPOINT at url()):
// the model API and file downloads (with a redirect, like the real CDN).

#include "model_files.h"

#include <QCryptographicHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QTcpServer>
#include <QTcpSocket>
#include <QUrl>

class FakeHub : public QObject
{
public:
    QString repo = QStringLiteral("adefossez/HTDemucs-6s");
    QString revision = QStringLiteral("1111111111111111111111111111111111111111");
    QMap<QString, QByteArray> files; // name -> content
    QStringList lfs; // files reported with an LFS sha256 (the weights)
    bool fail = false; // answer everything with 500
    bool corrupt = false; // serve different bytes than the hashes say
    bool stall = false; // accept the download, then never send it
    QStringList requests;

    FakeHub()
    {
        connect(&m_server, &QTcpServer::newConnection, this, [this] {
            while (QTcpSocket *s = m_server.nextPendingConnection()) {
                connect(s, &QTcpSocket::readyRead, this, [this, s] { onRead(s); });
                connect(s, &QTcpSocket::disconnected, s, &QObject::deleteLater);
            }
        });
        m_server.listen(QHostAddress::LocalHost);
    }

    QString url() const { return QStringLiteral("http://127.0.0.1:%1").arg(m_server.serverPort()); }

    // A model whose bag lists `sig`, with `weights` as its weights.
    void setModel(const QString &sig, const QByteArray &weights)
    {
        files.clear();
        files[QStringLiteral("htdemucs_6s.yaml")] = QStringLiteral("models: ['%1']\n").arg(sig).toUtf8();
        files[sig + QStringLiteral(".safetensors")] = weights;
        files[QStringLiteral("README.md")] = "# a model\n";
        lfs = {sig + QStringLiteral(".safetensors")};
    }

private:
    void onRead(QTcpSocket *s)
    {
        m_buffers[s] += s->readAll();
        if (!m_buffers[s].contains("\r\n\r\n"))
            return;
        const QByteArray line = m_buffers.take(s).split('\n').first().trimmed();
        const QString path = QString::fromLatin1(line.split(' ').value(1));
        requests << path;
        if (fail)
            return reply(s, 500, "Internal Server Error", "oops");
        const QString api = QStringLiteral("/api/models/%1").arg(repo);
        if (QUrl(path).path() == api)
            return reply(s, 200, "OK", apiJson());
        const QString resolve = QStringLiteral("/%1/resolve/%2/").arg(repo, revision);
        if (path.startsWith(resolve)) // like the real Hub: a redirect to the CDN
            return reply(s, 302, "Found", {}, "Location: " + url().toLatin1() + "/cdn/" + path.mid(resolve.size()).toLatin1() + "\r\n");
        if (path.startsWith(QLatin1String("/cdn/"))) {
            const QString name = path.mid(5);
            if (!files.contains(name))
                return reply(s, 404, "Not Found", "no");
            if (stall)
                return; // never answer
            QByteArray body = files[name];
            if (corrupt && !body.isEmpty())
                body[0] = char(body[0] ^ 0x55);
            return reply(s, 200, "OK", body);
        }
        reply(s, 404, "Not Found", "no");
    }

    QByteArray apiJson() const
    {
        QJsonArray siblings;
        for (auto it = files.begin(); it != files.end(); ++it) {
            QJsonObject o{{QStringLiteral("rfilename"), it.key()},
                          {QStringLiteral("size"), qint64(it.value().size())},
                          {QStringLiteral("blobId"), btg::gitBlobSha1(it.value())}};
            if (lfs.contains(it.key()))
                o.insert(QStringLiteral("lfs"),
                         QJsonObject{{QStringLiteral("sha256"),
                                      QString::fromLatin1(QCryptographicHash::hash(it.value(), QCryptographicHash::Sha256).toHex())},
                                     {QStringLiteral("size"), qint64(it.value().size())}});
            siblings.append(o);
        }
        return QJsonDocument(QJsonObject{{QStringLiteral("sha"), revision}, {QStringLiteral("siblings"), siblings}})
            .toJson(QJsonDocument::Compact);
    }

    void reply(QTcpSocket *s, int code, const char *text, const QByteArray &body, const QByteArray &headers = {})
    {
        s->write("HTTP/1.1 " + QByteArray::number(code) + " " + text + "\r\nContent-Length: " +
                 QByteArray::number(body.size()) + "\r\n" + headers + "Connection: close\r\n\r\n" + body);
        s->disconnectFromHost();
    }

    QTcpServer m_server;
    QMap<QTcpSocket *, QByteArray> m_buffers;
};
