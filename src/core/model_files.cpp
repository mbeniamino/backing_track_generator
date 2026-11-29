#include "model_files.h"

#include "fsutil.h"
#include "paths.h"

#include <QCryptographicHash>
#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QTimer>
#include <QUrl>

namespace btg {

namespace {

const QString RevisionFile = QStringLiteral("revision.json");
constexpr int TimeoutMs = 60000; // no data for this long: give up

QString hfSnapshotDir(const QString &model)
{
    QString hub = qEnvironmentVariable("HF_HUB_CACHE");
    if (hub.isEmpty()) {
        const QString home = qEnvironmentVariable("HF_HOME");
        hub = home.isEmpty() ? QDir::home().filePath(QStringLiteral(".cache/huggingface/hub"))
                             : QDir(home).filePath(QStringLiteral("hub"));
    }
    const QDir repo(QDir(hub).filePath(QStringLiteral("models--") +
                                       QString(repoIdFor(model)).replace(QLatin1Char('/'), QStringLiteral("--"))));
    QFile ref(repo.filePath(QStringLiteral("refs/main")));
    if (!ref.open(QIODevice::ReadOnly))
        return {};
    return repo.filePath(QStringLiteral("snapshots/") + QString::fromLatin1(ref.readAll()).trimmed());
}

bool hasModel(const QString &dir, const QString &model)
{
    return !dir.isEmpty() && QFileInfo(QDir(dir).filePath(model + QStringLiteral(".yaml"))).isFile();
}

QString readText(const QString &path)
{
    QFile f(path);
    return f.open(QIODevice::ReadOnly) ? QString::fromUtf8(f.readAll()) : QString();
}

// The files the model uses: its yaml and the weights the yaml lists.
QStringList neededFiles(const QString &model, const QString &yamlText)
{
    QStringList out{model + QStringLiteral(".yaml")};
    for (const QString &sig : bagModels(yamlText))
        out << sig + QStringLiteral(".safetensors");
    return out;
}

QString fileSha256(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    QCryptographicHash h(QCryptographicHash::Sha256);
    h.addData(&f);
    return QString::fromLatin1(h.result().toHex());
}

// Whether a local file has the content the Hub reports.
bool sameContent(const QString &path, const RemoteFile &remote)
{
    if (!QFileInfo(path).isFile())
        return false;
    if (!remote.sha256.isEmpty())
        return fileSha256(path) == remote.sha256;
    QFile f(path);
    return f.open(QIODevice::ReadOnly) && gitBlobSha1(f.readAll()) == remote.blobId;
}

QNetworkRequest request(const QUrl &url)
{
    QNetworkRequest req(url);
    req.setHeader(QNetworkRequest::UserAgentHeader, QStringLiteral("backing-track-generator"));
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::NoLessSafeRedirectPolicy);
    return req;
}

// Run `reply` to completion in a local event loop; `onData` receives the body
// as it arrives. Throws on network errors, timeouts, and Cancelled.
void runReply(QNetworkReply *reply, const std::function<void(const QByteArray &)> &onData, const CancelFlag *cancel,
              const QString &service = QStringLiteral("Hugging Face"))
{
    std::unique_ptr<QNetworkReply> owner(reply);
    QEventLoop loop;
    QTimer poll; // cancellation and timeout checks
    poll.setInterval(100);
    int idleMs = 0;
    bool cancelled = false;
    QObject::connect(reply, &QNetworkReply::readyRead, &loop, [&] {
        idleMs = 0;
        onData(reply->readAll());
    });
    QObject::connect(reply, &QNetworkReply::finished, &loop, &QEventLoop::quit);
    QObject::connect(&poll, &QTimer::timeout, &loop, [&] {
        idleMs += poll.interval();
        if ((cancel && *cancel) || idleMs > TimeoutMs) {
            cancelled = cancel && *cancel;
            reply->abort();
        }
    });
    poll.start();
    if (!reply->isFinished())
        loop.exec();
    if (cancelled)
        throw Cancelled();
    onData(reply->readAll());
    if (reply->error() != QNetworkReply::NoError) {
        const QString what = idleMs > TimeoutMs ? QStringLiteral("no answer") : reply->errorString();
        throw ModelUpdateError(QStringLiteral("Could not reach %1 (%2): %3").arg(service, reply->url().host(), what));
    }
}

QByteArray httpGet(QNetworkAccessManager &net, const QUrl &url, const CancelFlag *cancel)
{
    QByteArray body;
    runReply(net.get(request(url)), [&](const QByteArray &d) { body += d; }, cancel);
    return body;
}

QUrl resolveUrl(const QString &model, const QString &revision, const QString &file)
{
    return QUrl(QStringLiteral("%1/%2/resolve/%3/%4").arg(hubEndpoint(), repoIdFor(model), revision, file));
}

} // namespace

QString repoIdFor(const QString &model)
{
    QString name;
    if (model == QLatin1String("htdemucs"))
        name = QStringLiteral("HTDemucs");
    else if (model.startsWith(QLatin1String("htdemucs_")))
        name = QStringLiteral("HTDemucs-") + model.mid(9);
    else
        name = QStringLiteral("Demucs-") + model;
    return QStringLiteral("adefossez/") + name;
}

QString hubEndpoint()
{
    QString e = qEnvironmentVariable("HF_ENDPOINT");
    if (e.isEmpty())
        e = QStringLiteral("https://huggingface.co");
    while (e.endsWith(QLatin1Char('/')))
        e.chop(1);
    return e;
}

QString appModelDir(const QString &model)
{
    return QDir(QDir(paths::cacheDir()).filePath(QStringLiteral("models"))).filePath(model);
}

QString findModelDir(const QString &model)
{
    for (const QString &dir : {qEnvironmentVariable("BTG_MODEL_DIR"), appModelDir(model), hfSnapshotDir(model)})
        if (hasModel(dir, model))
            return dir;
    return {};
}

std::optional<InstalledModel> installedModel(const QString &model)
{
    const QString dir = findModelDir(model);
    if (dir.isEmpty())
        return std::nullopt;
    InstalledModel m;
    m.dir = dir;
    m.appOwned = QFileInfo(dir).absoluteFilePath() == QFileInfo(appModelDir(model)).absoluteFilePath();
    if (m.appOwned) {
        QFile f(QDir(dir).filePath(RevisionFile));
        if (f.open(QIODevice::ReadOnly))
            m.revision = QJsonDocument::fromJson(f.readAll()).object().value(QLatin1String("revision")).toString();
    } else if (QFileInfo(dir).absolutePath().endsWith(QLatin1String("/snapshots"))) {
        m.revision = QFileInfo(dir).fileName(); // a Hugging Face snapshot is named after its commit
    }
    for (const QString &file : neededFiles(model, readText(QDir(dir).filePath(model + QStringLiteral(".yaml")))))
        m.size += QFileInfo(QDir(dir).filePath(file)).size(); // follows symlinks (Hugging Face blobs)
    return m;
}

RemoteModel fetchRemoteModel(const QString &model, const CancelFlag *cancel)
{
    QNetworkAccessManager net;
    const QUrl url(QStringLiteral("%1/api/models/%2?blobs=true").arg(hubEndpoint(), repoIdFor(model)));
    const QJsonDocument doc = QJsonDocument::fromJson(httpGet(net, url, cancel));
    const QJsonObject o = doc.object();
    RemoteModel r;
    r.revision = o.value(QLatin1String("sha")).toString();
    for (const QJsonValue &v : o.value(QLatin1String("siblings")).toArray()) {
        const QJsonObject s = v.toObject();
        RemoteFile f;
        f.name = s.value(QLatin1String("rfilename")).toString();
        f.size = s.value(QLatin1String("size")).toInteger();
        f.blobId = s.value(QLatin1String("blobId")).toString();
        f.sha256 = s.value(QLatin1String("lfs")).toObject().value(QLatin1String("sha256")).toString();
        r.files.insert(f.name, f);
    }
    if (r.revision.isEmpty() || r.files.isEmpty())
        throw ModelUpdateError(QStringLiteral("Unexpected answer from Hugging Face about %1.").arg(repoIdFor(model)));
    return r;
}

ModelUpdateInfo checkForUpdate(const QString &model, const CancelFlag *cancel)
{
    ModelUpdateInfo info;
    info.model = model;
    info.repoId = repoIdFor(model);
    const RemoteModel remote = fetchRemoteModel(model, cancel);
    info.remoteRevision = remote.revision;
    const auto installed = installedModel(model);
    if (!installed)
        return info;
    info.downloaded = true;
    info.localRevision = installed->revision;
    const QDir dir(installed->dir);
    const QString yaml = model + QStringLiteral(".yaml");
    for (const QString &file : neededFiles(model, readText(dir.filePath(yaml)))) {
        const auto it = remote.files.find(file);
        if (it == remote.files.end())
            continue; // the remote bag no longer has this file: the yaml changed too
        if (!sameContent(dir.filePath(file), *it)) {
            info.changedFiles << file;
            info.downloadBytes += it->size;
        }
    }
    if (info.changedFiles.contains(yaml)) {
        // A new bag may list new weights: count those too.
        for (const RemoteFile &f : remote.files)
            if (f.name.endsWith(QLatin1String(".safetensors")) && !info.changedFiles.contains(f.name)
                && !QFileInfo::exists(dir.filePath(f.name)))
                info.downloadBytes += f.size;
    }
    return info;
}

QString downloadModel(const QString &model, const ProgressFn &progress, const CancelFlag *cancel)
{
    auto report = [&](std::optional<double> f, const QString &msg) {
        if (progress)
            progress(f, msg);
    };
    const QString message = QStringLiteral("Downloading the separation model…");
    report(std::nullopt, message);
    const RemoteModel remote = fetchRemoteModel(model, cancel);
    QNetworkAccessManager net;
    fs::StagedDir staged(appModelDir(model));

    // The yaml says which weights the model uses.
    const QString yaml = model + QStringLiteral(".yaml");
    if (!remote.files.contains(yaml))
        throw ModelUpdateError(QStringLiteral("%1 has no %2.").arg(repoIdFor(model), yaml));
    const QByteArray yamlText = httpGet(net, resolveUrl(model, remote.revision, yaml), cancel);
    if (gitBlobSha1(yamlText) != remote.files[yaml].blobId)
        throw ModelUpdateError(QStringLiteral("The downloaded %1 is corrupt.").arg(yaml));
    {
        QFile f(staged.filePath(yaml));
        if (!f.open(QIODevice::WriteOnly) || f.write(yamlText) != yamlText.size())
            throw ModelUpdateError(QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(f.fileName())));
    }

    QStringList weights = neededFiles(model, QString::fromUtf8(yamlText));
    weights.removeFirst();
    qint64 total = 0, done = 0;
    for (const QString &w : weights) {
        if (!remote.files.contains(w))
            throw ModelUpdateError(QStringLiteral("%1 has no %2.").arg(repoIdFor(model), w));
        total += remote.files[w].size;
    }
    for (const QString &w : weights) {
        const RemoteFile &rf = remote.files[w];
        QFile out(staged.filePath(w));
        if (!out.open(QIODevice::WriteOnly))
            throw ModelUpdateError(QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(out.fileName())));
        QCryptographicHash sha(QCryptographicHash::Sha256), sha1(QCryptographicHash::Sha1);
        sha1.addData(QStringLiteral("blob %1").arg(rf.size).toLatin1() + '\0');
        bool writeFailed = false;
        runReply(net.get(request(resolveUrl(model, remote.revision, w))), [&](const QByteArray &d) {
            if (d.isEmpty())
                return;
            writeFailed = writeFailed || out.write(d) != d.size();
            sha.addData(d);
            sha1.addData(d);
            done += d.size();
            report(total > 0 ? std::optional<double>(double(done) / double(total)) : std::nullopt, message);
        }, cancel);
        out.close();
        if (writeFailed)
            throw ModelUpdateError(QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(out.fileName())));
        const bool ok = !rf.sha256.isEmpty() ? QString::fromLatin1(sha.result().toHex()) == rf.sha256
                                             : QString::fromLatin1(sha1.result().toHex()) == rf.blobId;
        if (!ok || out.size() != rf.size)
            throw ModelUpdateError(QStringLiteral("The downloaded %1 is corrupt (or the download was cut short).").arg(w));
    }
    const QJsonObject rev{{QStringLiteral("repo"), repoIdFor(model)}, {QStringLiteral("revision"), remote.revision}};
    fs::writeFileAtomic(staged.filePath(RevisionFile), QJsonDocument(rev).toJson());
    staged.commit();
    report(1.0, message);
    return remote.revision;
}

QString ensureModel(const QString &model, const ProgressFn &progress, const CancelFlag *cancel)
{
    const QString dir = findModelDir(model);
    if (!dir.isEmpty())
        return dir;
    downloadModel(model, progress, cancel);
    return appModelDir(model);
}

QStringList bagModels(const QString &yamlText)
{
    return SeparationModel::bagModels(yamlText);
}

QString gitBlobSha1(const QByteArray &data)
{
    QCryptographicHash h(QCryptographicHash::Sha1);
    h.addData(QByteArray("blob ") + QByteArray::number(data.size()) + '\0');
    h.addData(data);
    return QString::fromLatin1(h.result().toHex());
}

// ----- the beat detection model --------------------------------------------------------

namespace {

const QString BeatModelFile = QStringLiteral("final0.ckpt");
const QString BeatModelSha256 = QStringLiteral("8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331");
constexpr qint64 BeatModelSize = 81058141;

} // namespace

QString beatModelUrl()
{
    const QString env = qEnvironmentVariable("BTG_BEAT_MODEL_URL");
    return env.isEmpty() ? QStringLiteral("https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt") : env;
}

QString appBeatModelPath()
{
    return QDir(paths::cacheDir()).filePath(QStringLiteral("models/beat_this/") + BeatModelFile);
}

QString torchHubBeatModelPath()
{
    QString torch = qEnvironmentVariable("TORCH_HOME");
    if (torch.isEmpty()) {
        const QString xdg = qEnvironmentVariable("XDG_CACHE_HOME");
        torch = QDir(xdg.isEmpty() ? QDir::home().filePath(QStringLiteral(".cache")) : xdg).filePath(QStringLiteral("torch"));
    }
    return QDir(torch).filePath(QStringLiteral("hub/checkpoints/beat_this-final0.ckpt"));
}

QString findBeatModel()
{
    for (const QString &p : {qEnvironmentVariable("BTG_BEAT_MODEL"), appBeatModelPath(), torchHubBeatModelPath()})
        if (!p.isEmpty() && QFileInfo(p).isFile())
            return p;
    return {};
}

void downloadVerifiedFile(const QUrl &url, const QString &dest, const QString &sha256, qint64 size,
                          const QString &service, const ProgressFn &progress, const QString &message,
                          const CancelFlag *cancel)
{
    if (progress)
        progress(std::nullopt, message);
    fs::StagedDir staged(QFileInfo(dest).absolutePath());
    const QString name = QFileInfo(dest).fileName();
    QFile out(staged.filePath(name));
    if (!out.open(QIODevice::WriteOnly))
        throw ModelUpdateError(QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(out.fileName())));
    QNetworkAccessManager net;
    QCryptographicHash sha(QCryptographicHash::Sha256);
    qint64 done = 0;
    bool writeFailed = false;
    runReply(net.get(request(url)), [&](const QByteArray &d) {
        if (d.isEmpty())
            return;
        writeFailed = writeFailed || out.write(d) != d.size();
        sha.addData(d);
        done += d.size();
        if (progress)
            progress(size > 0 ? std::optional<double>(std::min(1.0, double(done) / double(size))) : std::nullopt, message);
    }, cancel, service);
    out.close();
    if (writeFailed)
        throw ModelUpdateError(QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(out.fileName())));
    if (QString::fromLatin1(sha.result().toHex()) != sha256 || done != size)
        throw ModelUpdateError(QStringLiteral("The downloaded %1 is corrupt (or the download was cut short).").arg(name));
    staged.commit();
    if (progress)
        progress(1.0, message);
}

QString downloadBeatModel(const ProgressFn &progress, const CancelFlag *cancel)
{
    const QString dest = appBeatModelPath();
    downloadVerifiedFile(QUrl(beatModelUrl()), dest, BeatModelSha256, BeatModelSize, QStringLiteral("the beat model server"),
                         progress, QStringLiteral("Downloading the beat detection model…"), cancel);
    return dest;
}

QString ensureBeatModel(const ProgressFn &progress, const CancelFlag *cancel)
{
    const QString path = findBeatModel();
    return path.isEmpty() ? downloadBeatModel(progress, cancel) : path;
}

} // namespace btg
