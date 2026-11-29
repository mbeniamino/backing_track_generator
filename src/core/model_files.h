#pragma once

// The separation model's files: where they are, and downloading / updating
// them from the Hugging Face Hub.
//
// The app keeps its own copy in <cacheDir>/models/<model>/ (`<model>.yaml`,
// the `<signature>.safetensors` it lists, and revision.json). Separation never
// goes online once the model is there: updates only happen on request.
//
// The network functions block (they run their own event loop): call them from
// a thread with an event dispatcher (the main thread or a QThread), not from a
// plain std::thread.

#include "errors.h"
#include "separation.h"

#include <QMap>
#include <QString>
#include <QStringList>
#include <QUrl>

#include <functional>
#include <optional>

namespace btg {

class ModelUpdateError : public Error
{
public:
    using Error::Error;
};

// Hugging Face repository of a Demucs model, e.g. "adefossez/HTDemucs-6s".
QString repoIdFor(const QString &model);

// The Hub: $HF_ENDPOINT (as for huggingface_hub) or https://huggingface.co.
QString hubEndpoint();

// The app's own model folder: <cacheDir>/models/<model>.
QString appModelDir(const QString &model = DefaultModel);

// The first folder holding `<model>.yaml`, in this order: $BTG_MODEL_DIR, the
// app's model folder, an existing Hugging Face download (its "main" snapshot,
// e.g. from the Python app). Empty if none.
QString findModelDir(const QString &model = DefaultModel);

struct InstalledModel
{
    QString dir;
    QString revision; // Hub commit, if known
    qint64 size = 0; // bytes of the files it uses
    bool appOwned = false; // in the app's model folder (else BTG_MODEL_DIR or a Hugging Face download)
};
std::optional<InstalledModel> installedModel(const QString &model = DefaultModel);

struct RemoteFile
{
    QString name;
    qint64 size = 0;
    QString sha256; // LFS files (the weights)
    QString blobId; // git blob SHA-1 (small files)
};

struct RemoteModel
{
    QString revision; // latest commit
    QMap<QString, RemoteFile> files;
};

// One metadata request to the Hub. Throws ModelUpdateError.
RemoteModel fetchRemoteModel(const QString &model = DefaultModel, const CancelFlag *cancel = nullptr);

struct ModelUpdateInfo
{
    QString model, repoId;
    bool downloaded = false; // is any version installed?
    QString localRevision, remoteRevision;
    QStringList changedFiles; // needed files that differ or are missing
    qint64 downloadBytes = 0;
    bool updateAvailable() const { return downloaded && !changedFiles.isEmpty(); }
};

// Compare the installed model with the latest on the Hub: only the files the
// model uses, by content hash (a README change isn't an update). Nothing is
// downloaded. Throws ModelUpdateError.
ModelUpdateInfo checkForUpdate(const QString &model = DefaultModel, const CancelFlag *cancel = nullptr);

// Download the latest version into the app's model folder, verifying every
// file's hash; the folder is replaced only once everything is there. Returns
// the revision. Throws ModelUpdateError, Cancelled.
QString downloadModel(const QString &model = DefaultModel, const ProgressFn &progress = {},
                      const CancelFlag *cancel = nullptr);

// The installed model's folder, downloading it first if there is none.
QString ensureModel(const QString &model = DefaultModel, const ProgressFn &progress = {},
                    const CancelFlag *cancel = nullptr);

// Signatures listed by a bag-of-models yaml file (e.g. "models: ['5c90dfd2']").
QStringList bagModels(const QString &yamlText);

// Git's blob hash of some content (what the Hub reports for small files).
QString gitBlobSha1(const QByteArray &data);

// ----- the beat detection model ------------------------------------------------------------
//
// beat_this' "final0" checkpoint (MIT, JKU Linz), from the official server,
// pinned by its SHA-256. One file: <cacheDir>/models/beat_this/final0.ckpt.

// The download URL ($BTG_BEAT_MODEL_URL overrides it, for tests).
QString beatModelUrl();
QString appBeatModelPath();
// torch hub's copy, as beat_this (the Python app) downloads it.
QString torchHubBeatModelPath();
// The first existing one of: $BTG_BEAT_MODEL, the app's copy, torch hub's. Empty if none.
QString findBeatModel();

// Download `url` to `dest`, checking its size and SHA-256; `dest` is replaced
// only by a complete, verified file. Throws ModelUpdateError, Cancelled.
void downloadVerifiedFile(const QUrl &url, const QString &dest, const QString &sha256, qint64 size,
                          const QString &service, const ProgressFn &progress, const QString &message,
                          const CancelFlag *cancel = nullptr);

// Download the checkpoint into the app's folder. Returns its path.
QString downloadBeatModel(const ProgressFn &progress = {}, const CancelFlag *cancel = nullptr);
// The checkpoint's path, downloading it first if there is none.
QString ensureBeatModel(const ProgressFn &progress = {}, const CancelFlag *cancel = nullptr);

} // namespace btg
