#pragma once

#include <QString>

namespace btg {

// The app's name as shown to users, and its application id (reverse DNS: the
// .desktop, icon and AppStream file names, the Wayland app id), from
// BTG_APP_ID in the top-level CMakeLists.txt.
inline const QString AppName = QStringLiteral("Benji's Backing Track Generator");
inline const QString AppId = QStringLiteral(BTG_APP_ID);

} // namespace btg
