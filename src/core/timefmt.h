#pragma once

#include <QString>

namespace btg {

// Seconds as m:ss.t (tenths) or m:ss.
QString formatTime(double seconds, bool tenths = true);

} // namespace btg
