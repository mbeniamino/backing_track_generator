#include "timefmt.h"

#include <algorithm>

namespace btg {

QString formatTime(double seconds, bool tenths)
{
    seconds = std::max(seconds, 0.0);
    if (tenths) {
        const long long t = static_cast<long long>(seconds * 10 + 1e-6);
        const long long m = t / 600, rem = t % 600;
        return QStringLiteral("%1:%2.%3").arg(m).arg(rem / 10, 2, 10, QLatin1Char('0')).arg(rem % 10);
    }
    const long long s = static_cast<long long>(seconds + 1e-6);
    return QStringLiteral("%1:%2").arg(s / 60).arg(s % 60, 2, 10, QLatin1Char('0'));
}

} // namespace btg
