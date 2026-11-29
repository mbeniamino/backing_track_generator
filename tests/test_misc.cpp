// Peaks, time formatting, settings.

#include "peaks.h"
#include "settings.h"
#include "timefmt.h"

#include <QTemporaryDir>
#include <QTest>

using namespace btg;

class TestMisc : public QObject
{
    Q_OBJECT

    const std::vector<Peak> peaks{{-0.1f, 0.1f}, {-0.9f, 0.2f}, {-0.3f, 0.8f}, {0, 0}};

private Q_SLOTS:
    void computePeaksMinMax()
    {
        AudioBuffer a(600, 44100);
        a.samples[20] = a.samples[21] = 0.5f; // frame 10
        a.samples[600] = a.samples[601] = -0.7f; // frame 300
        const auto p = computePeaks(a, 256);
        QCOMPARE(p.size(), std::size_t(3));
        QCOMPARE(p[0].max, 0.5f);
        QCOMPARE(p[1].min, -0.7f);
        QCOMPARE(p[2].min, 0.0f); // last block zero-padded
    }

    void resamplePeaksWidth_data()
    {
        QTest::addColumn<int>("width");
        for (int w : {1, 3, 10, 1000})
            QTest::newRow(qPrintable(QString::number(w))) << w;
    }

    void resamplePeaksWidth()
    {
        QFETCH(int, width);
        const auto cols = resamplePeaks(peaks, width);
        QCOMPARE(int(cols.size()), width);
        if (width == 1)
            QCOMPARE(cols[0], (Peak{-0.9f, 0.8f}));
    }

    void resamplePeaksRange()
    {
        // Second half only: the -0.9 peak is outside it.
        QCOMPARE(resamplePeaks(peaks, 1, 0.5, 1.0)[0], (Peak{-0.3f, 0.8f}));
        // Zoomed in past one peak per column: columns repeat their peak.
        QCOMPARE(resamplePeaks(peaks, 4, 0.25, 0.5), std::vector<Peak>(4, Peak{-0.9f, 0.2f}));
        QVERIFY(resamplePeaks(peaks, 0).empty());
        QCOMPARE(resamplePeaks({}, 3), std::vector<Peak>(3));
    }

    void formatTimeTest()
    {
        QCOMPARE(formatTime(0), QStringLiteral("0:00.0"));
        QCOMPARE(formatTime(65.25), QStringLiteral("1:05.2"));
        QCOMPARE(formatTime(600, false), QStringLiteral("10:00"));
        QCOMPARE(formatTime(-3), QStringLiteral("0:00.0"));
    }

    void settingsDefaultsAndPersistence()
    {
        QTemporaryDir tmp;
        const QString path = tmp.filePath(QStringLiteral("settings.ini"));
        {
            AppSettings s(path);
            QCOMPARE(s.cacheLimit(), std::optional<qint64>(DefaultCacheLimit));
            QVERIFY(!s.countIn());
            s.setCacheLimit(std::nullopt);
            s.setCountIn(true);
        }
        {
            AppSettings s(path);
            QVERIFY(!s.cacheLimit());
            QVERIFY(s.countIn());
            s.setCacheLimit(2 * GB);
        }
        QCOMPARE(AppSettings(path).cacheLimit(), std::optional<qint64>(2 * GB));
    }
};

QTEST_GUILESS_MAIN(TestMisc)
#include "test_misc.moc"
