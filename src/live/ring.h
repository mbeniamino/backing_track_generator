#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <vector>

namespace btg::live {

// A lock-free ring of T for one writing and one reading thread.
template <typename T> class Ring
{
public:
    explicit Ring(std::size_t capacity)
    {
        std::size_t size = 1;
        while (size < capacity)
            size *= 2;
        m_data.resize(size);
    }

    std::size_t capacity() const { return m_data.size(); }
    std::size_t readable() const
    {
        return m_write.load(std::memory_order_acquire) - m_read.load(std::memory_order_acquire);
    }
    std::size_t writable() const { return capacity() - readable(); }

    // All n items, or nothing.
    bool write(const T *in, std::size_t n)
    {
        const std::size_t w = m_write.load(std::memory_order_relaxed);
        if (capacity() - (w - m_read.load(std::memory_order_acquire)) < n)
            return false;
        const std::size_t at = w & (capacity() - 1), first = std::min(n, capacity() - at);
        std::copy_n(in, first, m_data.data() + at);
        std::copy_n(in + first, n - first, m_data.data());
        m_write.store(w + n, std::memory_order_release);
        return true;
    }

    // All n items, or nothing. peek() leaves them in the ring.
    bool peek(T *out, std::size_t n) const
    {
        const std::size_t r = m_read.load(std::memory_order_relaxed);
        if (m_write.load(std::memory_order_acquire) - r < n)
            return false;
        const std::size_t at = r & (capacity() - 1), first = std::min(n, capacity() - at);
        std::copy_n(m_data.data() + at, first, out);
        std::copy_n(m_data.data(), n - first, out + first);
        return true;
    }
    bool read(T *out, std::size_t n)
    {
        if (!peek(out, n))
            return false;
        m_read.store(m_read.load(std::memory_order_relaxed) + n, std::memory_order_release);
        return true;
    }

private:
    std::vector<T> m_data;
    std::atomic<std::size_t> m_write{0}, m_read{0};
};

} // namespace btg::live
