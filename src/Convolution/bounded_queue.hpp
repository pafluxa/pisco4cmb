/* Blocking queue of limited size, for any number of producers and consumers. */

#ifndef PISCO_BOUNDEDQUEUEH
#define PISCO_BOUNDEDQUEUEH

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>

template <typename T>
class BoundedQueue
{
    public:
        explicit BoundedQueue(size_t _capacity) : capacity(_capacity), closed(false) {}

        /* waits while the queue is full. Returns false if it was closed. */
        bool push(T item)
        {
            std::unique_lock<std::mutex> lock(mutex);
            notFull.wait(lock, [this] { return closed || items.size() < capacity; });
            if(closed) { return false; }
            items.push_back(item);
            notEmpty.notify_one();
            return true;
        }

        /* waits while the queue is empty. Items left in a closed queue are
         * still delivered. Returns false once it is closed and empty. */
        bool pop(T& item)
        {
            std::unique_lock<std::mutex> lock(mutex);
            notEmpty.wait(lock, [this] { return closed || !items.empty(); });
            if(items.empty()) { return false; }
            item = items.front();
            items.pop_front();
            notFull.notify_one();
            return true;
        }

        void close()
        {
            std::lock_guard<std::mutex> lock(mutex);
            closed = true;
            notFull.notify_all();
            notEmpty.notify_all();
        }

    private:
        const size_t capacity;
        bool closed;
        std::deque<T> items;
        std::mutex mutex;
        std::condition_variable notFull;
        std::condition_variable notEmpty;
};

#endif
