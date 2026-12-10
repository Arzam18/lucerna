#pragma once

#include <thread>

#if defined(__ANDROID__)
#include <cerrno>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <pthread.h>
#include <system_error>
#include <utility>

// Android's default pthread stack can be relatively small for recursive chess
// search. Use an explicit 4 MiB stack for all engine-created worker threads.
// Desktop builds continue to use the standard library's std::thread unchanged.
class EngineThread {
public:
    EngineThread() noexcept = default;

    template <class Fn, class... Args>
    explicit EngineThread(Fn&& fn, Args&&... args) {
        using Task = std::function<void()>;
        // std::thread-like decay-copy/bind semantics, including reference_wrapper.
        std::unique_ptr<Task> task(new Task(std::bind(std::forward<Fn>(fn), std::forward<Args>(args)...)));

        pthread_attr_t attr;
        int rc = pthread_attr_init(&attr);
        if (rc != 0) throw std::system_error(rc, std::generic_category(), "pthread_attr_init");

        constexpr std::size_t kAndroidWorkerStack = 4u * 1024u * 1024u;
        rc = pthread_attr_setstacksize(&attr, kAndroidWorkerStack);
        if (rc == 0) {
            rc = pthread_create(&thread_, &attr, &EngineThread::trampoline, task.get());
        }
        pthread_attr_destroy(&attr);
        if (rc != 0) throw std::system_error(rc, std::generic_category(), "pthread_create");

        task.release();
        joinable_ = true;
    }

    EngineThread(const EngineThread&) = delete;
    EngineThread& operator=(const EngineThread&) = delete;

    EngineThread(EngineThread&& other) noexcept
        : thread_(other.thread_), joinable_(other.joinable_) {
        other.joinable_ = false;
    }

    EngineThread& operator=(EngineThread&& other) noexcept {
        if (this == &other) return *this;
        if (joinable_) std::terminate();
        thread_ = other.thread_;
        joinable_ = other.joinable_;
        other.joinable_ = false;
        return *this;
    }

    ~EngineThread() {
        // Match std::thread: destroying a joinable thread is a programming error.
        if (joinable_) std::terminate();
    }

    bool joinable() const noexcept { return joinable_; }

    void join() {
        if (!joinable_) throw std::system_error(EINVAL, std::generic_category(), "join on non-joinable thread");
        int rc = pthread_join(thread_, nullptr);
        if (rc != 0) throw std::system_error(rc, std::generic_category(), "pthread_join");
        joinable_ = false;
    }

private:
    static void* trampoline(void* raw) noexcept {
        std::unique_ptr<std::function<void()>> task(static_cast<std::function<void()>*>(raw));
        try {
            (*task)();
        } catch (...) {
            std::terminate();
        }
        return nullptr;
    }

    pthread_t thread_{};
    bool joinable_ = false;
};
#else
using EngineThread = std::thread;
#endif
