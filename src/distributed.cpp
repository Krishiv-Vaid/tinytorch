#include "tinytorch/distributed.h"

#include <algorithm>
#include <cstring>

#include "parallel.h"
#include "tinytorch/autograd.h"
#include "tinytorch/error.h"

#if defined(__unix__) || defined(__APPLE__)
#define TT_POSIX 1
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <thread>
#endif

namespace tt::dist {

namespace {
enum Kind : uint32_t { kJoin = 1, kReduce, kBroadcast, kGather, kBarrier };
struct Header {
    uint32_t magic, kind;
    uint64_t seq, count;
    uint32_t arg, world;
    bool operator==(const Header&) const = default;
};
constexpr uint32_t kMagic = 0x54544431;  // "TTD1"
}  // namespace

#if TT_POSIX

namespace {
#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

int make_socket() {
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    TT_CHECK(fd >= 0, "distributed: socket: ", std::strerror(errno));
    ::fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
    const int on = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
    return fd;
}

sockaddr_un address(const std::string& dir, int rank) {
    const std::string path = dir + "/rank" + std::to_string(rank) + ".sock";
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    TT_CHECK(path.size() < sizeof a.sun_path, "distributed: the path ", path, " is too long for a socket");
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    return a;
}

struct Fd {
    int fd = -1;
    std::string path;
    ~Fd() {
        if (fd >= 0) ::close(fd);
        if (!path.empty()) ::unlink(path.c_str());
    }
};
}  // namespace

ProcessGroup::ProcessGroup(const std::string& dir, int rank, int world, std::chrono::milliseconds timeout)
    : rank_(rank), world_(world), timeout_(timeout) {
    TT_CHECK(world >= 1 && rank >= 0 && rank < world, "distributed: rank ", rank, " of ", world, " is invalid");
    TT_CHECK(timeout.count() > 0, "distributed: the timeout must be positive");
    if (world == 1) return;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const auto left = [&] {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        return int(std::clamp<int64_t>(ms, 0, 1 << 30));
    };
    try {
        Fd listener;
        listener.fd = make_socket();
        const sockaddr_un mine = address(dir, rank), other = address(dir, (rank + 1) % world);
        TT_CHECK(::bind(listener.fd, reinterpret_cast<const sockaddr*>(&mine), sizeof mine) == 0, "distributed: cannot create ", mine.sun_path, ": ",
                 std::strerror(errno));
        listener.path = mine.sun_path;
        TT_CHECK(::listen(listener.fd, 4) == 0, "distributed: listen: ", std::strerror(errno));
        for (;;) {  // the next rank may not have started yet
            next_ = make_socket();
            if (::connect(next_, reinterpret_cast<const sockaddr*>(&other), sizeof other) == 0) break;
            const int e = errno;
            ::close(next_);
            next_ = -1;
            TT_CHECK(e == ENOENT || e == ECONNREFUSED || e == EINTR || e == EAGAIN, "distributed: cannot reach ", other.sun_path, ": ", std::strerror(e));
            TT_CHECK(left() > 0, "distributed: rank ", (rank + 1) % world, " did not join in time");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        pollfd p{listener.fd, POLLIN, 0};
        int n;
        do n = ::poll(&p, 1, left());
        while (n < 0 && errno == EINTR);
        TT_CHECK(n == 1, "distributed: rank ", (rank + world - 1) % world, " did not join in time");
        prev_ = ::accept(listener.fd, nullptr, nullptr);
        TT_CHECK(prev_ >= 0, "distributed: accept: ", std::strerror(errno));
        ::fcntl(prev_, F_SETFD, FD_CLOEXEC);
        for (int fd : {next_, prev_}) ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) | O_NONBLOCK);

        const Header hello{kMagic, kJoin, 0, 0, uint32_t(rank), uint32_t(world)};
        Header got{};
        exchange(&hello, sizeof hello, &got, sizeof got);
        TT_CHECK(got == (Header{kMagic, kJoin, 0, 0, uint32_t((rank + world - 1) % world), uint32_t(world)}),
                 "distributed: the process that joined before rank ", rank, " is not rank ", (rank + world - 1) % world, " of ", world);
        barrier();
    } catch (...) {
        close_all();
        throw;
    }
}

ProcessGroup::~ProcessGroup() { close_all(); }

void ProcessGroup::close_all() {
    for (int* fd : {&next_, &prev_})
        if (*fd >= 0) ::close(*fd), *fd = -1;
}

void ProcessGroup::exchange(const void* out, size_t out_bytes, void* in, size_t in_bytes) {
    const char* o = static_cast<const char*>(out);
    char* i = static_cast<char*>(in);
    try {
        TT_CHECK(next_ >= 0 && prev_ >= 0, "distributed: this process group is closed after an error");
        while (out_bytes > 0 || in_bytes > 0) {
            // poll ignores negative descriptors
            pollfd p[2] = {{out_bytes > 0 ? next_ : -1, POLLOUT, 0}, {in_bytes > 0 ? prev_ : -1, POLLIN, 0}};
            const int n = ::poll(p, 2, int(std::min<int64_t>(timeout_.count(), 1 << 30)));
            if (n < 0 && errno == EINTR) continue;
            TT_CHECK(n >= 0, "distributed: poll: ", std::strerror(errno));
            TT_CHECK(n > 0, "distributed: rank ", rank_, " timed out waiting for its neighbours");
            if (p[1].revents) {
                const ssize_t k = ::recv(prev_, i, in_bytes, 0);
                TT_CHECK(k != 0, "distributed: rank ", (rank_ + world_ - 1) % world_, " has left");
                if (k > 0) i += k, in_bytes -= size_t(k);
                else TT_CHECK(errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR, "distributed: receive: ", std::strerror(errno));
            }
            if (p[0].revents) {
                const ssize_t k = ::send(next_, o, out_bytes, kSendFlags);
                if (k >= 0) o += k, out_bytes -= size_t(k);
                else TT_CHECK(errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR, "distributed: rank ", (rank_ + 1) % world_, " has left (",
                              std::strerror(errno), ")");
            }
        }
    } catch (...) {
        close_all();
        throw;
    }
}

int launch(int world, const std::function<int(int, const std::string&)>& f) {
    TT_CHECK(world >= 1, "launch: world must be positive");
    const char* tmp = std::getenv("TMPDIR");
    std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/ttdistXXXXXX";
    TT_CHECK(::mkdtemp(dir.data()), "launch: cannot create a directory: ", std::strerror(errno));  // mode 0700
    std::fflush(nullptr);  // or the children would print buffered output again
    std::vector<pid_t> children;
    int failed = 0;
    for (int r = 0; r < world; ++r) {
        const pid_t pid = ::fork();
        if (pid == 0) {
            int rc = 1;
            try {
                rc = f(r, dir);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "rank %d: %s\n", r, e.what());
            }
            std::fflush(nullptr);
            ::_exit(rc);
        }
        if (pid < 0) ++failed;  // the ranks already started will time out while joining
        else children.push_back(pid);
    }
    for (pid_t pid : children) {
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        failed += !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    for (int r = 0; r < world; ++r) ::unlink((dir + "/rank" + std::to_string(r) + ".sock").c_str());  // left by a killed rank
    ::rmdir(dir.c_str());
    return failed;
}

#else

ProcessGroup::ProcessGroup(const std::string&, int rank, int world, std::chrono::milliseconds timeout) : rank_(rank), world_(world), timeout_(timeout) {
    TT_CHECK(world == 1 && rank == 0, "distributed: more than one process needs a POSIX system");
}
ProcessGroup::~ProcessGroup() = default;
void ProcessGroup::close_all() {}
void ProcessGroup::exchange(const void*, size_t, void*, size_t) {}
int launch(int, const std::function<int(int, const std::string&)>&) {
    TT_CHECK(false, "launch: needs a POSIX system");
    return 1;
}

#endif

void ProcessGroup::begin(uint32_t kind, uint64_t count, uint32_t arg) {
    const Header mine{kMagic, kind, ++seq_, count, arg, uint32_t(world_)};
    Header theirs{};
    exchange(&mine, sizeof mine, &theirs, sizeof theirs);
    if (theirs == mine) return;
    close_all();
    TT_CHECK(false, "distributed: ranks ", (rank_ + world_ - 1) % world_, " and ", rank_, " called different collectives (kind ", theirs.kind, " with ",
             theirs.count, " elements, and kind ", kind, " with ", count, ")");
}

void ProcessGroup::all_reduce(std::span<float> x) {
    if (world_ == 1) return;
    begin(kReduce, x.size(), 0);
    const size_t n = size_t(world_), r = size_t(rank_);
    const auto at = [&](size_t part) { return x.size() / n * part + std::min(part, x.size() % n); };
    const auto part = [&](size_t k) { return x.subspan(at(k % n), at(k % n + 1) - at(k % n)); };
    scratch_.resize(x.size() / n + 1);
    // Part r + 1 of rank r is complete after n - 1 steps ...
    for (size_t s = 0; s + 1 < n; ++s) {
        const auto out = part(r + n - s), in = part(r + 2 * n - s - 1);
        exchange(out.data(), out.size_bytes(), scratch_.data(), in.size_bytes());
        for (size_t i = 0; i < in.size(); ++i) in[i] += scratch_[i];
        sent_ += int64_t(out.size_bytes());
    }
    // ... and travels once around the ring.
    for (size_t s = 0; s + 1 < n; ++s) {
        const auto out = part(r + 1 + n - s), in = part(r + n - s);
        exchange(out.data(), out.size_bytes(), in.data(), in.size_bytes());
        sent_ += int64_t(out.size_bytes());
    }
}

void ProcessGroup::broadcast(std::span<float> x, int root) {
    TT_CHECK(root >= 0 && root < world_, "broadcast: rank ", root, " does not exist");
    if (world_ == 1) return;
    begin(kBroadcast, x.size(), uint32_t(root));
    // Blocks move down the ring one hop per step, so all links are busy at once.
    const int hop = (rank_ - root + world_) % world_;
    constexpr size_t kBlock = 1 << 16;
    const size_t blocks = (x.size() + kBlock - 1) / kBlock;
    const auto block = [&](size_t step, int h) {
        if (h < 0 || h + 1 > world_ || step < size_t(h) || step - size_t(h) >= blocks) return std::span<float>{};
        return x.subspan((step - size_t(h)) * kBlock, std::min(kBlock, x.size() - (step - size_t(h)) * kBlock));
    };
    for (size_t s = 0; s + 2 < blocks + size_t(world_); ++s) {
        const auto out = hop + 1 < world_ ? block(s, hop) : std::span<float>{}, in = block(s, hop - 1);
        exchange(out.data(), out.size_bytes(), in.data(), in.size_bytes());
        sent_ += int64_t(out.size_bytes());
    }
}

void ProcessGroup::all_gather(std::span<const float> x, std::span<float> out) {
    TT_CHECK(out.size() == x.size() * size_t(world_), "all_gather: the output needs ", x.size() * size_t(world_), " elements, got ", out.size());
    const size_t n = size_t(world_), r = size_t(rank_), m = x.size();
    if (world_ > 1) begin(kGather, m, 0);
    std::copy(x.begin(), x.end(), out.begin() + int64_t(r * m));
    for (size_t s = 0; s + 1 < n; ++s) {
        const auto o = out.subspan((r + n - s) % n * m, m), i = out.subspan((r + 2 * n - s - 1) % n * m, m);
        exchange(o.data(), o.size_bytes(), i.data(), i.size_bytes());
        sent_ += int64_t(o.size_bytes());
    }
}

void ProcessGroup::barrier() {
    if (world_ == 1) return;
    begin(kBarrier, 0, 0);
    // After k more exchanges a rank knows that k + 1 predecessors have arrived.
    for (int s = 0; s + 2 < world_; ++s) {
        char o = 0, i = 0;
        exchange(&o, 1, &i, 1);
    }
}

// ---------------------------------------------------------------- DataParallel

DataParallel::DataParallel(ProcessGroup& group, nn::Module& model) : group_(group), params_(model.parameters()) {
    NoGradGuard ng;
    for (auto& [name, b] : model.named_buffers()) buffers_.push_back(b);
    for (auto& p : params_) {
        TT_CHECK(p.is_contiguous(), "DataParallel: parameters must be contiguous");
        group_.broadcast({p.data(), size_t(p.numel())});
        p.storage()->bump_version();
    }
    sync_buffers();
}

void DataParallel::sync_buffers() {
    NoGradGuard ng;
    for (auto& b : buffers_) {
        TT_CHECK(b.is_contiguous(), "DataParallel: buffers must be contiguous");
        group_.broadcast({b.data(), size_t(b.numel())});
        b.storage()->bump_version();
    }
}

void DataParallel::average_gradients(double weight) {
    TT_CHECK(weight >= 0, "average_gradients: the weight must not be negative");
    if (group_.world() == 1) {
        TT_CHECK(weight > 0, "average_gradients: the weights of all ranks are zero");
        return;  // the mean of one value
    }
    NoGradGuard ng;
    // One message: [weight, has_grad per parameter, gradients].
    size_t n = 1 + params_.size();
    for (auto& p : params_) n += size_t(p.numel());
    flat_.resize(n);
    const float w = float(weight);
    flat_[0] = w;
    size_t at = 1 + params_.size();
    for (size_t k = 0; k < params_.size(); at += size_t(params_[k++].numel())) {
        const Tensor g = params_[k].grad();
        flat_[1 + k] = g.defined() ? 1.0f : 0.0f;
        float* out = flat_.data() + at;
        if (!g.defined()) {
            std::fill(out, out + params_[k].numel(), 0.0f);
            continue;
        }
        const Tensor c = g.contiguous();
        const float* in = c.data();
        detail::parallel_for(0, c.numel(), 1 << 15, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) out[i] = w * in[i];
        });
    }
    group_.all_reduce(flat_);
    TT_CHECK(flat_[0] > 0, "average_gradients: the weights of all ranks are zero");
    at = 1 + params_.size();
    for (size_t k = 0; k < params_.size(); at += size_t(params_[k++].numel())) {
        if (flat_[1 + k] == 0.0f) continue;
        Tensor g = Tensor::empty(params_[k].shape());
        const float* in = flat_.data() + at;
        float* out = g.data();
        const float total = flat_[0];
        detail::parallel_for(0, g.numel(), 1 << 15, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) out[i] = in[i] / total;
        });
        params_[k].set_grad(g);
    }
}

}  // namespace tt::dist
