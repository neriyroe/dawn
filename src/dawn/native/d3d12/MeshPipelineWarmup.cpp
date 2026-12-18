// Copyright 2026 The Dawn & Tint Authors
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "src/dawn/native/d3d12/MeshPipelineWarmup.h"

#include <algorithm>
#include <atomic>
#include <thread>

#include "src/dawn/native/AsyncTask.h"
#include "src/dawn/native/Device.h"

namespace dawn::native::d3d12 {
namespace {

constexpr unsigned kMaxWorkers = 8;
constexpr size_t kMaxStates = 256;
static_assert(kMaxStates <= 256, "A single worker must address every slot with a byte.");
constexpr size_t kMinStates = 24;
constexpr std::chrono::milliseconds kObservation{2000};
constexpr std::chrono::microseconds kTrigger{400};
constexpr std::chrono::microseconds kSlowBind{600};
constexpr std::chrono::milliseconds kCooldown{48};
// Driver specializations arrive in waves. A new bind never extends a running burst.
constexpr std::chrono::milliseconds kBurst{6500};
constexpr std::chrono::milliseconds kInterval{5};
constexpr std::chrono::milliseconds kPresentWindow{33};

}  // namespace

// A slow bind ties up only its own slot. Other workers can claim the next available state.
class MeshPipelineWarmup::State {
  public:
    struct BindResult {
        Clock::time_point end;
        bool slow;
    };

    ComPtr<ID3D12PipelineState> pipeline;

    BindResult Bind(ID3D12GraphicsCommandList* list) {
        const auto start = Clock::now();
        list->SetPipelineState(pipeline.Get());
        const auto end = Clock::now();
        if (end - start >= kSlowBind) {
            ObserveSlowBind(start, end);
        }
        return {end, end - start >= kTrigger};
    }

    bool Eligible(Clock::time_point scheduled) const {
        const auto stamp = scheduled.time_since_epoch().count();
        return mClaim.load(std::memory_order_relaxed) < stamp &&
               mNext.load(std::memory_order_relaxed) <= stamp;
    }

    // A worker from an older pass cannot reclaim a slot warmed by a newer one.
    bool Claim(Clock::time_point scheduled) {
        const auto stamp = scheduled.time_since_epoch().count();
        auto previous = mClaim.load(std::memory_order_acquire);
        return previous < stamp && mNext.load(std::memory_order_relaxed) <= stamp &&
               mClaim.compare_exchange_strong(previous, kBusy, std::memory_order_relaxed);
    }

    void Finish(Clock::time_point scheduled) {
        mClaim.store(scheduled.time_since_epoch().count(), std::memory_order_release);
    }

  private:
    // Give every slow state one retry. Overlapping queue and worker binds count once.
    void ObserveSlowBind(Clock::time_point start, Clock::time_point end) {
        auto expected = mNext.load(std::memory_order_relaxed);
        if (start.time_since_epoch().count() < expected) {
            return;
        }
        const auto retry = expected == kUnseen ? end + kCooldown : Clock::time_point::max();
        mNext.compare_exchange_strong(expected, retry.time_since_epoch().count(),
                                      std::memory_order_relaxed);
    }

    static constexpr auto kUnseen = Clock::time_point::min().time_since_epoch().count();
    static constexpr auto kBusy = Clock::time_point::max().time_since_epoch().count();
    std::atomic<Clock::rep> mNext{kUnseen};
    std::atomic<Clock::rep> mClaim{kUnseen};
};

// Each worker owns a command list that is never submitted. Only the states are shared.
class MeshPipelineWarmup::Batch {
  public:
    explicit Batch(const std::shared_ptr<State[]>& states) : mStates(states) {}

    bool Prepare(Clock::time_point scheduled, size_t count) {
        if (!mAvailable.exchange(false, std::memory_order_acquire)) {
            return false;
        }

        // The queue may append more states while the worker traverses this prefix.
        mScheduled = scheduled;
        mEnd = count;
        return true;
    }

    void Run() {
        if (!Open()) {
            return;
        }
        for (size_t i = 0; i < mEnd; ++i) {
            if (mStates[i].Claim(mScheduled)) {
                mStates[i].Bind(mList.Get());
                mStates[i].Finish(mScheduled);
            }
        }
        // A failed allocator or command list retires this batch.
        mAvailable.store(SUCCEEDED(mList->Close()), std::memory_order_release);
    }

  private:
    bool Open() {
        if (mAllocator) {
            return mList && SUCCEEDED(mAllocator->Reset()) &&
                   SUCCEEDED(mList->Reset(mAllocator.Get(), nullptr));
        }

        constexpr auto kType = D3D12_COMMAND_LIST_TYPE_DIRECT;
        ComPtr<ID3D12Device> device;
        return SUCCEEDED(mStates[0].pipeline->GetDevice(IID_PPV_ARGS(&device))) &&
               SUCCEEDED(device->CreateCommandAllocator(kType, IID_PPV_ARGS(&mAllocator))) &&
               SUCCEEDED(device->CreateCommandList(0, kType, mAllocator.Get(), nullptr,
                                                    IID_PPV_ARGS(&mList)));
    }

    std::shared_ptr<State[]> mStates;
    Clock::time_point mScheduled{};
    size_t mEnd = 0;
    std::atomic<bool> mAvailable{true};
    ComPtr<ID3D12CommandAllocator> mAllocator;
    ComPtr<ID3D12GraphicsCommandList> mList;
};

MeshPipelineWarmup::MeshPipelineWarmup(DeviceBase* owner)
    : mDevice(owner),
      mWorkers(std::clamp(std::thread::hardware_concurrency() / 2, 1u, kMaxWorkers)) {}

bool MeshPipelineWarmup::TryBind(ID3D12GraphicsCommandList* list,
                                 ID3D12PipelineState* state,
                                 Observation& observation) {
    if (observation.epoch != mEpoch) {
        // A fresh burst can specialize shared pipelines again. Dormant ones cannot start a burst.
        if (observation.epoch != 0 && !mNextBatch) {
            if (observation.retried || observation.epoch <= mLastBurst) {
                return false;
            }
            observation.retried = true;
        }
        if (mStateCount >= kMaxStates) {
            return false;
        }
        if (mBatches.empty()) {
            mStates = std::make_shared<State[]>(kMaxStates);
            mBatches.reserve(mWorkers);
            for (unsigned i = 0; i < mWorkers; ++i) {
                mBatches.push_back(std::make_shared<Batch>(mStates));
            }
        }
        observation.epoch = mEpoch;
        observation.slot = static_cast<uint8_t>(mStateCount++);
        mStates[observation.slot].pipeline = state;
        if (!mNextBatch) {
            mDeadline = Clock::now() + kObservation;
        }
    }

    const auto [end, slow] = mStates[observation.slot].Bind(list);
    if (observation.binds < 2) {
        ++observation.binds;
    } else if (!mNextBatch && mStateCount >= kMinStates && slow) {
        mDeadline = end + kBurst;
        mNextBatch = end;
    }

    // A new wave can start during recording. Wake workers on the first slow bind in the wave.
    if (mNextBatch && (slow || end >= mPreferPresentUntil)) {
        Schedule(end);
    }
    return true;
}

void MeshPipelineWarmup::Schedule(Clock::time_point now) {
    if (now < *mNextBatch || now >= mDeadline) {
        return;
    }

    mNextBatch = now + kInterval;
    unsigned available = 0;
    for (size_t i = 0; i < mStateCount && available < mWorkers; ++i) {
        if (mStates[i].Eligible(now)) {
            ++available;
        }
    }

    auto* tasks = mDevice->GetAsyncTaskManager();
    for (const auto& batch : mBatches) {
        if (available == 0) {
            break;
        }
        if (batch->Prepare(now, mStateCount)) {
            --available;
            tasks->PostTask<AsyncTask>([batch] { batch->Run(); });
        }
    }
}

// Between frames, workers can get ahead of the next recording pass.
void MeshPipelineWarmup::OnPresent() {
    if (!mNextBatch) {
        return;
    }

    // Fall back to the bind path if presentation stops or moves to another backend.
    const auto now = Clock::now();
    mPreferPresentUntil = now + kPresentWindow;
    Schedule(now);
}

void MeshPipelineWarmup::RetireExpired() {
    if (mStateCount && Clock::now() >= mDeadline) {
        // An in-flight task owns its batch until completion. Observed pipelines stop timing.
        mBatches.clear();
        mStates.reset();
        mStateCount = 0;
        if (mNextBatch) {
            mLastBurst = mEpoch;
            mNextBatch.reset();
            mPreferPresentUntil = {};
        }
        ++mEpoch;
    }
}

}  // namespace dawn::native::d3d12
