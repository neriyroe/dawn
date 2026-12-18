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

#ifndef SRC_DAWN_NATIVE_D3D12_MESHPIPELINEWARMUP_H_
#define SRC_DAWN_NATIVE_D3D12_MESHPIPELINEWARMUP_H_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "src/dawn/native/d3d12/d3d12_platform.h"

namespace dawn::native {
class DeviceBase;
}

namespace dawn::native::d3d12 {

// NVIDIA can defer more work until a mesh PSO is rebound. Only a slow repeat bind starts a burst.
class MeshPipelineWarmup {
  public:
    struct Observation {
        uint32_t epoch = 0;
        uint8_t slot = 0;
        uint8_t binds = 0;
        bool retried = false;
    };

    explicit MeshPipelineWarmup(DeviceBase* owner);

    bool TryBind(ID3D12GraphicsCommandList* list,
                 ID3D12PipelineState* state,
                 Observation& observation);
    void OnPresent();
    void RetireExpired();

  private:
    using Clock = std::chrono::steady_clock;
    class Batch;
    class State;

    void Schedule(Clock::time_point now);

    DeviceBase* const mDevice;
    const unsigned mWorkers;
    uint32_t mEpoch = 1;
    uint32_t mLastBurst = 0;
    size_t mStateCount = 0;
    Clock::time_point mDeadline{};
    Clock::time_point mPreferPresentUntil{};
    std::optional<Clock::time_point> mNextBatch;
    std::shared_ptr<State[]> mStates;
    std::vector<std::shared_ptr<Batch>> mBatches;
};

}  // namespace dawn::native::d3d12

#endif  // SRC_DAWN_NATIVE_D3D12_MESHPIPELINEWARMUP_H_
