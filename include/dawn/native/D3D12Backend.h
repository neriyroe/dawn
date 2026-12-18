// Copyright 2018 The Dawn & Tint Authors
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

#ifndef INCLUDE_DAWN_NATIVE_D3D12BACKEND_H_
#define INCLUDE_DAWN_NATIVE_D3D12BACKEND_H_

// d3d12.h must be included first, before other d3d headers that may include it, to ensure
// we pick up the one from the Agility SDK when enabled.
#if defined(DAWN_USE_AGILITY_SDK)
// clang-format off
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmicrosoft-enum-value"
#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wnon-virtual-dtor"
#endif
#include "third_party/agility-sdk/src/build/native/include/d3d12.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#else  // defined(DAWN_USE_AGILITY_SDK)
#include <d3d12.h>
#endif  // defined(DAWN_USE_AGILITY_SDK)
// clang-format on

#include <d3d11on12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include "dawn/native/D3DBackend.h"

struct ID3D12Device;
struct ID3D12Resource;

namespace dawn::native::d3d12 {

class Device;

enum MemorySegment {
    Local,
    NonLocal,
};

DAWN_NATIVE_EXPORT Microsoft::WRL::ComPtr<ID3D12Device> GetD3D12Device(WGPUDevice device);

// Native passes append to the renderer's pending list and use its texture state and residency tracking.
DAWN_NATIVE_EXPORT ID3D12GraphicsCommandList* GetPendingD3D12CommandList(WGPUDevice device);
DAWN_NATIVE_EXPORT ID3D12Resource* GetD3D12Resource(WGPUTexture texture);
// Keeps native readers outside Dawn's submission serial resident until the texture is destroyed.
DAWN_NATIVE_EXPORT bool KeepTextureResident(WGPUTexture texture);

#define DAWN_D3D12_HAS_UPLOAD_IMPORT 2
// Imports a dedicated, fully committed VirtualAlloc region as a copy source. On success
// the caller relinquishes the region until release runs. On failure it retains ownership.
DAWN_NATIVE_EXPORT WGPUBuffer TryImportUpload(WGPUDevice device,
                                              void* data,
                                              size_t size,
                                              WGPUCallback release,
                                              void* userdata);

// One cache per VirtualAlloc region. Keep both alive through release and free the cache first.
class UploadHeap {
  public:
    UploadHeap() = default;
    UploadHeap(const UploadHeap&) = delete;
    UploadHeap& operator=(const UploadHeap&) = delete;

  private:
    friend class Buffer;
    void* mBase = nullptr;
    Microsoft::WRL::ComPtr<ID3D12Heap> mHeap;
    Microsoft::WRL::ComPtr<ID3D12Resource> mResource;
};

// Only reuse a region after the previous upload's release callback has run.
DAWN_NATIVE_EXPORT WGPUBuffer TryReuseUpload(WGPUDevice device,
                                             void* data,
                                             size_t size,
                                             WGPUCallback release,
                                             void* userdata,
                                             UploadHeap* cache);
DAWN_NATIVE_EXPORT void TransitionD3D12TextureState(WGPUTexture texture, D3D12_RESOURCE_STATES state);
DAWN_NATIVE_EXPORT void SetTextureInitialized(WGPUTexture texture);
DAWN_NATIVE_EXPORT uint64_t GetPendingCommandSerial(WGPUDevice device);
DAWN_NATIVE_EXPORT uint64_t GetCompletedCommandSerial(WGPUDevice device);

// Whether GPU upload heaps are enabled and a nonzero allocation size fits the local budget.
DAWN_NATIVE_EXPORT bool UseGPUUploadHeap(WGPUDevice device, uint64_t allocationSize = 0);

DAWN_NATIVE_EXPORT Microsoft::WRL::ComPtr<ID3D11On12Device> GetOrCreateD3D11On12Device(
    WGPUDevice device);

DAWN_NATIVE_EXPORT Microsoft::WRL::ComPtr<ID3D12CommandQueue> GetD3D12CommandQueue(
    WGPUDevice device);

// The surface swapchain's DXGI frame-latency waitable object, or nullptr if it has none. Owned by
// the swapchain: never close it, and re-fetch it after every wgpuSurfaceConfigure.
DAWN_NATIVE_EXPORT HANDLE GetFrameLatencyWaitableObject(WGPUSurface surface);

DAWN_NATIVE_EXPORT uint64_t SetExternalMemoryReservation(WGPUDevice device,
                                                         uint64_t requestedReservationSize,
                                                         MemorySegment memorySegment);

// May be chained on SharedBufferMemoryDescriptor
struct DAWN_NATIVE_EXPORT SharedBufferMemoryD3D12ResourceDescriptor : wgpu::ChainedStruct {
    SharedBufferMemoryD3D12ResourceDescriptor() {
        sType = static_cast<wgpu::SType>(WGPUSType_SharedBufferMemoryD3D12ResourceDescriptor);
    }

    // This ID3D12Resource object must be created from the same ID3D12Device used in the
    // WGPUDevice.
    Microsoft::WRL::ComPtr<ID3D12Resource> resource;
};

// May be chained on SharedTextureMemoryDescriptor.
struct DAWN_NATIVE_EXPORT SharedTextureMemoryD3D12ResourceDescriptor : wgpu::ChainedStruct {
    SharedTextureMemoryD3D12ResourceDescriptor() {
        sType = static_cast<wgpu::SType>(WGPUSType_SharedTextureMemoryD3D12ResourceDescriptor);
    }

    // This ID3D12Resource object must be created from the same ID3D12Device used in the
    // WGPUDevice.
    Microsoft::WRL::ComPtr<ID3D12Resource> resource;
};

}  // namespace dawn::native::d3d12

#endif  // INCLUDE_DAWN_NATIVE_D3D12BACKEND_H_
