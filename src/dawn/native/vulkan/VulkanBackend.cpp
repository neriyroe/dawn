// Copyright 2019 The Dawn & Tint Authors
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

// VulkanBackend.cpp: contains the definition of symbols exported by VulkanBackend.h so that they
// can be compiled twice: once export (shared library), once not exported (static library)

#include <utility>
#include <vector>

// Include vulkan_platform.h before VulkanBackend.h includes vulkan.h so that we use our version
// of the non-dispatchable handles.
#include "src/dawn/common/vulkan_platform.h"

// Must be after vulkan_platform
#include "dawn/native/VulkanBackend.h"
#include "src/dawn/native/Adapter.h"
#include "src/dawn/native/PhysicalDevice.h"
#include "src/dawn/native/Surface.h"
#include "src/dawn/native/vulkan/BackendVk.h"
#include "src/dawn/native/vulkan/CommandRecordingContextVk.h"
#include "src/dawn/native/vulkan/DeviceVk.h"
#include "src/dawn/native/vulkan/ExtraExtensionsVk.h"
#include "src/dawn/native/vulkan/ExtraQueuesVk.h"
#include "src/dawn/native/vulkan/PhysicalDeviceVk.h"
#include "src/dawn/native/vulkan/QueueVk.h"
#include "src/dawn/native/vulkan/ResourceMemoryAllocatorVk.h"
#include "src/dawn/native/vulkan/SwapchainHooksVk.h"
#include "src/dawn/native/vulkan/SwapChainVk.h"
#include "src/dawn/native/vulkan/TextureVk.h"

namespace dawn::native::vulkan {

namespace {

// ToBackend is an unchecked downcast, so everything below asks first: these are the entry points an
// app that can pick D3D12 or Vulkan at run time calls on whichever device it ended up with.
Device* AsVulkan(WGPUDevice device) {
    DeviceBase* base = FromAPI(device);
    if (base == nullptr ||
        base->GetPhysicalDevice()->GetBackendType() != wgpu::BackendType::Vulkan) {
        return nullptr;
    }
    return ToBackend(base);
}

PhysicalDevice* AsVulkan(WGPUAdapter adapter) {
    AdapterBase* base = FromAPI(adapter);
    if (base == nullptr ||
        base->GetPhysicalDevice()->GetBackendType() != wgpu::BackendType::Vulkan) {
        return nullptr;
    }
    return ToBackend(base->GetPhysicalDevice());
}

Texture* AsVulkan(WGPUTexture texture) {
    TextureBase* base = FromAPI(texture);
    // An error texture answers every getter from the descriptor it was refused for, so an embedder cannot
    // tell one apart -- and it is not a backend texture at all, which makes ToBackend read someone else's
    // memory. Null here is what turns a failed creation into a sentence instead of a fault in the driver.
    if (base == nullptr || base->IsError() ||
        base->GetDevice()->GetPhysicalDevice()->GetBackendType() != wgpu::BackendType::Vulkan) {
        return nullptr;
    }
    return ToBackend(base);
}

SwapChain* AsVulkan(WGPUSurface surface) {
    Surface* target = FromAPI(surface);
    if (target == nullptr || target->IsError()) {
        return nullptr;
    }
    SwapChainBase* chain = target->GetCurrentSwapChain();
    if (chain == nullptr || chain->GetBackendType() != wgpu::BackendType::Vulkan) {
        return nullptr;
    }
    return ToBackend(chain);
}

}  // namespace

bool SetHDRMetadata(WGPUSurface surface, const VkHdrMetadataEXT& metadata) {
    SwapChain* chain = AsVulkan(surface);
    if (chain == nullptr) {
        return false;
    }
    auto guard = chain->GetDevice()->GetGuard();
    return chain->SetHDRMetadata(metadata);
}

uint32_t GetSwapchainImageCount(WGPUSurface surface) {
    SwapChain* chain = AsVulkan(surface);
    if (chain == nullptr) {
        return 0;
    }
    auto guard = chain->GetDevice()->GetGuard();
    return chain->GetImageCount();
}

VkInstance GetInstance(WGPUDevice device) {
    Device* backendDevice = ToBackend(FromAPI(device));
    return backendDevice->GetVkInstance();
}

VkDevice GetVkDevice(WGPUDevice device) {
    Device* backendDevice = AsVulkan(device);
    return backendDevice == nullptr ? VK_NULL_HANDLE : backendDevice->GetVkDevice();
}

VkQueue GetVkQueue(WGPUDevice device) {
    Device* backendDevice = AsVulkan(device);
    return backendDevice == nullptr ? VK_NULL_HANDLE
                                    : ToBackend(backendDevice->GetQueue())->GetVkQueue();
}

VkPhysicalDevice GetVkPhysicalDevice(WGPUDevice device) {
    Device* backendDevice = AsVulkan(device);
    if (backendDevice == nullptr) {
        return VK_NULL_HANDLE;
    }
    return ToBackend(backendDevice->GetPhysicalDevice())->GetVkPhysicalDevice();
}

uint32_t GetQueueFamilyIndex(WGPUDevice device) {
    Device* backendDevice = AsVulkan(device);
    return backendDevice == nullptr ? 0 : backendDevice->GetGraphicsQueueFamily();
}

uint32_t FindBufferMemoryTypeIndex(WGPUDevice device,
                                 VkMemoryRequirements requirements,
                                 bool hostVisible,
                                 bool preferDeviceLocal) {
    Device* backendDevice = AsVulkan(device);
    if (backendDevice == nullptr) {
        return kInvalidMemoryTypeIndex;
    }

    MemoryKind kind = MemoryKind::Linear;
    if (hostVisible) {
        kind |= MemoryKind::WriteMappable;
        const auto& memoryTypes = backendDevice->GetDeviceInfo().memoryTypes;
        for (uint32_t i = 0; i < memoryTypes.size(); ++i) {
            if (!(memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                requirements.memoryTypeBits &= ~(1u << i);
            }
        }
        if (preferDeviceLocal) {
            kind |= MemoryKind::PreferDeviceLocal;
        }
    } else {
        kind |= MemoryKind::DeviceLocal;
    }
    return backendDevice->GetResourceMemoryAllocator()
        ->FindBestTypeIndex(requirements, kind)
        .value_or(kInvalidMemoryTypeIndex);
}

VkInstance GetVkInstance(WGPUAdapter adapter) {
    PhysicalDevice* physical = AsVulkan(adapter);
    return physical == nullptr ? VK_NULL_HANDLE
                               : physical->GetVulkanInstance()->GetVkInstance();
}

VkPhysicalDevice GetVkPhysicalDevice(WGPUAdapter adapter) {
    PhysicalDevice* physical = AsVulkan(adapter);
    return physical == nullptr ? VK_NULL_HANDLE : physical->GetVkPhysicalDevice();
}

PFN_vkVoidFunction GetAdapterInstanceProcAddr(WGPUAdapter adapter, const char* pName) {
    PhysicalDevice* physical = AsVulkan(adapter);
    if (physical == nullptr) {
        return nullptr;
    }
    const VulkanFunctions& fn = physical->GetVulkanInstance()->GetFunctions();
    return (*fn.GetInstanceProcAddr)(physical->GetVulkanInstance()->GetVkInstance(), pName);
}

DAWN_NATIVE_EXPORT PFN_vkVoidFunction GetInstanceProcAddr(WGPUDevice device, const char* pName) {
    Device* backendDevice = ToBackend(FromAPI(device));
    return (*backendDevice->fn.GetInstanceProcAddr)(backendDevice->GetVkInstance(), pName);
}

// No EndBlit analogue is needed the way the Metal peer needs one: Vulkan render passes begin and end
// inside RecordCommands, so the pending buffer is always found recording with no pass open.
VkCommandBuffer GetPendingVkCommandBuffer(WGPUDevice device) {
    Device* backendDevice = AsVulkan(device);
    if (backendDevice == nullptr) {
        return VK_NULL_HANDLE;
    }
    auto deviceGuard = backendDevice->GetGuard();
    CommandRecordingContext* recordingContext =
        ToBackend(backendDevice->GetQueue())->GetPendingRecordingContext();
    return recordingContext->commandBuffer;
}

::VkImage GetVkImage(WGPUTexture texture) {
    Texture* backendTexture = AsVulkan(texture);
    return backendTexture == nullptr ? VK_NULL_HANDLE : backendTexture->GetHandle();
}

VkImageCreateInfo GetVkImageCreateInfo(WGPUTexture texture) {
    Texture* backendTexture = AsVulkan(texture);
    if (backendTexture == nullptr) {
        return {};
    }
    auto deviceGuard = backendTexture->GetDevice()->GetGuard();
    return backendTexture->GetVkImageCreateInfo();
}

VkImageLayout GetVkImageLayout(WGPUTexture texture) {
    Texture* backendTexture = AsVulkan(texture);
    if (backendTexture == nullptr) {
        return VK_IMAGE_LAYOUT_UNDEFINED;
    }
    return backendTexture->GetCurrentLayout(backendTexture->GetDisjointVulkanAspects());
}

VkImageLayout GetVkImageLayoutForUsage(WGPUTexture texture, WGPUTextureUsage usage) {
    Texture* backendTexture = AsVulkan(texture);
    if (backendTexture == nullptr) {
        return VK_IMAGE_LAYOUT_UNDEFINED;
    }
    return backendTexture->VulkanImageLayout(static_cast<wgpu::TextureUsage>(usage));
}

void TransitionVkImageUsage(WGPUTexture texture,
                            WGPUTextureUsage usage,
                            WGPUShaderStage shaderStages,
                            bool discardContents) {
    Texture* backendTexture = AsVulkan(texture);
    if (backendTexture == nullptr || backendTexture->GetHandle() == VK_NULL_HANDLE) {
        return;
    }
    Device* device = ToBackend(backendTexture->GetDevice());
    auto deviceGuard = device->GetGuard();
    CommandRecordingContext* recordingContext =
        ToBackend(device->GetQueue())->GetPendingRecordingContext();
    backendTexture->TransitionUsageNow(recordingContext, static_cast<wgpu::TextureUsage>(usage),
                                       static_cast<wgpu::ShaderStage>(shaderStages),
                                       backendTexture->GetAllSubresources(), discardContents);
}

void SetVkImageLayoutUsage(WGPUTexture texture, WGPUTextureUsage usage) {
    Texture* backendTexture = AsVulkan(texture);
    if (backendTexture == nullptr) {
        return;
    }
    backendTexture->UpdateUsage(static_cast<wgpu::TextureUsage>(usage), wgpu::ShaderStage::Compute,
                                backendTexture->GetAllSubresources());
}

void SetTextureInitialized(WGPUTexture texture) {
    Texture* backendTexture = AsVulkan(texture);
    if (backendTexture == nullptr) {
        return;
    }
    backendTexture->SetIsSubresourceContentInitialized(true, backendTexture->GetAllSubresources());
}

void RequestExtraInstanceExtensions(const char* const* names, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (names[i] != nullptr) {
            MutableExtraInstanceExtensions().push_back(names[i]);
        }
    }
}

void RequestExtraDeviceExtensions(const char* const* names, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (names[i] != nullptr) {
            MutableExtraDeviceExtensions().push_back(names[i]);
        }
    }
}

void RequestTimelineSemaphores() {
    MutableWantTimelineSemaphores() = true;
}

bool HasTimelineSemaphores() {
    return MutableGotTimelineSemaphores();
}

void RequestRayQuery() {
    MutableWantRayQuery() = true;
}

bool HasRayQuery() {
    return MutableGotRayQuery();
}

void RequestExtraDeviceFeatures(const VulkanExtraFeatures& wanted) {
    VulkanExtraFeatures& asking = MutableWantExtraFeatures();
    asking.shaderInt8 = asking.shaderInt8 || wanted.shaderInt8;
    asking.scalarBlockLayout = asking.scalarBlockLayout || wanted.scalarBlockLayout;
    asking.mutableDescriptorType = asking.mutableDescriptorType || wanted.mutableDescriptorType;
}

VulkanExtraFeatures GetExtraDeviceFeatures() {
    return MutableGotExtraFeatures();
}

// Lock free: the pending serial is an atomic, and the completed one takes the queue's own mutex. Neither
// wants the device guard, which a caller holding it across a submit would deadlock on.
uint64_t GetPendingCommandSerial(WGPUDevice device) {
    Device* backendDevice = AsVulkan(device);
    return backendDevice == nullptr
               ? 0
               : static_cast<uint64_t>(backendDevice->GetQueue()->GetPendingCommandSerial());
}

uint64_t GetCompletedCommandSerial(WGPUDevice device) {
    Device* backendDevice = AsVulkan(device);
    return backendDevice == nullptr
               ? 0
               : static_cast<uint64_t>(backendDevice->GetQueue()->GetCompletedCommandSerial());
}

bool WaitForCommandSerial(WGPUDevice device, uint64_t serial, uint64_t timeoutNs) {
    Device* backendDevice = AsVulkan(device);
    if (backendDevice == nullptr) {
        return false;
    }
    QueueBase* queue = backendDevice->GetQueue();
    // A serial not yet submitted is flushed by the wait itself, which is what makes this usable on the
    // pending one. What the caller needs back is whether it actually passed, not what went wrong.
    if (backendDevice->ConsumedError(
            queue->WaitForQueueSerial(static_cast<ExecutionSerial>(serial), Nanoseconds(timeoutNs)))) {
        return false;
    }
    return static_cast<uint64_t>(queue->GetCompletedCommandSerial()) >= serial;
}

void RequestVulkanLoader(const char* libraryName) {
    MutableVulkanLoader() = libraryName != nullptr ? libraryName : "";
}

void RequestExtraQueues(uint32_t count) {
    MutableExtraQueueRequest() = count;
}

uint32_t GetExtraQueueCount() {
    return static_cast<uint32_t>(MutableExtraQueues().size());
}

VkQueue GetExtraQueue(uint32_t index) {
    const std::vector<ExtraQueue>& made = MutableExtraQueues();
    return index < made.size() ? made[index].queue : VK_NULL_HANDLE;
}

uint32_t GetExtraQueueFamily(uint32_t index) {
    const std::vector<ExtraQueue>& made = MutableExtraQueues();
    return index < made.size() ? made[index].family : 0;
}

void RequestSwapchainInterposer(VulkanSwapchainInterposer hook) {
    MutableSwapchainInterposer() = hook;
}

VulkanAllocationCallbacks::~VulkanAllocationCallbacks() = default;

VulkanInstanceDescriptor::VulkanInstanceDescriptor() {
    sType = wgpu::SType::VulkanInstanceDescriptor;
}

RequestAdapterOptionsVulkanUUIDs::RequestAdapterOptionsVulkanUUIDs() {
    sType = wgpu::SType::RequestAdapterOptionsVulkanUUIDs;
}

AdapterPropertiesVulkanUUIDs::AdapterPropertiesVulkanUUIDs() {
    sType = wgpu::SType::AdapterPropertiesVulkanUUIDs;
}

#if DAWN_PLATFORM_IS(LINUX)
ExternalImageDescriptorOpaqueFD::ExternalImageDescriptorOpaqueFD()
    : ExternalImageDescriptorFD(ExternalImageType::OpaqueFD) {}

ExternalImageDescriptorDmaBuf::ExternalImageDescriptorDmaBuf()
    : ExternalImageDescriptorFD(ExternalImageType::DmaBuf) {}

ExternalImageExportInfoOpaqueFD::ExternalImageExportInfoOpaqueFD()
    : ExternalImageExportInfoFD(ExternalImageType::OpaqueFD) {}

ExternalImageExportInfoDmaBuf::ExternalImageExportInfoDmaBuf()
    : ExternalImageExportInfoFD(ExternalImageType::DmaBuf) {}
#endif  // DAWN_PLATFORM_IS(LINUX)

#if DAWN_PLATFORM_IS(ANDROID)
ExternalImageDescriptorAHardwareBuffer::ExternalImageDescriptorAHardwareBuffer()
    : ExternalImageDescriptorVk(ExternalImageType::AHardwareBuffer) {}

ExternalImageExportInfoAHardwareBuffer::ExternalImageExportInfoAHardwareBuffer()
    : ExternalImageExportInfoFD(ExternalImageType::AHardwareBuffer) {}
#endif

#if DAWN_PLATFORM_IS(ANDROID) || DAWN_PLATFORM_IS(LINUX)
WGPUTexture WrapVulkanImage(WGPUDevice device, const ExternalImageDescriptorVk* descriptor) {
    Device* backendDevice = ToBackend(FromAPI(device));
    auto deviceGuard = backendDevice->GetGuard();

    ExternalMemoryHandle memoryHandle{};
    const std::vector<ExternalSemaphoreHandle>* waitHandles;

    switch (descriptor->GetType()) {
#if DAWN_PLATFORM_IS(ANDROID)
        case ExternalImageType::AHardwareBuffer: {
            const ExternalImageDescriptorAHardwareBuffer* ahbDescriptor =
                static_cast<const ExternalImageDescriptorAHardwareBuffer*>(descriptor);

            memoryHandle = ahbDescriptor->handle;
            waitHandles = &(ahbDescriptor->waitFDs);
            break;
        }
#elif DAWN_PLATFORM_IS(LINUX)
        case ExternalImageType::OpaqueFD:
        case ExternalImageType::DmaBuf: {
            const ExternalImageDescriptorFD* fdDescriptor =
                static_cast<const ExternalImageDescriptorFD*>(descriptor);

            memoryHandle = fdDescriptor->memoryFD;
            waitHandles = &(fdDescriptor->waitFDs);
            break;
        }
#endif  // DAWN_PLATFORM_IS(LINUX)

        default:
            DAWN_UNREACHABLE();
    }

    if (backendDevice->ConsumedError(
            backendDevice->ValidateTextureWrappingVulkanImage(descriptor))) {
        return nullptr;
    }

    Ref<TextureBase> texture;
    if (backendDevice->ConsumedError(
            backendDevice->CreateTextureWrappingVulkanImage(descriptor, memoryHandle, *waitHandles),
            &texture)) {
        return nullptr;
    }

    return ToAPI(ReturnToAPI(std::move(texture)));
}
#else   // DAWN_PLATFORM_IS(ANDROID) || DAWN_PLATFORM_IS(LINUX)
WGPUTexture WrapVulkanImage(WGPUDevice device, const ExternalImageDescriptorVk* descriptor) {
    return nullptr;
}
#endif  // DAWN_PLATFORM_IS(ANDROID) || DAWN_PLATFORM_IS(LINUX)

bool ExportVulkanImage(WGPUTexture texture,
                       VkImageLayout desiredLayout,
                       ExternalImageExportInfoVk* info) {
    if (texture == nullptr) {
        return false;
    }
    Texture* backendTexture = ToBackend(FromAPI(texture));
    Device* device = ToBackend(backendTexture->GetDevice());
    auto deviceGuard = device->GetGuard();
#if DAWN_PLATFORM_IS(ANDROID) || DAWN_PLATFORM_IS(LINUX)
    switch (info->GetType()) {
        case ExternalImageType::AHardwareBuffer:
        case ExternalImageType::OpaqueFD:
        case ExternalImageType::DmaBuf: {
            ExternalImageExportInfoFD* fdInfo = static_cast<ExternalImageExportInfoFD*>(info);

            return device->SignalAndExportExternalTexture(backendTexture, desiredLayout, fdInfo,
                                                          &fdInfo->semaphoreHandles);
        }
        default:
            return false;
    }
#else
    return false;
#endif  // DAWN_PLATFORM_IS(LINUX)
}

bool ExportVulkanImage(WGPUTexture texture, ExternalImageExportInfoVk* info) {
    return ExportVulkanImage(texture, VK_IMAGE_LAYOUT_UNDEFINED, info);
}

}  // namespace dawn::native::vulkan
