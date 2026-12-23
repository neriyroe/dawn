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

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "src/dawn/native/CommandBuffer.h"
#include "src/dawn/native/dawn_platform.h"
#include "src/dawn/tests/unittests/validation/ValidationTest.h"
#include "src/dawn/utils/ComboRenderPipelineDescriptor.h"
#include "src/dawn/utils/WGPUHelpers.h"

namespace dawn {
namespace {

using ::testing::HasSubstr;

constexpr uint64_t kWord = sizeof(uint32_t);

class MeshTasksIndirectValidationTest : public ValidationTest {
  protected:
    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        return {wgpu::FeatureName::DawnMeshShader, wgpu::FeatureName::DawnMeshShaderIndirect};
    }

    void SetUp() override {
        ValidationTest::SetUp();
        meshPipeline = MeshPipeline(nullptr);
    }

    wgpu::ShaderModule Fragment() {
        return utils::CreateShaderModule(
            device, "@fragment fn main() -> @location(0) vec4f { return vec4f(); }");
    }

    // The null backend never compiles the blob, so any bytes stand for a mesh stage.
    wgpu::RenderPipeline MeshPipeline(wgpu::BindGroupLayout group) {
        const std::vector<uint8_t> blob = {1, 2, 3, 4};
        wgpu::DawnShaderSourceNative native;
        native.stage = wgpu::ShaderStage::Mesh;
        native.entryPoint = "main";
        native.dxilSize = blob.size();
        native.dxil = blob.data();
        native.workgroupSize = {1, 1, 1};
        wgpu::ShaderModuleDescriptor moduleDescriptor;
        moduleDescriptor.nextInChain = &native;

        wgpu::DawnMeshPipelineState mesh;
        mesh.mesh.module = device.CreateShaderModule(&moduleDescriptor);
        utils::ComboRenderPipelineDescriptor descriptor;
        descriptor.layout = utils::MakeBasicPipelineLayout(device, group ? &group : nullptr);
        descriptor.nextInChain = &mesh;
        descriptor.cFragment.module = Fragment();
        return device.CreateRenderPipeline(&descriptor);
    }

    wgpu::Buffer Words(uint32_t words, wgpu::BufferUsage usage = wgpu::BufferUsage::Indirect) {
        wgpu::BufferDescriptor descriptor;
        descriptor.size = words * kWord;
        descriptor.usage = usage;
        return device.CreateBuffer(&descriptor);
    }

    wgpu::RenderBundleEncoder BundleEncoder() {
        const wgpu::TextureFormat format = wgpu::TextureFormat::RGBA8Unorm;
        wgpu::RenderBundleEncoderDescriptor descriptor;
        descriptor.colorFormatCount = 1;
        descriptor.colorFormats = &format;
        return device.CreateRenderBundleEncoder(&descriptor);
    }

    // Draws in a pass and in a bundle, which check a draw alike; `refusal` is part of the error, or
    // empty for a valid draw.
    template <typename Draw>
    void Test(const std::string& refusal, Draw&& draw) {
        {
            PlaceholderRenderPass renderPass(device);
            wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
            wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass);
            draw(pass);
            pass.End();
            Finish(refusal, encoder);
        }
        {
            wgpu::RenderBundleEncoder bundle = BundleEncoder();
            draw(bundle);
            Finish(refusal, bundle);
        }
    }

    template <typename Encoder>
    void Finish(const std::string& refusal, Encoder encoder) {
        if (refusal.empty()) {
            encoder.Finish();
        } else {
            ASSERT_DEVICE_ERROR(encoder.Finish(), HasSubstr(refusal));
        }
    }

    void TestOffset(const std::string& refusal, uint32_t words, uint64_t offset) {
        wgpu::Buffer buffer = Words(words);
        Test(refusal, [&](auto& encoder) {
            encoder.SetPipeline(meshPipeline);
            encoder.DrawMeshTasksIndirect(buffer, offset);
        });
    }

    wgpu::RenderPipeline meshPipeline;
};

// Three counts must lie within the buffer, at a multiple of four bytes.
TEST_F(MeshTasksIndirectValidationTest, OffsetBounds) {
    TestOffset("", 3, 0);
    TestOffset("", 8, 0);
    TestOffset("", 8, 5 * kWord);

    TestOffset("not a multiple of 4", 8, 1);
    TestOffset("not a multiple of 4", 8, 2);

    TestOffset("out of bounds", 2, 0);
    TestOffset("out of bounds", 3, 1 * kWord);
    TestOffset("out of bounds", 8, 6 * kWord);
    TestOffset("out of bounds", 3, 3 * kWord);
    TestOffset("out of bounds", 3, 5 * kWord);
    TestOffset("out of bounds", 8, std::numeric_limits<uint64_t>::max() - 3);
}

// The buffer needs the indirect usage.
TEST_F(MeshTasksIndirectValidationTest, IndirectUsage) {
    wgpu::Buffer buffer = Words(3, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);
    Test("doesn't include", [&](auto& encoder) {
        encoder.SetPipeline(meshPipeline);
        encoder.DrawMeshTasksIndirect(buffer, 0);
    });
}

// Only a mesh pipeline can be bound, and one must be.
TEST_F(MeshTasksIndirectValidationTest, NeedsMeshPipeline) {
    utils::ComboRenderPipelineDescriptor descriptor;
    descriptor.vertex.module = utils::CreateShaderModule(
        device, "@vertex fn main() -> @builtin(position) vec4f { return vec4f(); }");
    descriptor.cFragment.module = Fragment();
    wgpu::RenderPipeline vertexPipeline = device.CreateRenderPipeline(&descriptor);

    wgpu::Buffer buffer = Words(8);
    Test("No pipeline set", [&](auto& encoder) { encoder.DrawMeshTasksIndirect(buffer, 0); });
    Test("has no mesh stage", [&](auto& encoder) {
        encoder.SetPipeline(vertexPipeline);
        encoder.DrawMeshTasksIndirect(buffer, 0);
    });
    Test("", [&](auto& encoder) {
        encoder.SetPipeline(vertexPipeline);
        encoder.DrawIndirect(buffer, 0);
        encoder.SetPipeline(meshPipeline);
        encoder.DrawMeshTasksIndirect(buffer, 0);
        encoder.SetPipeline(vertexPipeline);
        encoder.DrawIndirect(buffer, 4 * kWord);
    });
}

// The draw may read its counts as storage too, but not write them.
TEST_F(MeshTasksIndirectValidationTest, SharedWithStorage) {
    wgpu::Buffer buffer = Words(3, wgpu::BufferUsage::Indirect | wgpu::BufferUsage::Storage);
    for (const bool writes : {false, true}) {
        const auto type =
            writes ? wgpu::BufferBindingType::Storage : wgpu::BufferBindingType::ReadOnlyStorage;
        wgpu::BindGroupLayout layout =
            utils::MakeBindGroupLayout(device, {{0, wgpu::ShaderStage::Mesh, type}});
        wgpu::RenderPipeline pipeline = MeshPipeline(layout);
        wgpu::BindGroup group = utils::MakeBindGroup(device, layout, {{0, buffer}});
        Test(writes ? "includes writable usage" : "", [&](auto& encoder) {
            encoder.SetPipeline(pipeline);
            encoder.SetBindGroup(0, group);
            encoder.DrawMeshTasksIndirect(buffer, 0);
        });
    }
}

// A backend waits for the pass that wrote the counts only by the usage kept for its own tracking.
TEST_F(MeshTasksIndirectValidationTest, TracksCountsForBackends) {
    DAWN_SKIP_TEST_IF(UsesWire());

    wgpu::Buffer buffer = Words(3);
    auto draw = [&](auto& encoder) {
        encoder.SetPipeline(meshPipeline);
        encoder.DrawMeshTasksIndirect(buffer, 0);
    };
    wgpu::RenderBundleEncoder bundleEncoder = BundleEncoder();
    draw(bundleEncoder);
    wgpu::RenderBundle bundle = bundleEncoder.Finish();

    for (const bool bundled : {false, true}) {
        PlaceholderRenderPass renderPass(device);
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass);
        if (bundled) {
            pass.ExecuteBundles(1, &bundle);
        } else {
            draw(pass);
        }
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();

        const auto& passes = native::FromAPI(commands.Get())->GetResourceUsages().renderPasses;
        ASSERT_EQ(passes.size(), native::PassIndex(1u));
        const auto& usage = passes[native::PassIndex(0u)];
        ASSERT_EQ(usage.buffers.size(), 1u);
        EXPECT_EQ(usage.buffers[0], native::FromAPI(buffer.Get()));
        EXPECT_TRUE(usage.bufferSyncInfos[0].usage &
                    native::kIndirectBufferForBackendResourceTracking);
    }
}

class MeshTasksIndirectDisabledTest : public MeshTasksIndirectValidationTest {
  protected:
    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        return {wgpu::FeatureName::DawnMeshShader};
    }
};

// A device can have mesh stages without the indirect form.
TEST_F(MeshTasksIndirectDisabledTest, NeedsFeature) {
    wgpu::Buffer buffer = Words(3);
    Test("", [&](auto& encoder) {
        encoder.SetPipeline(meshPipeline);
        encoder.DrawMeshTasks(1);
    });
    Test("DrawMeshTasksIndirect used without", [&](auto& encoder) {
        encoder.SetPipeline(meshPipeline);
        encoder.DrawMeshTasksIndirect(buffer, 0);
    });
}

}  // anonymous namespace
}  // namespace dawn
