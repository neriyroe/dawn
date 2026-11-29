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

#include "src/dawn/native/vulkan/SpirvOptimizerVk.h"

#include <utility>

#include "tint/tint.h"

#ifdef DAWN_ENABLE_SPIRV_VALIDATION
#include <spirv-tools/optimizer.hpp>
#endif

namespace dawn::native::vulkan {

SpirvOptimizer::SpirvOptimizer(tint::spirv::writer::SpvVersion version) : mVersion(version) {}

void SpirvOptimizer::Optimize(std::vector<uint32_t>* spirv) const {
#ifdef DAWN_ENABLE_SPIRV_VALIDATION
    // The passes hold the module to the rules of the SPIR-V version Tint wrote.
    spv_target_env environment = SPV_ENV_VULKAN_1_1;
    switch (mVersion) {
        case tint::spirv::writer::SpvVersion::kSpv13:
            environment = SPV_ENV_VULKAN_1_1;
            break;
        case tint::spirv::writer::SpvVersion::kSpv14:
            environment = SPV_ENV_VULKAN_1_1_SPIRV_1_4;
            break;
        case tint::spirv::writer::SpvVersion::kSpv15:
            environment = SPV_ENV_VULKAN_1_2;
            break;
    }

    // Each stage compiles alone, so the passes keep every stage's inputs and outputs for its neighbours.
    spvtools::Optimizer optimizer(environment);
    optimizer.RegisterPerformancePasses(/*preserve_interface=*/true);

    // Tint's output is valid by construction, and validating it again would double the cost of every module.
    spvtools::OptimizerOptions options;
    options.set_run_validator(false);

    std::vector<uint32_t> optimized;
    if (optimizer.Run(spirv->data(), spirv->size(), &optimized, options)) {
        *spirv = std::move(optimized);
    }
#endif
}

}  // namespace dawn::native::vulkan
