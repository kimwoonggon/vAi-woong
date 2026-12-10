#ifndef VAI_ENGINE_SPIRV_RTE_H
#define VAI_ENGINE_SPIRV_RTE_H

// Round-to-nearest-even fp16 conversions for a compute shader, set in its SPIR-V.
//
// Vulkan leaves the rounding of fp32 -> fp16 conversions in shaders to the implementation
// unless the module asks for one. Samsung Xclipse rounds toward zero: every FP16 output is
// then biased toward zero, and the bias adds up over a deep network (SAM 3D Objects' flow
// velocity: 10x the error of round-to-nearest). llama.cpp's ggml-vulkan builds rte.glsl
// variants of its shaders for the same reason.
//
// withRoundingModeRTE16 adds `OpCapability RoundingModeRTE` and
// `OpExecutionMode <entry> RoundingModeRTE 16` to a module. A device must report
// shaderRoundingModeRTEFloat16 for it; PipelinePool applies it where that is known
// (needsRoundingModeRTE16).

#include "eva-runtime.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vai {

// The devices that round fp16 toward zero by default and report RTE fp16 support.
// VAI_RTE16=0 / 1 overrides (to compare, or to try another device).
inline bool needsRoundingModeRTE16(eva::Device device)
{
    if (const char* e = std::getenv("VAI_RTE16"))
        return e[0] == '1';
    const uint32_t v = device.vendorID();
    return v == 0x144Du || v == eva::VENDOR_ID::SAMSUNG;   // Samsung Xclipse
}

// The module with RoundingModeRTE for 16-bit results on every entry point; empty when it
// needs no change (it sets a rounding mode already) or is not a module this understands.
inline std::vector<uint32_t> withRoundingModeRTE16(const uint32_t* w, size_t n)
{
    constexpr uint32_t OpExtension = 10, OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17,
                       CapRoundingModeRTE = 4467, ModeRoundingModeRTE = 4462;
    if (n < 5 || w[0] != 0x07230203u)
        return {};
    size_t lastCap = 0, lastEntry = 0;
    std::vector<uint32_t> entries;
    for (size_t i = 5; i < n;)
    {
        const uint32_t count = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (count == 0 || i + count > n)
            return {};
        if (op == OpCapability)
        {
            if (w[i + 1] == CapRoundingModeRTE)
                return {};   // the shader picks its own rounding
            lastCap = i + count;
        }
        else if (op == OpEntryPoint)
        {
            entries.push_back(w[i + 2]);
            lastEntry = i + count;
        }
        i += count;
    }
    if (!lastCap || !lastEntry)
        return {};
    std::vector<uint32_t> out(w, w + lastCap);
    out.insert(out.end(), { (2u << 16) | OpCapability, CapRoundingModeRTE });
    if (w[1] < 0x00010400u)
    {   // SPIR-V before 1.4: float controls are an extension
        const char ext[] = "SPV_KHR_float_controls";   // 22 chars + NUL -> 6 words
        uint32_t words[6] = {};
        std::memcpy(words, ext, sizeof ext);
        out.push_back((7u << 16) | OpExtension);
        out.insert(out.end(), words, words + 6);
    }
    out.insert(out.end(), w + lastCap, w + lastEntry);
    for (uint32_t id : entries)
        out.insert(out.end(), { (4u << 16) | OpExecutionMode, id, ModeRoundingModeRTE, 16u });
    out.insert(out.end(), w + lastEntry, w + n);
    return out;
}

// spv with RoundingModeRTE 16 where the device needs it; spv itself otherwise.
inline eva::SpvBlob roundFp16ToNearest(eva::SpvBlob spv, eva::Device device)
{
    if (!needsRoundingModeRTE16(device))
        return spv;
    std::vector<uint32_t> w = withRoundingModeRTE16(spv.data.get(), spv.sizeInBytes / 4);
    if (w.empty())
        return spv;
    std::shared_ptr<uint32_t[]> data(new uint32_t[w.size()]);
    std::memcpy(data.get(), w.data(), w.size() * 4);
    spv.data = std::move(data);
    spv.sizeInBytes = w.size() * 4;
    return spv;
}

}   // namespace vai

#endif   // VAI_ENGINE_SPIRV_RTE_H
