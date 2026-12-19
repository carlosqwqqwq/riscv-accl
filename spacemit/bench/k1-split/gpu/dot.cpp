#include "ggml.h"
#include "gguf.h"
#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

using namespace vk;
constexpr int k = 2048, n = 6144, lanes = 4, blocks = k / 32, count = n * blocks;
constexpr auto format = Format::eR16G16B16A16Sfloat;
struct Q4 { uint16_t scale; uint8_t bytes[16]; };
static_assert(sizeof(Q4) == 18);

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<Q4> weights(const char * path) {
    ggml_context * ctx = nullptr;
    auto * file = gguf_init_from_file(path, {true, &ctx});
    require(file && ctx, "Cannot read GGUF");
    const char * name = "blk.0.ffn_up.weight";
    auto * tensor = ggml_get_tensor(ctx, name);
    const auto id = gguf_find_tensor(file, name);
    require(id >= 0 && tensor && tensor->type == GGML_TYPE_Q4_0 && tensor->ne[0] == k &&
            tensor->ne[1] == n && ggml_is_matrix(tensor), "Wrong tensor");
    std::ifstream input(path, std::ios::binary);
    input.seekg(gguf_get_data_offset(file) + gguf_get_tensor_offset(file, id));
    std::vector<Q4> raw(count);
    input.read(reinterpret_cast<char *>(raw.data()), raw.size() * sizeof(Q4));
    require(input.good(), "Short tensor");
    gguf_free(file);
    ggml_free(ctx);
    return raw;
}

struct HostBuffer {
    UniqueDeviceMemory memory;
    UniqueBuffer handle;
    void * ptr;
};

int main(int argc, char ** argv) {
    require(argc == 2, "Supply the 2B model");
    auto raw = weights(argv[1]);
    auto instance = createInstanceUnique(InstanceCreateInfo());
    PhysicalDevice chip;
    for (auto device : instance->enumeratePhysicalDevices()) {
        const auto properties = device.getProperties();
        if (std::strstr(properties.deviceName, "PowerVR")) {
            chip = device;
            std::cout << properties.deviceName << std::endl;
            break;
        }
    }
    require(bool(chip), "No PowerVR device");
    auto features = chip.getFormatProperties(format).optimalTilingFeatures;
    require(bool(features & FormatFeatureFlagBits::eSampledImageFilterLinear), "No FP16 linear filter");
    auto queues = chip.getQueueFamilyProperties();
    uint32_t family = 0;
    while (family < queues.size() && !(queues[family].queueFlags & QueueFlagBits::eCompute)) ++family;
    require(family < queues.size(), "No compute queue");
    const float priority = 1.0f;
    DeviceQueueCreateInfo queueInfo({}, family, 1, &priority);
    auto device = chip.createDeviceUnique(DeviceCreateInfo({}, queueInfo));
    auto queue = device->getQueue(family, 0);
    auto allocate = [&](MemoryRequirements req, MemoryPropertyFlags flags) {
        auto props = chip.getMemoryProperties();
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags)
                return device->allocateMemoryUnique({req.size, i});
        }
        throw std::runtime_error("No memory type");
    };
    auto host = [&](size_t size, BufferUsageFlags usage) {
        HostBuffer b;
        b.handle = device->createBufferUnique({{}, size, usage});
        b.memory = allocate(device->getBufferMemoryRequirements(*b.handle),
                            MemoryPropertyFlagBits::eHostVisible | MemoryPropertyFlagBits::eHostCoherent);
        device->bindBufferMemory(*b.handle, *b.memory, 0);
        b.ptr = device->mapMemory(*b.memory, 0, size);
        return b;
    };
    auto table = host(2 * k * lanes * sizeof(ggml_fp16_t), BufferUsageFlagBits::eTransferSrc);
    auto data = host(count * sizeof(Q4::bytes), BufferUsageFlagBits::eStorageBuffer);
    auto result = host(count * lanes * sizeof(float), BufferUsageFlagBits::eStorageBuffer);
    int x[lanes][k];
    uint32_t state = 42;
    for (auto & row : x) for (int & v : row) {
        state = state * 1664525u + 1013904223u;
        v = int((state >> 16) % 255) - 127;
    }
    // Each 2 by 2 square contains one affine function per channel.
    auto * pixels = static_cast<ggml_fp16_t *>(table.ptr);
    for (int b = 0; b < blocks; ++b) for (int j = 0; j < 16; ++j)
        for (int v : {-8, 8}) for (int u : {-8, 8}) for (const auto & row : x) {
            int s = b * 32 + j;
            *pixels++ = ggml_fp32_to_fp16(float(u * row[s] + v * row[s + 16]));
        }
    std::vector<int> expected(count * lanes);
    for (int i = 0; i < count; ++i) {
        auto * bytes = raw[i].bytes;
        std::memcpy(static_cast<uint8_t *>(data.ptr) + i * sizeof(Q4::bytes), bytes, sizeof(Q4::bytes));
        for (int c = 0; c < lanes; ++c) {
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                int q = (bytes[j % 16] >> (4 * (j / 16))) & 15;
                sum += (q - 8) * x[c][(i % blocks) * 32 + j];
            }
            expected[i * lanes + c] = sum;
        }
    }
    UniqueDeviceMemory imageMemory;
    const Extent3D size(2, k, 1);
    auto image = device->createImageUnique({{}, ImageType::e2D, format, size, 1, 1, SampleCountFlagBits::e1,
        ImageTiling::eOptimal, ImageUsageFlagBits::eTransferDst | ImageUsageFlagBits::eSampled});
    imageMemory = allocate(device->getImageMemoryRequirements(*image), MemoryPropertyFlagBits::eDeviceLocal);
    device->bindImageMemory(*image, *imageMemory, 0);
    const ImageSubresourceRange range(ImageAspectFlagBits::eColor, 0, 1, 0, 1);
    auto view = device->createImageViewUnique({{}, *image, ImageViewType::e2D, format, {}, range});
    const auto edge = SamplerAddressMode::eClampToEdge;
    auto sampler = device->createSamplerUnique({{}, Filter::eLinear, Filter::eLinear, SamplerMipmapMode::eNearest,
                                                 edge, edge, edge});
    constexpr auto combined = DescriptorType::eCombinedImageSampler;
    constexpr auto storage = DescriptorType::eStorageBuffer;
    constexpr auto stage = ShaderStageFlagBits::eCompute;
    std::array<DescriptorSetLayoutBinding,3> bindings{{{0, combined, 1, stage}, {1, storage, 1, stage}, {2, storage, 1, stage}}};
    auto descriptor = device->createDescriptorSetLayoutUnique({{}, bindings});
    auto layout = device->createPipelineLayoutUnique({{}, *descriptor});
    std::array<DescriptorPoolSize,2> sizes{{{combined, 1}, {storage, 2}}};
    auto pool = device->createDescriptorPoolUnique({{}, 1, sizes});
    auto set = device->allocateDescriptorSets({*pool, *descriptor}).front();
    DescriptorImageInfo texture(*sampler, *view, ImageLayout::eShaderReadOnlyOptimal);
    DescriptorBufferInfo src(*data.handle, 0, VK_WHOLE_SIZE), dst(*result.handle, 0, VK_WHOLE_SIZE);
    std::array<WriteDescriptorSet,3> writes{{{set, 0, 0, 1, combined, &texture},
        {set, 1, 0, 1, storage, nullptr, &src}, {set, 2, 0, 1, storage, nullptr, &dst}}};
    device->updateDescriptorSets(writes, {});
    std::ifstream file("dot.spv", std::ios::ate | std::ios::binary);
    const auto bytes = file.tellg();
    require(bytes > 0 && bytes % 4 == 0, "Invalid SPIR-V size");
    std::vector<uint32_t> code(bytes / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char *>(code.data()), bytes);
    require(file.good(), "Short SPIR-V");
    auto shader = device->createShaderModuleUnique({{}, code});
    auto pipeline = device->createComputePipelineUnique({}, {{}, {{}, stage, *shader, "main"}, *layout}).value;
    auto commands = device->createCommandPoolUnique({{}, family});
    auto buffers = device->allocateCommandBuffers({*commands, CommandBufferLevel::ePrimary, 2});
    auto upload = buffers[0], run = buffers[1];
    auto submit = [&](CommandBuffer buffer) {
        SubmitInfo info;
        info.setCommandBuffers(buffer);
        queue.submit(info);
        queue.waitIdle();
    };
    using S = PipelineStageFlagBits;
    using A = AccessFlagBits;
    using L = ImageLayout;
    upload.begin(CommandBufferBeginInfo{});
    ImageMemoryBarrier transfer({}, A::eTransferWrite, L::eUndefined, L::eTransferDstOptimal,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, *image, range);
    upload.pipelineBarrier(S::eTopOfPipe, S::eTransfer, {}, {}, {}, transfer);
    BufferImageCopy copy(0, 0, 0, {ImageAspectFlagBits::eColor, 0, 0, 1}, {}, size);
    upload.copyBufferToImage(*table.handle, *image, L::eTransferDstOptimal, copy);
    ImageMemoryBarrier ready(A::eTransferWrite, A::eShaderRead, L::eTransferDstOptimal, L::eShaderReadOnlyOptimal,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, *image, range);
    upload.pipelineBarrier(S::eTransfer, S::eComputeShader, {}, {}, {}, ready);
    upload.end();
    submit(upload);
    run.begin(CommandBufferBeginInfo{});
    run.bindPipeline(PipelineBindPoint::eCompute, *pipeline);
    run.bindDescriptorSets(PipelineBindPoint::eCompute, *layout, 0, set, {});
    run.dispatch(count / 64, 1, 1);
    const MemoryBarrier read(A::eShaderWrite, A::eHostRead);
    run.pipelineBarrier(S::eComputeShader, S::eHost, {}, read, {}, {});
    run.end();
    for (int pass = 0; pass <= 6; ++pass) {
        auto * values = static_cast<float *>(result.ptr);
        std::fill_n(values, expected.size(), 1.0e9f);
        auto start = std::chrono::steady_clock::now();
        submit(run);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        size_t bad = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (values[i] != float(expected[i])) {
                if (!bad) std::cerr << "index " << i << " actual " << values[i] << " expected " << expected[i] << '\n';
                ++bad;
            }
        }
        std::cout << "pass " << pass << " ms " << ms << " checked " << expected.size() << " errors " << bad << std::endl;
        require(bad == 0, "Incorrect dot products");
    }
    for (auto * b : {&table, &data, &result}) device->unmapMemory(*b->memory);
}
