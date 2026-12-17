/**
* Vulkan glTF model and texture loading class based on tinyglTF (https://github.com/syoyo/tinygltf)
*
* Copyright (C) 2018-2024 by Sascha Willems - www.saschawillems.de
*
* This code is licensed under the MIT license (MIT) (http://opensource.org/licenses/MIT)
*
* Note that this file has been modified to integrate into the Vulkr engine, but the core logic remains the same and is covered under the license above.
*/

#include "gltf_loader.h"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

#include <glm/gtc/matrix_transform.hpp>

#include "basisu_transcoder.h"

#include "core/device.h"
#include "core/physical_device.h"
#include "core/command_buffer.h"
#include "core/buffer.h"
#include "core/image.h"

namespace vulkr::gltf
{

namespace
{

std::string toStdString(const tg3_str &str)
{
	return str.data ? std::string(str.data, str.len) : std::string();
}

bool isExtensionImplemented(const std::string &extension)
{
	// Extensions implemented by this loader; add to this list as support is added
	const std::array<const char *, 5> kImplementedExtensions{
		"KHR_texture_basisu",
		"KHR_materials_pbrSpecularGlossiness",
		"KHR_materials_unlit",
		"KHR_materials_emissive_strength",
		"MSFT_texture_dds"
	};
	for (const char *implemented : kImplementedExtensions)
	{
		if (extension == implemented)
		{
			return true;
		}
	}
	return false;
}

const tg3_extension *findExtension(const tg3_extras_ext &ext, const char *name)
{
	for (uint32_t i = 0; i < ext.extensions_count; ++i)
	{
		if (tg3_str_equals_cstr(ext.extensions[i].name, name))
		{
			return &ext.extensions[i];
		}
	}
	return nullptr;
}

const tg3_value *findMember(const tg3_value &object, const char *name)
{
	if (object.type != TG3_VALUE_OBJECT)
	{
		return nullptr;
	}

	for (uint32_t i = 0; i < object.object_count; ++i)
	{
		if (tg3_str_equals_cstr(object.object_data[i].key, name))
		{
			return &object.object_data[i].value;
		}
	}
	return nullptr;
}

int32_t valueAsInt(const tg3_value *value, int32_t defaultValue)
{
	if (!value)
	{
		return defaultValue;
	}
	if (value->type == TG3_VALUE_INT)
	{
		return static_cast<int32_t>(value->int_val);
	}
	if (value->type == TG3_VALUE_REAL)
	{
		return static_cast<int32_t>(value->real_val);
	}
	return defaultValue;
}

double valueAsDouble(const tg3_value *value, double defaultValue)
{
	if (!value)
	{
		return defaultValue;
	}
	if (value->type == TG3_VALUE_REAL)
	{
		return value->real_val;
	}
	if (value->type == TG3_VALUE_INT)
	{
		return static_cast<double>(value->int_val);
	}
	return defaultValue;
}

const tg3_value *arrayElement(const tg3_value *value, uint32_t index)
{
	if (!value || value->type != TG3_VALUE_ARRAY || index >= value->array_count)
	{
		return nullptr;
	}
	return &value->array_data[index];
}

std::vector<uint8_t> decodeBase64(const char *data, size_t length)
{
	auto decode = [](char c) -> int {
		if (c >= 'A' && c <= 'Z') return c - 'A';
		if (c >= 'a' && c <= 'z') return c - 'a' + 26;
		if (c >= '0' && c <= '9') return c - '0' + 52;
		if (c == '+') return 62;
		if (c == '/') return 63;
		return -1;
	};

	std::vector<uint8_t> out;
	out.reserve(length * 3u / 4u);
	int value = 0;
	int bits = -8;
	for (size_t i = 0; i < length; ++i)
	{
		const char c = data[i];
		if (c == '=')
		{
			break;
		}
		const int digit = decode(c);
		if (digit < 0)
		{
			continue;
		}
		value = (value << 6) | digit;
		bits += 6;
		if (bits >= 0)
		{
			out.push_back(static_cast<uint8_t>((value >> bits) & 0xff));
			bits -= 8;
		}
	}
	return out;
}

bool decodeDataUri(const std::string &uri, std::vector<uint8_t> &out, std::string &mimeType)
{
	const size_t comma = uri.find(',');
	if (comma == std::string::npos)
	{
		return false;
	}

	const std::string header = uri.substr(5, comma - 5);
	const size_t semicolon = header.find(';');
	mimeType = header.substr(0, semicolon);
	const bool base64 = header.find("base64") != std::string::npos;
	const char *payload = uri.data() + comma + 1;
	const size_t payloadLength = uri.size() - comma - 1;

	if (base64)
	{
		out = decodeBase64(payload, payloadLength);
		return true;
	}

	out.clear();
	out.reserve(payloadLength);
	for (size_t i = 0; i < payloadLength; ++i)
	{
		if (payload[i] == '%' && i + 2 < payloadLength)
		{
			const auto hex = [](char c) -> int {
				if (c >= '0' && c <= '9') return c - '0';
				if (c >= 'a' && c <= 'f') return c - 'a' + 10;
				if (c >= 'A' && c <= 'F') return c - 'A' + 10;
				return -1;
			};
			const int hi = hex(payload[i + 1]);
			const int lo = hex(payload[i + 2]);
			if (hi >= 0 && lo >= 0)
			{
				out.push_back(static_cast<uint8_t>((hi << 4) | lo));
				i += 2;
				continue;
			}
		}
		out.push_back(static_cast<uint8_t>(payload[i]));
	}
	return true;
}

std::vector<uint8_t> readFile(const std::string &path)
{
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file.is_open())
	{
		LOGEANDABORT("Could not open glTF image file {}", path);
	}

	const std::streamsize size = file.tellg();
	file.seekg(0, std::ios::beg);
	std::vector<uint8_t> data(static_cast<size_t>(size));
	if (size > 0 && !file.read(reinterpret_cast<char *>(data.data()), size))
	{
		LOGEANDABORT("Could not read glTF image file {}", path);
	}
	return data;
}

struct DdsPixelFormat
{
	uint32_t size;
	uint32_t flags;
	uint32_t fourCC;
	uint32_t rgbBitCount;
	uint32_t rBitMask;
	uint32_t gBitMask;
	uint32_t bBitMask;
	uint32_t aBitMask;
};
static_assert(sizeof(DdsPixelFormat) == 32u);

struct DdsHeader
{
	uint32_t size;
	uint32_t flags;
	uint32_t height;
	uint32_t width;
	uint32_t pitchOrLinearSize;
	uint32_t depth;
	uint32_t mipMapCount;
	uint32_t reserved1[11];
	DdsPixelFormat pixelFormat;
	uint32_t caps;
	uint32_t caps2;
	uint32_t caps3;
	uint32_t caps4;
	uint32_t reserved2;
};
static_assert(sizeof(DdsHeader) == 124u);

struct DdsHeaderDx10
{
	uint32_t dxgiFormat;
	uint32_t resourceDimension;
	uint32_t miscFlag;
	uint32_t arraySize;
	uint32_t miscFlags2;
};
static_assert(sizeof(DdsHeaderDx10) == 20u);

struct DdsImageInfo
{
	uint32_t width{ 0u };
	uint32_t height{ 0u };
	uint32_t mipLevels{ 1u };
	VkFormat format{ VK_FORMAT_UNDEFINED };
	uint32_t blockBytes{ 0u };
	size_t dataOffset{ 0u };
	VkDeviceSize dataSize{ 0u };
};

VkDeviceSize ddsLevelSize(uint32_t width, uint32_t height, uint32_t blockBytes)
{
	const VkDeviceSize blocksX = std::max(1u, (width + 3u) / 4u);
	const VkDeviceSize blocksY = std::max(1u, (height + 3u) / 4u);
	return blocksX * blocksY * blockBytes;
}

/* Validate a DX10 DDS image and describe the block-compressed format and mip chain it carries. The glTF shaders decode
   sRGB in shader code, so sRGB DXGI formats are uploaded as their UNORM Vulkan equivalents like every other glTF image. */
DdsImageInfo parseDdsImage(const uint8_t *bytes, size_t byteCount, const std::string &imageName)
{
	constexpr uint32_t kFourCCDx10 = 0x30315844u; // "DX10"
	constexpr uint32_t kDdpfFourCC = 0x4u;
	constexpr uint32_t kDdsdMipMapCount = 0x20000u;
	constexpr uint32_t kTexture2dDimension = 3u;
	constexpr uint32_t kCubeMapMiscFlag = 0x4u;

	if (byteCount < sizeof(uint32_t) + sizeof(DdsHeader) + sizeof(DdsHeaderDx10))
	{
		LOGEANDABORT("DDS image {} is truncated", imageName);
	}

	DdsHeader header{};
	std::memcpy(&header, bytes + sizeof(uint32_t), sizeof(header));
	if (header.size != sizeof(DdsHeader) || header.pixelFormat.size != sizeof(DdsPixelFormat) ||
		(header.pixelFormat.flags & kDdpfFourCC) == 0u || header.pixelFormat.fourCC != kFourCCDx10)
	{
		LOGEANDABORT("DDS image {} is not a DX10 DDS", imageName);
	}

	DdsHeaderDx10 dx10{};
	std::memcpy(&dx10, bytes + sizeof(uint32_t) + sizeof(DdsHeader), sizeof(dx10));
	if (dx10.resourceDimension != kTexture2dDimension || dx10.arraySize != 1u || (dx10.miscFlag & kCubeMapMiscFlag) != 0u)
	{
		LOGEANDABORT("DDS image {} is not a single 2D texture", imageName);
	}

	DdsImageInfo info;
	switch (dx10.dxgiFormat)
	{
	case 71u: // BC1_UNORM
	case 72u: // BC1_UNORM_SRGB
		info.format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
		info.blockBytes = 8u;
		break;
	case 74u: // BC2_UNORM
	case 75u: // BC2_UNORM_SRGB
		info.format = VK_FORMAT_BC2_UNORM_BLOCK;
		info.blockBytes = 16u;
		break;
	case 77u: // BC3_UNORM
	case 78u: // BC3_UNORM_SRGB
		info.format = VK_FORMAT_BC3_UNORM_BLOCK;
		info.blockBytes = 16u;
		break;
	case 80u: // BC4_UNORM
	case 81u: // BC4_UNORM_SRGB
		info.format = VK_FORMAT_BC4_UNORM_BLOCK;
		info.blockBytes = 8u;
		break;
	case 83u: // BC5_UNORM
	case 84u: // BC5_UNORM_SRGB
		info.format = VK_FORMAT_BC5_UNORM_BLOCK;
		info.blockBytes = 16u;
		break;
	case 98u: // BC7_UNORM
	case 99u: // BC7_UNORM_SRGB
		info.format = VK_FORMAT_BC7_UNORM_BLOCK;
		info.blockBytes = 16u;
		break;
	default:
		LOGEANDABORT("DDS image {} uses unsupported DXGI format {}", imageName, dx10.dxgiFormat);
	}

	info.width = header.width;
	info.height = header.height;
	if (info.width == 0u || info.height == 0u)
	{
		LOGEANDABORT("DDS image {} has zero dimensions", imageName);
	}

	uint32_t mipLevels = 1u;
	if ((header.flags & kDdsdMipMapCount) != 0u && header.mipMapCount > 0u)
	{
		mipLevels = header.mipMapCount;
	}
	const uint32_t maxMipLevels = static_cast<uint32_t>(std::floor(std::log2(static_cast<float>(std::max(info.width, info.height))))) + 1u;
	info.mipLevels = std::min(mipLevels, maxMipLevels);

	info.dataOffset = sizeof(uint32_t) + sizeof(DdsHeader) + sizeof(DdsHeaderDx10);
	uint32_t levelWidth = info.width;
	uint32_t levelHeight = info.height;
	for (uint32_t level = 0u; level < info.mipLevels; ++level)
	{
		info.dataSize += ddsLevelSize(levelWidth, levelHeight, info.blockBytes);
		levelWidth = std::max(1u, levelWidth / 2u);
		levelHeight = std::max(1u, levelHeight / 2u);
	}
	if (byteCount - info.dataOffset < info.dataSize)
	{
		LOGEANDABORT("DDS image {} is truncated: expected {} payload bytes, found {}", imageName, info.dataSize, byteCount - info.dataOffset);
	}

	return info;
}

const uint8_t *bufferViewData(const tg3_model &model, int32_t bufferViewIndex, uint64_t &size)
{
	if (bufferViewIndex < 0 || static_cast<uint32_t>(bufferViewIndex) >= model.buffer_views_count)
	{
		return nullptr;
	}

	const tg3_buffer_view &bufferView = model.buffer_views[bufferViewIndex];
	if (bufferView.buffer < 0 || static_cast<uint32_t>(bufferView.buffer) >= model.buffers_count)
	{
		return nullptr;
	}

	const tg3_buffer &buffer = model.buffers[bufferView.buffer];
	if (!buffer.data.data || bufferView.byte_offset + bufferView.byte_length > buffer.data.count)
	{
		return nullptr;
	}

	size = bufferView.byte_length;
	return buffer.data.data + bufferView.byte_offset;
}

const uint8_t *accessorData(const tg3_model &model, const tg3_accessor &accessor)
{
	if (accessor.buffer_view < 0 || static_cast<uint32_t>(accessor.buffer_view) >= model.buffer_views_count)
	{
		return nullptr;
	}

	const tg3_buffer_view &bufferView = model.buffer_views[accessor.buffer_view];
	if (bufferView.buffer < 0 || static_cast<uint32_t>(bufferView.buffer) >= model.buffers_count)
	{
		return nullptr;
	}

	const tg3_buffer &buffer = model.buffers[bufferView.buffer];
	const uint64_t offset = bufferView.byte_offset + accessor.byte_offset;
	if (!buffer.data.data || offset > buffer.data.count)
	{
		return nullptr;
	}

	return buffer.data.data + offset;
}

int32_t accessorStride(const tg3_model &model, const tg3_accessor &accessor)
{
	const tg3_buffer_view *bufferView = accessor.buffer_view >= 0 ? &model.buffer_views[accessor.buffer_view] : nullptr;
	return tg3_accessor_byte_stride(&accessor, bufferView);
}

int32_t findAttribute(const tg3_primitive &primitive, const char *name)
{
	for (uint32_t i = 0; i < primitive.attributes_count; ++i)
	{
		if (tg3_str_equals_cstr(primitive.attributes[i].key, name))
		{
			return primitive.attributes[i].value;
		}
	}
	return -1;
}

void logGltfErrors(const tg3_error_stack &errors, const std::string &path)
{
	for (uint32_t i = 0; i < errors.count; ++i)
	{
		const tg3_error_entry &entry = errors.entries[i];
		LOGE("glTF {} [{}]: {}", path, static_cast<int>(entry.code), entry.message ? entry.message : "(no message)");
	}
}

template <typename T>
T readUnaligned(const uint8_t *data)
{
	T value;
	std::memcpy(&value, data, sizeof(T));
	return value;
}

float readFloatComponent(const uint8_t *data, int32_t componentType, bool normalized)
{
	switch (componentType)
	{
	case TG3_COMPONENT_TYPE_FLOAT:
		return readUnaligned<float>(data);
	case TG3_COMPONENT_TYPE_UNSIGNED_BYTE:
	{
		const float value = static_cast<float>(*data);
		return normalized ? value / 255.0f : value;
	}
	case TG3_COMPONENT_TYPE_BYTE:
	{
		const float value = static_cast<float>(*reinterpret_cast<const int8_t *>(data));
		return normalized ? glm::max(value / 127.0f, -1.0f) : value;
	}
	case TG3_COMPONENT_TYPE_UNSIGNED_SHORT:
	{
		const float value = static_cast<float>(readUnaligned<uint16_t>(data));
		return normalized ? value / 65535.0f : value;
	}
	case TG3_COMPONENT_TYPE_SHORT:
	{
		const float value = static_cast<float>(readUnaligned<int16_t>(data));
		return normalized ? glm::max(value / 32767.0f, -1.0f) : value;
	}
	case TG3_COMPONENT_TYPE_UNSIGNED_INT:
		return static_cast<float>(readUnaligned<uint32_t>(data));
	case TG3_COMPONENT_TYPE_INT:
		return static_cast<float>(readUnaligned<int32_t>(data));
	case TG3_COMPONENT_TYPE_DOUBLE:
		return static_cast<float>(readUnaligned<double>(data));
	default:
		return 0.0f;
	}
}

uint32_t readSparseIndex(const uint8_t *data, int32_t componentType)
{
	switch (componentType)
	{
	case TG3_COMPONENT_TYPE_UNSIGNED_BYTE:
		return *data;
	case TG3_COMPONENT_TYPE_UNSIGNED_SHORT:
		return readUnaligned<uint16_t>(data);
	case TG3_COMPONENT_TYPE_UNSIGNED_INT:
		return readUnaligned<uint32_t>(data);
	default:
		return 0;
	}
}

/*
 * A glTF accessor is either a densely packed/interleaved array or a sparse accessor:
 * a mostly-zero base array plus a short list of (index, value) replacements. This
 * reader hides both layouts behind the same per-element accessors.
 */
struct AccessorReader
{
	const uint8_t *base{ nullptr };
	int32_t baseStride{ 0 };
	const uint8_t *sparseValues{ nullptr };
	int32_t sparseValueStride{ 0 };
	std::vector<int32_t> sparseValueIndex;
	uint64_t count{ 0 };
	int32_t componentType{ 0 };
	int32_t componentCount{ 0 };
	bool normalized{ false };
	bool valid{ false };

	const uint8_t *element(size_t index) const
	{
		if (index >= count)
		{
			return nullptr;
		}
		if (!sparseValueIndex.empty())
		{
			const int32_t sparseIndex = sparseValueIndex[index];
			if (sparseIndex >= 0)
			{
				return sparseValues + static_cast<size_t>(sparseIndex) * sparseValueStride;
			}
		}
		if (base)
		{
			return base + index * static_cast<size_t>(baseStride);
		}
		return nullptr;
	}

	float readFloat(size_t index, int32_t component) const
	{
		const uint8_t *data = element(index);
		if (!data || component < 0 || component >= componentCount)
		{
			return 0.0f;
		}
		const int32_t componentSize = tg3_component_size(componentType);
		if (componentSize <= 0)
		{
			return 0.0f;
		}
		return readFloatComponent(data + component * componentSize, componentType, normalized);
	}

	glm::vec4 readVec4(size_t index) const
	{
		glm::vec4 result{ 0.0f };
		const int32_t components = std::min(componentCount, 4);
		for (int32_t component = 0; component < components; ++component)
		{
			result[component] = readFloat(index, component);
		}
		return result;
	}

	uint32_t readUnsigned(size_t index) const
	{
		return readUnsignedComponent(index, 0);
	}

	uint32_t readUnsignedComponent(size_t index, int32_t component) const
	{
		const uint8_t *data = element(index);
		if (!data || component < 0 || component >= componentCount)
		{
			return 0;
		}
		const int32_t componentSize = tg3_component_size(componentType);
		if (componentSize <= 0)
		{
			return 0;
		}
		data += component * componentSize;
		switch (componentType)
		{
		case TG3_COMPONENT_TYPE_UNSIGNED_BYTE:
			return *data;
		case TG3_COMPONENT_TYPE_UNSIGNED_SHORT:
			return readUnaligned<uint16_t>(data);
		case TG3_COMPONENT_TYPE_UNSIGNED_INT:
			return readUnaligned<uint32_t>(data);
		default:
			return 0;
		}
	}

	glm::uvec4 readJoints(size_t index) const
	{
		return glm::uvec4(
			readUnsignedComponent(index, 0),
			readUnsignedComponent(index, 1),
			readUnsignedComponent(index, 2),
			readUnsignedComponent(index, 3));
	}
};

AccessorReader makeAccessorReader(const tg3_model &model, const tg3_accessor &accessor)
{
	AccessorReader reader;
	reader.count = accessor.count;
	reader.componentType = accessor.component_type;
	reader.componentCount = tg3_num_components(accessor.type);
	reader.normalized = accessor.normalized != 0;

	if (accessor.buffer_view >= 0)
	{
		reader.base = accessorData(model, accessor);
		reader.baseStride = accessorStride(model, accessor);
	}

	if (accessor.sparse.is_sparse && accessor.sparse.count > 0)
	{
		const tg3_accessor_sparse &sparse = accessor.sparse;
		uint64_t indexDataSize = 0;
		uint64_t valueDataSize = 0;
		const uint8_t *indices = bufferViewData(model, sparse.indices.buffer_view, indexDataSize);
		const uint8_t *values = bufferViewData(model, sparse.values.buffer_view, valueDataSize);
		const int32_t indexComponentSize = tg3_component_size(sparse.indices.component_type);
		const int32_t valueComponentSize = tg3_component_size(accessor.component_type);
		const int32_t valueStride = valueComponentSize * reader.componentCount;

		if (indices && values && indexComponentSize > 0 && valueStride > 0)
		{
			indices += sparse.indices.byte_offset;
			values += sparse.values.byte_offset;
			reader.sparseValues = values;
			reader.sparseValueStride = valueStride;
			reader.sparseValueIndex.assign(static_cast<size_t>(accessor.count), -1);

			for (uint32_t sparseIndex = 0; sparseIndex < static_cast<uint32_t>(sparse.count); ++sparseIndex)
			{
				const uint32_t targetIndex = readSparseIndex(indices + sparseIndex * indexComponentSize, sparse.indices.component_type);
				if (targetIndex < accessor.count)
				{
					reader.sparseValueIndex[targetIndex] = static_cast<int32_t>(sparseIndex);
				}
			}
		}
	}

	reader.valid = reader.componentType > 0 && reader.componentCount > 0 && (reader.base != nullptr || reader.sparseValues != nullptr);
	return reader;
}

} // namespace

/**
* Finish command buffer recording and submit it to a queue
*
* @param device: The device that's running vulkan
* @param commandBuffer: Command buffer to flush
* @param queue: Queue to submit the command buffer to
*
* @note The queue that the command buffer is submitted to must be from the same family index as the pool it was allocated from
* @note Uses a fence to ensure command buffer has finished executing
*/
void flushCommandBuffer(vulkr::Device *device, vulkr::CommandBuffer *commandBuffer, VkQueue queue)
{
	VK_CHECK(vkEndCommandBuffer(commandBuffer->getHandle()));

	VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	commandBufferSubmitInfo.pNext = nullptr;
	commandBufferSubmitInfo.commandBuffer = commandBuffer->getHandle();
	commandBufferSubmitInfo.deviceMask = 0u;

	VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.waitSemaphoreInfoCount = 0u;
	submitInfo.pWaitSemaphoreInfos = nullptr;
	submitInfo.commandBufferInfoCount = 1u;
	submitInfo.pCommandBufferInfos = &commandBufferSubmitInfo;
	submitInfo.signalSemaphoreInfoCount = 0u;
	submitInfo.pSignalSemaphoreInfos = nullptr;

	VK_CHECK(vkQueueSubmit2KHR(queue, 1u, &submitInfo, VK_NULL_HANDLE));
	vkQueueWaitIdle(queue);
}

// Bounding box

BoundingBox::BoundingBox()
{
};

BoundingBox::BoundingBox(glm::vec3 min, glm::vec3 max) : min(min), max(max)
{
};

BoundingBox BoundingBox::getAABB(glm::mat4 m)
{
	glm::vec3 min = glm::vec3(m[3]);
	glm::vec3 max = min;
	glm::vec3 v0, v1;

	glm::vec3 right = glm::vec3(m[0]);
	v0 = right * this->min.x;
	v1 = right * this->max.x;
	min += glm::min(v0, v1);
	max += glm::max(v0, v1);

	glm::vec3 up = glm::vec3(m[1]);
	v0 = up * this->min.y;
	v1 = up * this->max.y;
	min += glm::min(v0, v1);
	max += glm::max(v0, v1);

	glm::vec3 back = glm::vec3(m[2]);
	v0 = back * this->min.z;
	v1 = back * this->max.z;
	min += glm::min(v0, v1);
	max += glm::max(v0, v1);

	return BoundingBox(min, max);
}

// Texture
void Texture::updateDescriptor()
{
	descriptor.sampler = sampler;
	descriptor.imageView = view;
	descriptor.imageLayout = imageLayout;
}

void Texture::destroy()
{
	vkDestroyImageView(device->getHandle(), view, nullptr);
	vmaDestroyImage(device->getMemoryAllocator(), image, allocation);
	vkDestroySampler(device->getHandle(), sampler, nullptr);
}

// Loads the image for this texture. Supports both glTF's web formats (jpg, png, embedded and external files) as well as external KTX2 files with basis universal texture compression
void Texture::fromImage(const tg3_image &gltfImage, const tg3_model &model, std::string path, TextureSampler textureSampler, vulkr::Device *device, vulkr::CommandPool *commandPool, VkQueue copyQueue)
{
	std::unique_ptr<CommandBuffer> copyCommandBuffer = std::make_unique<CommandBuffer>(*commandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
	copyCommandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	this->device = device;

	std::vector<uint8_t> ownedBytes;
	const uint8_t *bytes = nullptr;
	size_t byteCount = 0;
	const std::string uri = toStdString(gltfImage.uri);
	std::string mimeType = toStdString(gltfImage.mime_type);
	const std::string imageName = toStdString(gltfImage.name).empty() ? uri : toStdString(gltfImage.name);
	const auto endsWith = [](const std::string &value, const char *suffix) {
		const size_t length = std::strlen(suffix);
		return value.size() >= length && value.compare(value.size() - length, length, suffix) == 0;
	};

	if (gltfImage.buffer_view >= 0)
	{
		uint64_t bufferSize = 0;
		bytes = bufferViewData(model, gltfImage.buffer_view, bufferSize);
		byteCount = static_cast<size_t>(bufferSize);
	}
	else if (!uri.empty())
	{
		if (tg3_is_data_uri(uri.data(), static_cast<uint32_t>(uri.size())))
		{
			if (!decodeDataUri(uri, ownedBytes, mimeType))
			{
				LOGEANDABORT("Could not decode the data URI for glTF image {}", imageName);
			}
		}
		else
		{
			ownedBytes = readFile(path.empty() ? uri : path + "/" + uri);
			if (mimeType.empty())
			{
				if (endsWith(uri, ".ktx2")) mimeType = "image/ktx2";
				else if (endsWith(uri, ".png")) mimeType = "image/png";
				else if (endsWith(uri, ".jpg") || endsWith(uri, ".jpeg")) mimeType = "image/jpeg";
			}
		}
		bytes = ownedBytes.data();
		byteCount = ownedBytes.size();
	}

	if (!bytes || byteCount == 0)
	{
		LOGEANDABORT("Could not resolve the data for glTF image {}", imageName);
	}

	const bool isKtx2 = mimeType == "image/ktx2" || endsWith(uri, ".ktx2");
	const bool isDds = byteCount >= sizeof(uint32_t) && std::memcmp(bytes, "DDS ", sizeof(uint32_t)) == 0;

	VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;

	auto createSamplerAndView = [&]() {
		imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

		VkSamplerCreateInfo samplerInfo{};
		samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
		samplerInfo.magFilter = textureSampler.magFilter;
		samplerInfo.minFilter = textureSampler.minFilter;
		samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
		samplerInfo.addressModeU = textureSampler.addressModeU;
		samplerInfo.addressModeV = textureSampler.addressModeV;
		samplerInfo.addressModeW = textureSampler.addressModeW;
		samplerInfo.compareOp = VK_COMPARE_OP_NEVER;
		samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
		samplerInfo.maxAnisotropy = 1.0;
		samplerInfo.anisotropyEnable = VK_FALSE;
		samplerInfo.maxLod = (float)mipLevels;
		samplerInfo.maxAnisotropy = 8.0f;
		samplerInfo.anisotropyEnable = VK_TRUE;
		VK_CHECK(vkCreateSampler(device->getHandle(), &samplerInfo, nullptr, &sampler));

		VkImageViewCreateInfo viewInfo{};
		viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		viewInfo.image = image;
		viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
		viewInfo.format = format;
		viewInfo.components = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A };
		viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		viewInfo.subresourceRange.layerCount = 1;
		viewInfo.subresourceRange.levelCount = mipLevels;
		VK_CHECK(vkCreateImageView(device->getHandle(), &viewInfo, nullptr, &view));

		descriptor.sampler = sampler;
		descriptor.imageView = view;
		descriptor.imageLayout = imageLayout;
	};

	if (isKtx2)
	{
		// Image is KTX2 using basis universal compression. Those images need to be loaded from disk and will be transcoded to a native GPU format

		basist::ktx2_transcoder ktxTranscoder;
		bool success = ktxTranscoder.init(bytes, static_cast<uint32_t>(byteCount));
		if (!success)
		{
			LOGEANDABORT("Could not initialize the ktx2 transcoder for glTF image {}", imageName);
		}

		// Select target format based on device features (use uncompressed if none supported)
		auto targetFormat = basist::transcoder_texture_format::cTFRGBA32;

		auto formatSupported = [device](VkFormat format) {
			VkFormatProperties formatProperties;
			vkGetPhysicalDeviceFormatProperties(device->getPhysicalDevice().getHandle(), format, &formatProperties);
			return ((formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) && (formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT));
			};

		if (device->getPhysicalDevice().getFeatures().textureCompressionBC)
		{
			// BC7 is the preferred block compression if available
			if (formatSupported(VK_FORMAT_BC7_UNORM_BLOCK))
			{
				targetFormat = basist::transcoder_texture_format::cTFBC7_RGBA;
				format = VK_FORMAT_BC7_UNORM_BLOCK;
			}
			else
			{
				if (formatSupported(VK_FORMAT_BC3_SRGB_BLOCK))
				{
					targetFormat = basist::transcoder_texture_format::cTFBC3_RGBA;
					format = VK_FORMAT_BC3_SRGB_BLOCK;
				}
			}
		}
		// Adaptive scalable texture compression
		if (device->getPhysicalDevice().getFeatures().textureCompressionASTC_LDR)
		{
			if (formatSupported(VK_FORMAT_ASTC_4x4_SRGB_BLOCK))
			{
				targetFormat = basist::transcoder_texture_format::cTFASTC_4x4_RGBA;
				format = VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
			}
		}
		// Ericsson texture compression
		if (device->getPhysicalDevice().getFeatures().textureCompressionETC2)
		{
			if (formatSupported(VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK))
			{
				targetFormat = basist::transcoder_texture_format::cTFETC2_RGBA;
				format = VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK;
			}
		}

		// @todo PowerVR texture compression support needs to be checked via an extension (VK_IMG_FORMAT_PVRTC_EXTENSION_NAME)

		const bool targetFormatIsUncompressed = basist::basis_transcoder_format_is_uncompressed(targetFormat);

		std::vector<basist::ktx2_image_level_info> levelInfos(ktxTranscoder.get_levels());
		mipLevels = ktxTranscoder.get_levels();

		// Query image level information that we need later on for several calculations
		// We only support 2D images (no cube maps or layered images)
		for (uint32_t i = 0; i < mipLevels; i++)
		{
			ktxTranscoder.get_image_level_info(levelInfos[i], i, 0, 0);
		}

		width = levelInfos[0].m_orig_width;
		height = levelInfos[0].m_orig_height;

		VkMemoryAllocateInfo memAllocInfo{};
		memAllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		VkMemoryRequirements memReqs{};

		// Create one staging buffer large enough to hold all uncompressed image levels
		const uint32_t bytesPerBlockOrPixel = basist::basis_get_bytes_per_block_or_pixel(targetFormat);
		uint32_t numBlocksOrPixels = 0;
		VkDeviceSize totalBufferSize = 0;
		for (uint32_t i = 0; i < mipLevels; i++)
		{
			// Size calculations differ for compressed/uncompressed formats
			numBlocksOrPixels = targetFormatIsUncompressed ? levelInfos[i].m_orig_width * levelInfos[i].m_orig_height : levelInfos[i].m_total_blocks;
			totalBufferSize += numBlocksOrPixels * bytesPerBlockOrPixel;
		}

		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = totalBufferSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

		std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

		unsigned char *buffer = new unsigned char[totalBufferSize];
		unsigned char *bufferPtr = &buffer[0];

		success = ktxTranscoder.start_transcoding();
		if (!success)
		{
			LOGEANDABORT("Could not start transcoding for glTF image {}", imageName);
		}

		// Transcode all mip levels into the staging buffer
		for (uint32_t i = 0; i < mipLevels; i++)
		{
			// Size calculations differ for compressed/uncompressed formats
			numBlocksOrPixels = targetFormatIsUncompressed ? levelInfos[i].m_orig_width * levelInfos[i].m_orig_height : levelInfos[i].m_total_blocks;
			uint32_t outputSize = numBlocksOrPixels * bytesPerBlockOrPixel;
			if (!ktxTranscoder.transcode_image_level(i, 0, 0, bufferPtr, numBlocksOrPixels, targetFormat, 0))
			{
				LOGEANDABORT("Could not transcode the requested glTF image {}", imageName);
			}
			bufferPtr += outputSize;
		}

		stagingBuffer->update(buffer, totalBufferSize);

		VkImageCreateInfo imageCreateInfo{};
		imageCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageCreateInfo.imageType = VK_IMAGE_TYPE_2D;
		imageCreateInfo.format = format;
		imageCreateInfo.mipLevels = mipLevels;
		imageCreateInfo.arrayLayers = 1;
		imageCreateInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageCreateInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
		imageCreateInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
		imageCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		imageCreateInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		imageCreateInfo.extent = { width, height, 1 };
		imageCreateInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

		VmaAllocationCreateInfo allocationInfo{};
		allocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
		if (VMA_MEMORY_USAGE_GPU_ONLY & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)
		{
			allocationInfo.preferredFlags = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
		}
		VK_CHECK(vmaCreateImage(device->getMemoryAllocator(), &imageCreateInfo, &allocationInfo, &image, &allocation, nullptr));

		VkImageSubresourceRange subresourceRange = {};
		subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		subresourceRange.levelCount = mipLevels;
		subresourceRange.layerCount = 1;

		{
			VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			imageMemoryBarrier.pNext = nullptr;
			imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_NONE;
			imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.image = image;
			imageMemoryBarrier.subresourceRange = subresourceRange;

			VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dependencyInfo.pNext = nullptr;
			dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			dependencyInfo.memoryBarrierCount = 0u;
			dependencyInfo.pMemoryBarriers = nullptr;
			dependencyInfo.bufferMemoryBarrierCount = 0u;
			dependencyInfo.pBufferMemoryBarriers = nullptr;
			dependencyInfo.imageMemoryBarrierCount = 1u;
			dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
			vkCmdPipelineBarrier2KHR(copyCommandBuffer->getHandle(), &dependencyInfo);
		}

		// Transcode and copy all image levels
		VkDeviceSize bufferOffset = 0;
		for (uint32_t i = 0; i < mipLevels; i++)
		{
			// Size calculations differ for compressed/uncompressed formats
			numBlocksOrPixels = targetFormatIsUncompressed ? levelInfos[i].m_orig_width * levelInfos[i].m_orig_height : levelInfos[i].m_total_blocks;
			uint32_t outputSize = numBlocksOrPixels * bytesPerBlockOrPixel;

			VkBufferImageCopy bufferCopyRegion = {};
			bufferCopyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			bufferCopyRegion.imageSubresource.mipLevel = i;
			bufferCopyRegion.imageSubresource.baseArrayLayer = 0;
			bufferCopyRegion.imageSubresource.layerCount = 1;
			bufferCopyRegion.imageExtent.width = levelInfos[i].m_orig_width;
			bufferCopyRegion.imageExtent.height = levelInfos[i].m_orig_height;
			bufferCopyRegion.imageExtent.depth = 1;
			bufferCopyRegion.bufferOffset = bufferOffset;

			vkCmdCopyBufferToImage(copyCommandBuffer->getHandle(), stagingBuffer->getHandle(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bufferCopyRegion);

			bufferOffset += outputSize;
		}

		{
			VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			imageMemoryBarrier.pNext = nullptr;
			imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.image = image;
			imageMemoryBarrier.subresourceRange = subresourceRange;

			VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dependencyInfo.pNext = nullptr;
			dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			dependencyInfo.memoryBarrierCount = 0u;
			dependencyInfo.pMemoryBarriers = nullptr;
			dependencyInfo.bufferMemoryBarrierCount = 0u;
			dependencyInfo.pBufferMemoryBarriers = nullptr;
			dependencyInfo.imageMemoryBarrierCount = 1u;
			dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
			vkCmdPipelineBarrier2KHR(copyCommandBuffer->getHandle(), &dependencyInfo);
		}

		flushCommandBuffer(device, copyCommandBuffer.get(), copyQueue);
		copyCommandBuffer.reset();

		stagingBuffer.reset();

		delete[] buffer;

		createSamplerAndView();
	}
	else if (isDds)
	{
		// DDS images carry GPU-compressed texel data and a full mip chain, so they are copied straight to a block-compressed
		// image instead of being decoded on the CPU
		const DdsImageInfo dds = parseDdsImage(bytes, byteCount, imageName);
		format = dds.format;
		width = dds.width;
		height = dds.height;
		mipLevels = dds.mipLevels;

		VkFormatProperties formatProperties;
		vkGetPhysicalDeviceFormatProperties(device->getPhysicalDevice().getHandle(), format, &formatProperties);
		const VkFormatFeatureFlags requiredFeatures = VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
		if (!device->getPhysicalDevice().getFeatures().textureCompressionBC ||
			(formatProperties.optimalTilingFeatures & requiredFeatures) != requiredFeatures)
		{
			LOGEANDABORT("The device cannot sample the block-compressed format {} required by glTF DDS image {}", static_cast<int>(format),
				imageName);
		}

		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = dds.dataSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

		std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
		stagingBuffer->update(bytes + dds.dataOffset, dds.dataSize);

		VkImageCreateInfo imageCreateInfo{};
		imageCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageCreateInfo.imageType = VK_IMAGE_TYPE_2D;
		imageCreateInfo.format = format;
		imageCreateInfo.mipLevels = mipLevels;
		imageCreateInfo.arrayLayers = 1;
		imageCreateInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageCreateInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
		imageCreateInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
		imageCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		imageCreateInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		imageCreateInfo.extent = { width, height, 1 };

		VmaAllocationCreateInfo allocationInfo{};
		allocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
		VK_CHECK(vmaCreateImage(device->getMemoryAllocator(), &imageCreateInfo, &allocationInfo, &image, &allocation, nullptr));

		VkImageSubresourceRange subresourceRange{};
		subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		subresourceRange.levelCount = mipLevels;
		subresourceRange.layerCount = 1;

		{
			VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			imageMemoryBarrier.pNext = nullptr;
			imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_NONE;
			imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.image = image;
			imageMemoryBarrier.subresourceRange = subresourceRange;

			VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dependencyInfo.pNext = nullptr;
			dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			dependencyInfo.imageMemoryBarrierCount = 1u;
			dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
			vkCmdPipelineBarrier2KHR(copyCommandBuffer->getHandle(), &dependencyInfo);
		}

		VkDeviceSize bufferOffset = 0;
		uint32_t levelWidth = width;
		uint32_t levelHeight = height;
		for (uint32_t level = 0u; level < mipLevels; ++level)
		{
			const VkBufferImageCopy bufferCopyRegion{
				.bufferOffset = bufferOffset,
				.bufferRowLength = 0u,
				.bufferImageHeight = 0u,
				.imageSubresource = {
					.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
					.mipLevel = level,
					.baseArrayLayer = 0u,
					.layerCount = 1u,
				},
				.imageOffset = { 0, 0, 0 },
				.imageExtent = { levelWidth, levelHeight, 1u },
			};
			vkCmdCopyBufferToImage(copyCommandBuffer->getHandle(), stagingBuffer->getHandle(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
				&bufferCopyRegion);

			bufferOffset += ddsLevelSize(levelWidth, levelHeight, dds.blockBytes);
			levelWidth = std::max(1u, levelWidth / 2u);
			levelHeight = std::max(1u, levelHeight / 2u);
		}

		{
			VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			imageMemoryBarrier.pNext = nullptr;
			imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
			imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.image = image;
			imageMemoryBarrier.subresourceRange = subresourceRange;

			VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dependencyInfo.pNext = nullptr;
			dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			dependencyInfo.imageMemoryBarrierCount = 1u;
			dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
			vkCmdPipelineBarrier2KHR(copyCommandBuffer->getHandle(), &dependencyInfo);
		}

		flushCommandBuffer(device, copyCommandBuffer.get(), copyQueue);
		copyCommandBuffer.reset();

		stagingBuffer.reset();

		createSamplerAndView();
	}
	else
	{
		// PNG/JPEG images are decoded to RGBA8 or RGBA16 with stb_image.
		int imageWidth = 0;
		int imageHeight = 0;
		int channels = 0;
		unsigned char *pixels = nullptr;
		bool is16Bit = false;

		if (stbi_is_16_bit_from_memory(bytes, static_cast<int>(byteCount)))
		{
			is16Bit = true;
			pixels = reinterpret_cast<unsigned char *>(stbi_load_16_from_memory(bytes, static_cast<int>(byteCount), &imageWidth, &imageHeight, &channels, 4));
			format = VK_FORMAT_R16G16B16A16_UNORM;
		}
		else
		{
			pixels = stbi_load_from_memory(bytes, static_cast<int>(byteCount), &imageWidth, &imageHeight, &channels, 4);
			format = VK_FORMAT_R8G8B8A8_UNORM;
		}

		if (!pixels)
		{
			LOGEANDABORT("Could not decode glTF image {}", imageName);
		}

		width = static_cast<uint32_t>(imageWidth);
		height = static_cast<uint32_t>(imageHeight);
		mipLevels = static_cast<uint32_t>(floor(log2(std::max(width, height))) + 1.0);

		const VkDeviceSize bufferSize = static_cast<VkDeviceSize>(width) * height * (is16Bit ? 8u : 4u);

		VkFormatProperties formatProperties;
		vkGetPhysicalDeviceFormatProperties(device->getPhysicalDevice().getHandle(), format, &formatProperties);
		assert(formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT);
		assert(formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);


		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = bufferSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

		std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

		stagingBuffer->update(pixels, bufferSize);
		stbi_image_free(pixels);

		VkImageCreateInfo imageCreateInfo{};
		imageCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageCreateInfo.imageType = VK_IMAGE_TYPE_2D;
		imageCreateInfo.format = format;
		imageCreateInfo.mipLevels = mipLevels;
		imageCreateInfo.arrayLayers = 1;
		imageCreateInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageCreateInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
		imageCreateInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
		imageCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		imageCreateInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		imageCreateInfo.extent = { width, height, 1 };
		imageCreateInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

		VmaAllocationCreateInfo allocationInfo{};
		allocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
		if (VMA_MEMORY_USAGE_GPU_ONLY & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)
		{
			allocationInfo.preferredFlags = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
		}
		VK_CHECK(vmaCreateImage(device->getMemoryAllocator(), &imageCreateInfo, &allocationInfo, &image, &allocation, nullptr));

		VkImageSubresourceRange subresourceRange = {};
		subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		subresourceRange.levelCount = 1;
		subresourceRange.layerCount = 1;

		{
			VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			imageMemoryBarrier.pNext = nullptr;
			imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_NONE;
			imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.image = image;
			imageMemoryBarrier.subresourceRange = subresourceRange;

			VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dependencyInfo.pNext = nullptr;
			dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			dependencyInfo.memoryBarrierCount = 0u;
			dependencyInfo.pMemoryBarriers = nullptr;
			dependencyInfo.bufferMemoryBarrierCount = 0u;
			dependencyInfo.pBufferMemoryBarriers = nullptr;
			dependencyInfo.imageMemoryBarrierCount = 1u;
			dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
			vkCmdPipelineBarrier2KHR(copyCommandBuffer->getHandle(), &dependencyInfo);
		}

		VkBufferImageCopy bufferCopyRegion = {};
		bufferCopyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		bufferCopyRegion.imageSubresource.mipLevel = 0;
		bufferCopyRegion.imageSubresource.baseArrayLayer = 0;
		bufferCopyRegion.imageSubresource.layerCount = 1;
		bufferCopyRegion.imageExtent.width = width;
		bufferCopyRegion.imageExtent.height = height;
		bufferCopyRegion.imageExtent.depth = 1;

		vkCmdCopyBufferToImage(copyCommandBuffer->getHandle(), stagingBuffer->getHandle(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bufferCopyRegion);

		{
			VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			imageMemoryBarrier.pNext = nullptr;
			imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.image = image;
			imageMemoryBarrier.subresourceRange = subresourceRange;

			VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dependencyInfo.pNext = nullptr;
			dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			dependencyInfo.memoryBarrierCount = 0u;
			dependencyInfo.pMemoryBarriers = nullptr;
			dependencyInfo.bufferMemoryBarrierCount = 0u;
			dependencyInfo.pBufferMemoryBarriers = nullptr;
			dependencyInfo.imageMemoryBarrierCount = 1u;
			dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
			vkCmdPipelineBarrier2KHR(copyCommandBuffer->getHandle(), &dependencyInfo);
		}

		flushCommandBuffer(device, copyCommandBuffer.get(), copyQueue);
		copyCommandBuffer.reset();

		stagingBuffer.reset();

		// Generate the mip chain (glTF uses jpg and png, so we need to create this manually)
		std::unique_ptr<CommandBuffer> blitCommandBuffer = std::make_unique<CommandBuffer>(*commandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		blitCommandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
		for (uint32_t i = 1; i < mipLevels; i++)
		{
			VkImageBlit2 imageBlit{ VK_STRUCTURE_TYPE_IMAGE_BLIT_2 };
			imageBlit.pNext = nullptr;

			imageBlit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			imageBlit.srcSubresource.layerCount = 1;
			imageBlit.srcSubresource.mipLevel = i - 1;
			imageBlit.srcOffsets[1].x = int32_t(width >> (i - 1));
			imageBlit.srcOffsets[1].y = int32_t(height >> (i - 1));
			imageBlit.srcOffsets[1].z = 1;

			imageBlit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			imageBlit.dstSubresource.layerCount = 1;
			imageBlit.dstSubresource.mipLevel = i;
			imageBlit.dstOffsets[1].x = int32_t(width >> i);
			imageBlit.dstOffsets[1].y = int32_t(height >> i);
			imageBlit.dstOffsets[1].z = 1;

			VkImageSubresourceRange mipSubRange = {};
			mipSubRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			mipSubRange.baseMipLevel = i;
			mipSubRange.levelCount = 1;
			mipSubRange.layerCount = 1;

			{
				VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
				imageMemoryBarrier.pNext = nullptr;
				imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
				imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_NONE;
				imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
				imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
				imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				imageMemoryBarrier.image = image;
				imageMemoryBarrier.subresourceRange = mipSubRange; // That we're transitioning this for the specified mips level

				VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
				dependencyInfo.pNext = nullptr;
				dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
				dependencyInfo.memoryBarrierCount = 0u;
				dependencyInfo.pMemoryBarriers = nullptr;
				dependencyInfo.bufferMemoryBarrierCount = 0u;
				dependencyInfo.pBufferMemoryBarriers = nullptr;
				dependencyInfo.imageMemoryBarrierCount = 1u;
				dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
				vkCmdPipelineBarrier2KHR(blitCommandBuffer->getHandle(), &dependencyInfo);
			}


			VkBlitImageInfo2 blitImageInfo{ VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2 };
			blitImageInfo.pNext = nullptr;
			blitImageInfo.srcImage = image;
			blitImageInfo.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			blitImageInfo.dstImage = image;
			blitImageInfo.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			blitImageInfo.regionCount = 1u;
			blitImageInfo.pRegions = &imageBlit;
			blitImageInfo.filter = VK_FILTER_LINEAR;
			vkCmdBlitImage2(blitCommandBuffer->getHandle(), &blitImageInfo);

			{
				VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
				imageMemoryBarrier.pNext = nullptr;
				imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
				imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
				imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				imageMemoryBarrier.image = image;
				imageMemoryBarrier.subresourceRange = mipSubRange;

				VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
				dependencyInfo.pNext = nullptr;
				dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
				dependencyInfo.memoryBarrierCount = 0u;
				dependencyInfo.pMemoryBarriers = nullptr;
				dependencyInfo.bufferMemoryBarrierCount = 0u;
				dependencyInfo.pBufferMemoryBarriers = nullptr;
				dependencyInfo.imageMemoryBarrierCount = 1u;
				dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
				vkCmdPipelineBarrier2KHR(blitCommandBuffer->getHandle(), &dependencyInfo);
			}
		}

		subresourceRange.levelCount = mipLevels;
		imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

		{
			VkImageMemoryBarrier2 imageMemoryBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			imageMemoryBarrier.pNext = nullptr;
			imageMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT; // The mip chain was last read by the blit
			imageMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			imageMemoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
			imageMemoryBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			imageMemoryBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			imageMemoryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			imageMemoryBarrier.image = image;
			imageMemoryBarrier.subresourceRange = subresourceRange;

			VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dependencyInfo.pNext = nullptr;
			dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			dependencyInfo.memoryBarrierCount = 0u;
			dependencyInfo.pMemoryBarriers = nullptr;
			dependencyInfo.bufferMemoryBarrierCount = 0u;
			dependencyInfo.pBufferMemoryBarriers = nullptr;
			dependencyInfo.imageMemoryBarrierCount = 1u;
			dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
			vkCmdPipelineBarrier2KHR(blitCommandBuffer->getHandle(), &dependencyInfo);
		}

		flushCommandBuffer(device, blitCommandBuffer.get(), copyQueue);
		blitCommandBuffer.reset();

		createSamplerAndView();
	}
}

// Primitive
Primitive::Primitive(uint32_t firstIndex, uint32_t indexCount, uint32_t firstVertex, uint32_t vertexCount, Material &material) : firstIndex(firstIndex), indexCount(indexCount), firstVertex(firstVertex), vertexCount(vertexCount), material(material)
{
	hasIndices = indexCount > 0;
};

void Primitive::setBoundingBox(glm::vec3 min, glm::vec3 max)
{
	bb.min = min;
	bb.max = max;
	bb.valid = true;
}

// Mesh
Mesh::Mesh(vulkr::Device *device, glm::mat4 matrix, uint32_t framesInFlight)
{
	this->device = device;
	this->uniformBlock.matrix = matrix;

	VkDeviceSize bufferSize{ sizeof(uniformBlock) };

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = bufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	uniformBuffer.buffers.resize(framesInFlight);
	uniformBuffer.descriptors.resize(framesInFlight);
	uniformBuffer.descriptorSets.resize(framesInFlight, VK_NULL_HANDLE);

	for (uint32_t frame = 0; frame < framesInFlight; ++frame)
	{
		uniformBuffer.buffers[frame] = std::make_unique<vulkr::Buffer>(*device, bufferInfo, memoryInfo);
		uniformBuffer.buffers[frame]->update(&uniformBlock, bufferSize);
		uniformBuffer.descriptors[frame] = { uniformBuffer.buffers[frame]->getHandle(), 0, sizeof(uniformBlock) };
	}
};

Mesh::~Mesh()
{
	uniformBuffer.buffers.clear();
	for (Primitive *p : primitives)
	{
		delete p;
	}
}

void Mesh::setBoundingBox(glm::vec3 min, glm::vec3 max)
{
	bb.min = min;
	bb.max = max;
	bb.valid = true;
}

// Node
glm::mat4 Node::localMatrix()
{
	if (!useCachedMatrix)
	{
		cachedLocalMatrix = glm::translate(glm::mat4(1.0f), translation) * glm::mat4(rotation) * glm::scale(glm::mat4(1.0f), scale) * matrix;
	};
	return cachedLocalMatrix;
}

glm::mat4 Node::getMatrix()
{
	// Use a simple caching algorithm to avoid having to recalculate matrices to often while traversing the node hierarchy
	if (!useCachedMatrix)
	{
		glm::mat4 m = localMatrix();
		vulkr::gltf::Node *p = parent;
		while (p)
		{
			m = p->localMatrix() * m;
			p = p->parent;
		}
		cachedMatrix = m;
		useCachedMatrix = true;
		return m;
	}
	else
	{
		return cachedMatrix;
	}
}

void Node::update(uint32_t frameIndex)
{
	useCachedMatrix = false;
	if (mesh)
	{
		glm::mat4 m = getMatrix();
		if (skin)
		{
			mesh->uniformBlock.matrix = m;
			// Update join matrices
			glm::mat4 inverseTransform = glm::inverse(m);
			size_t numJoints = std::min((uint32_t)skin->joints.size(), MAX_NUM_JOINTS);
			for (size_t i = 0; i < numJoints; i++)
			{
				vulkr::gltf::Node *jointNode = skin->joints[i];
				glm::mat4 jointMat = jointNode->getMatrix() * skin->inverseBindMatrices[i];
				jointMat = inverseTransform * jointMat;
				mesh->uniformBlock.jointMatrix[i] = jointMat;
			}
			mesh->uniformBlock.jointcount = static_cast<uint32_t>(numJoints);
			mesh->uniformBuffer.buffers[frameIndex]->update(&mesh->uniformBlock, sizeof(mesh->uniformBlock));
		}
		else
		{
			mesh->uniformBlock.matrix = m;
			mesh->uniformBuffer.buffers[frameIndex]->update(&m, sizeof(m));

			if (mesh->uniformBlock.morphTargetCount > 0)
			{
				const size_t morphWeightOffset = reinterpret_cast<const uint8_t *>(&mesh->uniformBlock.morphWeights) - reinterpret_cast<const uint8_t *>(&mesh->uniformBlock);
				mesh->uniformBuffer.buffers[frameIndex]->update(mesh->uniformBlock.morphWeights, sizeof(mesh->uniformBlock.morphWeights), morphWeightOffset);
			}
		}
	}

	for (auto &child : children)
	{
		child->update(frameIndex);
	}
}

Node::~Node()
{
	if (mesh)
	{
		delete mesh;
	}
	for (auto &child : children)
	{
		delete child;
	}
}

// AnimationSampler

// Cube spline interpolation function used for translate/scale/rotate with cubic spline animation samples
// Details on how this works can be found in the specs https://github.com/KhronosGroup/glTF/tree/master/specification/2.0#appendix-c-spline-interpolation
glm::vec4 AnimationSampler::cubicSplineInterpolation(size_t index, float time, uint32_t stride)
{
	float delta = inputs[index + 1] - inputs[index];
	float t = (time - inputs[index]) / delta;
	const size_t current = index * stride * 3;
	const size_t next = (index + 1) * stride * 3;
	const size_t A = 0;
	const size_t V = stride * 1;
	const size_t B = stride * 2;

	float t2 = powf(t, 2);
	float t3 = powf(t, 3);
	glm::vec4 pt{ 0.0f };
	for (uint32_t i = 0; i < stride; i++)
	{
		float p0 = outputs[current + i + V];			// starting point at t = 0
		float m0 = delta * outputs[current + i + A];	// scaled starting tangent at t = 0
		float p1 = outputs[next + i + V];				// ending point at t = 1
		float m1 = delta * outputs[next + i + B];		// scaled ending tangent at t = 1
		pt[i] = ((2.f * t3 - 3.f * t2 + 1.f) * p0) + ((t3 - 2.f * t2 + t) * m0) + ((-2.f * t3 + 3.f * t2) * p1) + ((t3 - t2) * m0);
	}
	return pt;
}

// Calculates the translation of this sampler for the given node at a given time point depending on the interpolation type
void AnimationSampler::translate(size_t index, float time, vulkr::gltf::Node *node)
{
	switch (interpolation)
	{
	case AnimationSampler::InterpolationType::LINEAR:
	{
		float u = std::max(0.0f, time - inputs[index]) / (inputs[index + 1] - inputs[index]);
		node->translation = glm::mix(outputsVec4[index], outputsVec4[index + 1], u);
		break;
	}
	case AnimationSampler::InterpolationType::STEP:
	{
		node->translation = outputsVec4[index];
		break;
	}
	case AnimationSampler::InterpolationType::CUBICSPLINE:
	{
		node->translation = cubicSplineInterpolation(index, time, 3);
		break;
	}
	}
}

// Calculates the scale of this sampler for the given node at a given time point depending on the interpolation type
void AnimationSampler::scale(size_t index, float time, vulkr::gltf::Node *node)
{
	switch (interpolation)
	{
	case AnimationSampler::InterpolationType::LINEAR:
	{
		float u = std::max(0.0f, time - inputs[index]) / (inputs[index + 1] - inputs[index]);
		node->scale = glm::mix(outputsVec4[index], outputsVec4[index + 1], u);
		break;
	}
	case AnimationSampler::InterpolationType::STEP:
	{
		node->scale = outputsVec4[index];
		break;
	}
	case AnimationSampler::InterpolationType::CUBICSPLINE:
	{
		node->scale = cubicSplineInterpolation(index, time, 3);
		break;
	}
	}
}

// Calculates the rotation of this sampler for the given node at a given time point depending on the interpolation type
void AnimationSampler::rotate(size_t index, float time, vulkr::gltf::Node *node)
{
	switch (interpolation)
	{
	case AnimationSampler::InterpolationType::LINEAR:
	{
		float u = std::max(0.0f, time - inputs[index]) / (inputs[index + 1] - inputs[index]);
		glm::quat q1;
		q1.x = outputsVec4[index].x;
		q1.y = outputsVec4[index].y;
		q1.z = outputsVec4[index].z;
		q1.w = outputsVec4[index].w;
		glm::quat q2;
		q2.x = outputsVec4[index + 1].x;
		q2.y = outputsVec4[index + 1].y;
		q2.z = outputsVec4[index + 1].z;
		q2.w = outputsVec4[index + 1].w;
		node->rotation = glm::normalize(glm::slerp(q1, q2, u));
		break;
	}
	case AnimationSampler::InterpolationType::STEP:
	{
		glm::quat q1;
		q1.x = outputsVec4[index].x;
		q1.y = outputsVec4[index].y;
		q1.z = outputsVec4[index].z;
		q1.w = outputsVec4[index].w;
		node->rotation = q1;
		break;
	}
	case AnimationSampler::InterpolationType::CUBICSPLINE:
	{
		glm::vec4 rot = cubicSplineInterpolation(index, time, 4);
		glm::quat q;
		q.x = rot.x;
		q.y = rot.y;
		q.z = rot.z;
		q.w = rot.w;
		node->rotation = glm::normalize(q);
		break;
	}
	}
}

// Applies a morph target weight channel to the node's mesh.
void AnimationSampler::weights(size_t index, float time, vulkr::gltf::Node *node, uint32_t weightCount)
{
	if (!node || !node->mesh || weightCount == 0)
	{
		return;
	}

	weightCount = std::min<uint32_t>(weightCount, std::min<uint32_t>(MAX_MORPH_TARGETS, node->mesh->uniformBlock.morphTargetCount));
	if (weightCount == 0)
	{
		return;
	}

	if (interpolation == AnimationSampler::InterpolationType::STEP || interpolation == AnimationSampler::InterpolationType::LINEAR)
	{
		const size_t current = index * weightCount;
		const size_t next = (index + 1) * weightCount;
		if (next + weightCount > outputs.size())
		{
			return;
		}

		const float u = interpolation == AnimationSampler::InterpolationType::STEP
			? 0.0f
			: std::clamp((time - inputs[index]) / (inputs[index + 1] - inputs[index]), 0.0f, 1.0f);
		for (uint32_t targetIndex = 0; targetIndex < weightCount; ++targetIndex)
		{
			node->mesh->uniformBlock.morphWeights[targetIndex / 4][targetIndex % 4] = glm::mix(outputs[current + targetIndex], outputs[next + targetIndex], u);
		}
		return;
	}

	// CUBICSPLINE stores inTangent, value, outTangent per target for every keyframe.
	const size_t current = index * 3 * weightCount;
	const size_t next = (index + 1) * 3 * weightCount;
	if (next + 3 * weightCount > outputs.size())
	{
		return;
	}

	const float delta = inputs[index + 1] - inputs[index];
	const float t = std::clamp((time - inputs[index]) / delta, 0.0f, 1.0f);
	const float t2 = t * t;
	const float t3 = t2 * t;
	for (uint32_t targetIndex = 0; targetIndex < weightCount; ++targetIndex)
	{
		const float p0 = outputs[current + weightCount + targetIndex];
		const float m0 = delta * outputs[current + targetIndex];
		const float p1 = outputs[next + weightCount + targetIndex];
		const float m1 = delta * outputs[next + 2 * weightCount + targetIndex];
		node->mesh->uniformBlock.morphWeights[targetIndex / 4][targetIndex % 4] =
			((2.0f * t3 - 3.0f * t2 + 1.0f) * p0) +
			((t3 - 2.0f * t2 + t) * m0) +
			((-2.0f * t3 + 3.0f * t2) * p1) +
			((t3 - t2) * m1);
	}
}

// SceneAsset
void SceneAsset::destroy(vulkr::Device *device)
{
	vertexBuffer.reset();
	indexBuffer.reset();
	morphTargetBuffer.reset();

	for (auto texture : textures)
	{
		texture.destroy();
	}
	textures.resize(0);
	textureSamplers.resize(0);
	for (auto node : nodes)
	{
		delete node;
	}
	materials.resize(0);
	animations.resize(0);
	nodes.resize(0);
	linearNodes.resize(0);
	extensions.resize(0);
	for (auto skin : skins)
	{
		delete skin;
	}
	skins.resize(0);
};

void SceneAsset::loadNode(vulkr::gltf::Node *parent, const tg3_node &node, uint32_t nodeIndex, const tg3_model &model, LoaderInfo &loaderInfo, float globalscale)
{
	(void)globalscale;

	vulkr::gltf::Node *newNode = new Node{};
	newNode->index = nodeIndex;
	newNode->parent = parent;
	newNode->name = toStdString(node.name);
	newNode->skinIndex = node.skin;

	if (node.has_matrix)
	{
		glm::mat4 matrix{ 1.0f };
		for (int32_t column = 0; column < 4; ++column)
		{
			for (int32_t row = 0; row < 4; ++row)
			{
				matrix[column][row] = static_cast<float>(node.matrix[column * 4 + row]);
			}
		}
		newNode->matrix = matrix;
	}
	else
	{
		newNode->translation = glm::vec3(static_cast<float>(node.translation[0]), static_cast<float>(node.translation[1]), static_cast<float>(node.translation[2]));
		newNode->scale = glm::vec3(static_cast<float>(node.scale[0]), static_cast<float>(node.scale[1]), static_cast<float>(node.scale[2]));
		newNode->rotation = glm::quat(static_cast<float>(node.rotation[3]), static_cast<float>(node.rotation[0]), static_cast<float>(node.rotation[1]), static_cast<float>(node.rotation[2]));
	}

	// Node with children
	for (uint32_t i = 0; i < node.children_count; ++i)
	{
		loadNode(newNode, model.nodes[node.children[i]], static_cast<uint32_t>(node.children[i]), model, loaderInfo, globalscale);
	}

	// Node contains mesh data
	if (node.mesh > -1 && static_cast<uint32_t>(node.mesh) < model.meshes_count)
	{
		const tg3_mesh &mesh = model.meshes[node.mesh];
		Mesh *newMesh = new Mesh(device, newNode->matrix, framesInFlight);

		if (mesh.primitives_count > 0 && mesh.primitives[0].targets_count > MAX_MORPH_TARGETS)
		{
			LOGEANDABORT("glTF mesh {} has {} morph targets, but the engine arbitarily supports at most {}", toStdString(mesh.name), mesh.primitives[0].targets_count, MAX_MORPH_TARGETS);
		}

		const uint32_t meshTargetCount = mesh.primitives_count > 0 ? mesh.primitives[0].targets_count : 0u;
		newMesh->uniformBlock.morphTargetCount = meshTargetCount;
		const double *defaultMorphWeights = node.weights_count > 0 ? node.weights : mesh.weights;
		const uint32_t defaultMorphWeightCount = node.weights_count > 0 ? node.weights_count : mesh.weights_count;
		for (uint32_t targetIndex = 0; targetIndex < meshTargetCount; ++targetIndex)
		{
			newMesh->uniformBlock.morphWeights[targetIndex / 4][targetIndex % 4] = targetIndex < defaultMorphWeightCount ? static_cast<float>(defaultMorphWeights[targetIndex]) : 0.0f;
		}

		for (uint32_t j = 0; j < mesh.primitives_count; ++j)
		{
			const tg3_primitive &primitive = mesh.primitives[j];
			if (primitive.mode != TG3_MODE_TRIANGLES)
			{
				LOGEANDABORT("glTF primitive mode {} is not supported; only triangle lists are supported. An enhancement is required.", primitive.mode);
			}

			uint32_t vertexStart = static_cast<uint32_t>(loaderInfo.vertexPos);
			uint32_t indexStart = static_cast<uint32_t>(loaderInfo.indexPos);
			uint32_t indexCount = 0;
			uint32_t vertexCount = 0;
			glm::vec3 posMin{ FLT_MAX };
			glm::vec3 posMax{ -FLT_MAX };
			const bool hasIndices = primitive.indices > -1;

			const int32_t positionAttribute = findAttribute(primitive, "POSITION");
			if (positionAttribute < 0 || static_cast<uint32_t>(positionAttribute) >= model.accessors_count)
			{
				std::cerr << "Primitive has no valid POSITION attribute" << std::endl;
				continue;
			}

			const tg3_accessor &posAccessor = model.accessors[positionAttribute];
			AccessorReader posReader = makeAccessorReader(model, posAccessor);
			if (!posReader.valid)
			{
				std::cerr << "Could not read the POSITION accessor" << std::endl;
				continue;
			}

			vertexCount = static_cast<uint32_t>(posReader.count);

			const auto getAttribute = [&model, &primitive](const char *name) -> AccessorReader {
				const int32_t attributeIndex = findAttribute(primitive, name);
				if (attributeIndex < 0 || static_cast<uint32_t>(attributeIndex) >= model.accessors_count)
				{
					return {};
				}
				return makeAccessorReader(model, model.accessors[attributeIndex]);
			};

			const AccessorReader normal = getAttribute("NORMAL");
			const AccessorReader uv0 = getAttribute("TEXCOORD_0");
			const AccessorReader uv1 = getAttribute("TEXCOORD_1");
			const AccessorReader color = getAttribute("COLOR_0");
			const AccessorReader joints = getAttribute("JOINTS_0");
			const AccessorReader weights = getAttribute("WEIGHTS_0");

			for (uint32_t v = 0; v < vertexCount; ++v)
			{
				Vertex &vert = loaderInfo.vertexBuffer[loaderInfo.vertexPos];

				const glm::vec4 position = posReader.readVec4(v);
				vert.pos = glm::vec3(position);
				vert.normal = normal.valid ? glm::normalize(glm::vec3(normal.readVec4(v))) : glm::vec3(0.0f);
				vert.uv0 = uv0.valid ? glm::vec2(uv0.readVec4(v)) : glm::vec2(0.0f);
				vert.uv1 = uv1.valid ? glm::vec2(uv1.readVec4(v)) : glm::vec2(0.0f);

				if (color.valid)
				{
					glm::vec4 vertexColor = color.readVec4(v);
					if (color.componentCount == 3)
					{
						vertexColor.w = 1.0f;
					}
					vert.color = vertexColor;
				}
				else
				{
					vert.color = glm::vec4(1.0f);
				}

				vert.joint0 = joints.valid ? joints.readJoints(v) : glm::uvec4(0);
				vert.weight0 = weights.valid ? weights.readVec4(v) : glm::vec4(0.0f);

				// Fix for all zero weights
				if (glm::length(vert.weight0) == 0.0f)
				{
					vert.weight0 = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
				}

				loaderInfo.vertexPos++;
			}

			// Store the primitive's morph target deltas in the model-wide morph buffer and let the
			// vertex shader blend them with the node's runtime weights.
			if (primitive.targets_count > MAX_MORPH_TARGETS)
			{
				LOGEANDABORT("glTF primitive has {} morph targets, but the engine currently supports at most {}. We need to increase the value.", primitive.targets_count, MAX_MORPH_TARGETS);
			}
			const uint32_t primitiveTargetCount = primitive.targets_count;
			const uint32_t morphTargetBase = static_cast<uint32_t>(loaderInfo.morphTargetData.size());
			for (uint32_t targetIndex = 0; targetIndex < primitiveTargetCount; ++targetIndex)
			{
				const tg3_str_int_pair *targetAttributes = primitive.targets[targetIndex];
				const uint32_t targetAttributeCount = primitive.target_attribute_counts[targetIndex];
				const auto findTargetAttribute = [&](const char *name) -> int32_t {
					for (uint32_t i = 0; i < targetAttributeCount; ++i)
					{
						if (tg3_str_equals_cstr(targetAttributes[i].key, name))
						{
							return targetAttributes[i].value;
						}
					}
					return -1;
				};

				const int32_t targetPosition = findTargetAttribute("POSITION");
				const int32_t targetNormal = findTargetAttribute("NORMAL");
				const AccessorReader positionReader = targetPosition >= 0 && static_cast<uint32_t>(targetPosition) < model.accessors_count ? makeAccessorReader(model, model.accessors[targetPosition]) : AccessorReader{};
				const AccessorReader normalReader = targetNormal >= 0 && static_cast<uint32_t>(targetNormal) < model.accessors_count ? makeAccessorReader(model, model.accessors[targetNormal]) : AccessorReader{};

				for (uint32_t v = 0; v < vertexCount; ++v)
				{
					MorphTargetVertex targetVertex{};
					if (positionReader.valid && v < positionReader.count)
					{
						targetVertex.position = positionReader.readVec4(v);
					}
					if (normalReader.valid && v < normalReader.count)
					{
						targetVertex.normal = normalReader.readVec4(v);
					}
					loaderInfo.morphTargetData.push_back(targetVertex);
				}
			}

			for (uint32_t v = 0; v < vertexCount; ++v)
			{
				const glm::vec3 position = loaderInfo.vertexBuffer[vertexStart + v].pos;
				posMin = glm::min(posMin, position);
				posMax = glm::max(posMax, position);
			}

			// Indices
			if (hasIndices && static_cast<uint32_t>(primitive.indices) < model.accessors_count)
			{
				const tg3_accessor &indexAccessor = model.accessors[primitive.indices];
				const AccessorReader indexReader = makeAccessorReader(model, indexAccessor);
				if (indexReader.valid)
				{
					indexCount = static_cast<uint32_t>(indexAccessor.count);
					for (uint32_t index = 0; index < indexCount; ++index)
					{
						const uint32_t sourceIndex = indexReader.readUnsigned(index);
						loaderInfo.indexBuffer[loaderInfo.indexPos++] = vertexStart + (sourceIndex < vertexCount ? sourceIndex : 0u);
					}
				}
			}

			Material &primitiveMaterial = (primitive.material >= 0 && static_cast<uint32_t>(primitive.material) < materials.size()) ? materials[primitive.material] : materials.back();
			Primitive *newPrimitive = new Primitive(indexStart, indexCount, vertexStart, vertexCount, primitiveMaterial);
			newPrimitive->morphInfo = glm::uvec4(morphTargetBase, vertexCount, vertexStart, primitiveTargetCount);
			if (posMin.x <= posMax.x)
			{
				newPrimitive->setBoundingBox(posMin, posMax);
			}
			newMesh->primitives.push_back(newPrimitive);
		}

		// Mesh BB from BBs of primitives
		for (auto p : newMesh->primitives)
		{
			if (p->bb.valid && !newMesh->bb.valid)
			{
				newMesh->bb = p->bb;
				newMesh->bb.valid = true;
			}
			newMesh->bb.min = glm::min(newMesh->bb.min, p->bb.min);
			newMesh->bb.max = glm::min(newMesh->bb.max, p->bb.max);
		}
		newNode->mesh = newMesh;
	}

	if (parent)
	{
		parent->children.push_back(newNode);
	}
	else
	{
		nodes.push_back(newNode);
	}
	linearNodes.push_back(newNode);
}

void SceneAsset::getNodeProps(const tg3_node &node, const tg3_model &model, size_t &vertexCount, size_t &indexCount)
{
	for (uint32_t i = 0; i < node.children_count; ++i)
	{
		getNodeProps(model.nodes[node.children[i]], model, vertexCount, indexCount);
	}

	if (node.mesh > -1 && static_cast<uint32_t>(node.mesh) < model.meshes_count)
	{
		const tg3_mesh &mesh = model.meshes[node.mesh];
		for (uint32_t i = 0; i < mesh.primitives_count; ++i)
		{
			const tg3_primitive &primitive = mesh.primitives[i];
			const int32_t positionAttribute = findAttribute(primitive, "POSITION");
			if (positionAttribute >= 0 && static_cast<uint32_t>(positionAttribute) < model.accessors_count)
			{
				vertexCount += static_cast<size_t>(model.accessors[positionAttribute].count);
			}
			if (primitive.indices >= 0 && static_cast<uint32_t>(primitive.indices) < model.accessors_count)
			{
				indexCount += static_cast<size_t>(model.accessors[primitive.indices].count);
			}
		}
	}
}

void SceneAsset::loadSkins(const tg3_model &gltfModel)
{
	for (uint32_t skinIndex = 0; skinIndex < gltfModel.skins_count; ++skinIndex)
	{
		const tg3_skin &source = gltfModel.skins[skinIndex];
		Skin *newSkin = new Skin{};
		newSkin->name = toStdString(source.name);

		// Find skeleton root node
		if (source.skeleton > -1)
		{
			newSkin->skeletonRoot = nodeFromIndex(static_cast<uint32_t>(source.skeleton));
		}

		// Find joint nodes
		for (uint32_t i = 0; i < source.joints_count; ++i)
		{
			Node *node = nodeFromIndex(static_cast<uint32_t>(source.joints[i]));
			if (node)
			{
				newSkin->joints.push_back(node);
			}
		}

		// Get inverse bind matrices from the buffer
		if (source.inverse_bind_matrices > -1 && static_cast<uint32_t>(source.inverse_bind_matrices) < gltfModel.accessors_count)
		{
			const tg3_accessor &accessor = gltfModel.accessors[source.inverse_bind_matrices];
			const AccessorReader reader = makeAccessorReader(gltfModel, accessor);
			if (reader.valid)
			{
				newSkin->inverseBindMatrices.resize(static_cast<size_t>(reader.count));
				for (size_t i = 0; i < newSkin->inverseBindMatrices.size(); ++i)
				{
					glm::mat4 matrix{ 1.0f };
					for (int32_t column = 0; column < 4; ++column)
					{
						for (int32_t row = 0; row < 4; ++row)
						{
							matrix[column][row] = reader.readFloat(i, column * 4 + row);
						}
					}
					newSkin->inverseBindMatrices[i] = matrix;
				}
			}
		}

		// The specification allows an implicit identity inverse bind matrix when the accessor is omitted.
		if (newSkin->inverseBindMatrices.empty())
		{
			newSkin->inverseBindMatrices.resize(newSkin->joints.size(), glm::mat4{ 1.0f });
		}

		if (newSkin->joints.size() > MAX_NUM_JOINTS)
		{
			LOGEANDABORT("glTF skin {} has {} joints, but the engine supports at most {}. We need to increase the value.", newSkin->name, newSkin->joints.size(), MAX_NUM_JOINTS);
		}

		skins.push_back(newSkin);
	}
}

void SceneAsset::loadTextures(const tg3_model &gltfModel, vulkr::Device *device, vulkr::CommandPool *commandPool, VkQueue transferQueue)
{
	for (uint32_t textureIndex = 0; textureIndex < gltfModel.textures_count; ++textureIndex)
	{
		const tg3_texture &texture = gltfModel.textures[textureIndex];
		int32_t source = texture.source;

		// KHR_texture_basisu stores the image source in the texture extension.
		if (const tg3_extension *extension = findExtension(texture.ext, "KHR_texture_basisu"))
		{
			source = valueAsInt(findMember(extension->value, "source"), source);
		}
		// MSFT_texture_dds points at a precompressed DDS image; the core source is the web-format fallback, which assets
		// that only ship DDS leave out.
		else if (const tg3_extension *extension = findExtension(texture.ext, "MSFT_texture_dds"))
		{
			source = valueAsInt(findMember(extension->value, "source"), source);
		}

		if (source < 0 || static_cast<uint32_t>(source) >= gltfModel.images_count)
		{
			LOGW("Skipping glTF texture {} with invalid image source {}", textureIndex, source);
			continue;
		}

		TextureSampler textureSampler;
		if (texture.sampler < 0 || static_cast<uint32_t>(texture.sampler) >= textureSamplers.size())
		{
			// No sampler specified, use a default one
			textureSampler.magFilter = VK_FILTER_LINEAR;
			textureSampler.minFilter = VK_FILTER_LINEAR;
			textureSampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
			textureSampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
			textureSampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
		}
		else
		{
			textureSampler = textureSamplers[texture.sampler];
		}

		Texture loadedTexture;
		loadedTexture.fromImage(gltfModel.images[source], gltfModel, filePath, textureSampler, device, commandPool, transferQueue);
		textures.push_back(loadedTexture);
	}
}

VkSamplerAddressMode SceneAsset::getVkWrapMode(int32_t wrapMode)
{
	switch (wrapMode)
	{
	case -1:
	case 10497:
		return VK_SAMPLER_ADDRESS_MODE_REPEAT;
	case 33071:
		return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	case 33648:
		return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
	}

	std::cerr << "Unknown wrap mode for getVkWrapMode: " << wrapMode << std::endl;
	return VK_SAMPLER_ADDRESS_MODE_REPEAT;
}

VkFilter SceneAsset::getVkFilterMode(int32_t filterMode)
{
	switch (filterMode)
	{
	case -1:
	case 9728:
		return VK_FILTER_NEAREST;
	case 9729:
		return VK_FILTER_LINEAR;
	case 9984:
		return VK_FILTER_NEAREST;
	case 9985:
		return VK_FILTER_NEAREST;
	case 9986:
		return VK_FILTER_LINEAR;
	case 9987:
		return VK_FILTER_LINEAR;
	}

	std::cerr << "Unknown filter mode for getVkFilterMode: " << filterMode << std::endl;
	return VK_FILTER_NEAREST;
}

void SceneAsset::loadTextureSamplers(const tg3_model &gltfModel)
{
	for (uint32_t i = 0; i < gltfModel.samplers_count; ++i)
	{
		const tg3_sampler &smpl = gltfModel.samplers[i];
		vulkr::gltf::TextureSampler sampler{};
		sampler.minFilter = getVkFilterMode(smpl.min_filter);
		sampler.magFilter = getVkFilterMode(smpl.mag_filter);
		sampler.addressModeU = getVkWrapMode(smpl.wrap_s);
		sampler.addressModeV = getVkWrapMode(smpl.wrap_t);
		sampler.addressModeW = sampler.addressModeV;
		textureSamplers.push_back(sampler);
	}
}

void SceneAsset::loadMaterials(const tg3_model &gltfModel)
{
	for (uint32_t i = 0; i < gltfModel.materials_count; ++i)
	{
		const tg3_material &mat = gltfModel.materials[i];
		vulkr::gltf::Material material{};
		material.doubleSided = mat.double_sided != 0;

		const tg3_pbr_metallic_roughness &pbr = mat.pbr_metallic_roughness;

		if (pbr.base_color_texture.index >= 0 && static_cast<uint32_t>(pbr.base_color_texture.index) < textures.size())
		{
			material.baseColorTexture = &textures[pbr.base_color_texture.index];
			material.texCoordSets.baseColor = static_cast<uint8_t>(pbr.base_color_texture.tex_coord);
		}
		if (pbr.metallic_roughness_texture.index >= 0 && static_cast<uint32_t>(pbr.metallic_roughness_texture.index) < textures.size())
		{
			material.metallicRoughnessTexture = &textures[pbr.metallic_roughness_texture.index];
			material.texCoordSets.metallicRoughness = static_cast<uint8_t>(pbr.metallic_roughness_texture.tex_coord);
		}
		if (mat.normal_texture.index >= 0 && static_cast<uint32_t>(mat.normal_texture.index) < textures.size())
		{
			material.normalTexture = &textures[mat.normal_texture.index];
			material.texCoordSets.normal = static_cast<uint8_t>(mat.normal_texture.tex_coord);
			material.normalScale = static_cast<float>(mat.normal_texture.scale);
		}
		if (mat.occlusion_texture.index >= 0 && static_cast<uint32_t>(mat.occlusion_texture.index) < textures.size())
		{
			material.occlusionTexture = &textures[mat.occlusion_texture.index];
			material.texCoordSets.occlusion = static_cast<uint8_t>(mat.occlusion_texture.tex_coord);
		}
		if (mat.emissive_texture.index >= 0 && static_cast<uint32_t>(mat.emissive_texture.index) < textures.size())
		{
			material.emissiveTexture = &textures[mat.emissive_texture.index];
			material.texCoordSets.emissive = static_cast<uint8_t>(mat.emissive_texture.tex_coord);
		}

		material.roughnessFactor = static_cast<float>(pbr.roughness_factor);
		material.metallicFactor = static_cast<float>(pbr.metallic_factor);
		material.baseColorFactor = glm::vec4(
			static_cast<float>(pbr.base_color_factor[0]),
			static_cast<float>(pbr.base_color_factor[1]),
			static_cast<float>(pbr.base_color_factor[2]),
			static_cast<float>(pbr.base_color_factor[3]));
		material.emissiveFactor = glm::vec4(
			static_cast<float>(mat.emissive_factor[0]),
			static_cast<float>(mat.emissive_factor[1]),
			static_cast<float>(mat.emissive_factor[2]),
			1.0f);

		if (tg3_str_equals_cstr(mat.alpha_mode, "BLEND"))
		{
			material.alphaMode = Material::ALPHAMODE_BLEND;
		}
		else if (tg3_str_equals_cstr(mat.alpha_mode, "MASK"))
		{
			material.alphaMode = Material::ALPHAMODE_MASK;
		}
		material.alphaCutoff = static_cast<float>(mat.alpha_cutoff);

		// Extensions
		if (const tg3_extension *extension = findExtension(mat.ext, "KHR_materials_pbrSpecularGlossiness"))
		{
			material.pbrWorkflows.metallicRoughness = false;
			material.pbrWorkflows.specularGlossiness = true;
			const tg3_value &value = extension->value;

			if (const tg3_value *texture = findMember(value, "specularGlossinessTexture"))
			{
				const int32_t textureIndex = valueAsInt(findMember(*texture, "index"), -1);
				if (textureIndex >= 0 && static_cast<uint32_t>(textureIndex) < textures.size())
				{
					material.extension.specularGlossinessTexture = &textures[textureIndex];
					material.texCoordSets.specularGlossiness = static_cast<uint8_t>(valueAsInt(findMember(*texture, "texCoord"), 0));
				}
			}
			if (const tg3_value *texture = findMember(value, "diffuseTexture"))
			{
				const int32_t textureIndex = valueAsInt(findMember(*texture, "index"), -1);
				if (textureIndex >= 0 && static_cast<uint32_t>(textureIndex) < textures.size())
				{
					material.extension.diffuseTexture = &textures[textureIndex];
					material.texCoordSets.baseColor = static_cast<uint8_t>(valueAsInt(findMember(*texture, "texCoord"), 0));
				}
			}
			if (const tg3_value *factor = findMember(value, "diffuseFactor"))
			{
				for (uint32_t component = 0; component < 4; ++component)
				{
					material.extension.diffuseFactor[component] = static_cast<float>(valueAsDouble(arrayElement(factor, component), 1.0));
				}
			}
			if (const tg3_value *factor = findMember(value, "specularFactor"))
			{
				for (uint32_t component = 0; component < 3; ++component)
				{
					material.extension.specularFactor[component] = static_cast<float>(valueAsDouble(arrayElement(factor, component), 0.0));
				}
			}
		}

		if (findExtension(mat.ext, "KHR_materials_unlit"))
		{
			material.unlit = true;
		}

		if (const tg3_extension *extension = findExtension(mat.ext, "KHR_materials_emissive_strength"))
		{
			material.emissiveStrength = static_cast<float>(valueAsDouble(findMember(extension->value, "emissiveStrength"), 1.0));
		}

		material.index = static_cast<uint32_t>(materials.size());
		materials.push_back(material);
	}

	// Push a default material at the end of the list for meshes with no material assigned
	Material defaultMaterial{};
	defaultMaterial.index = static_cast<uint32_t>(materials.size());
	materials.push_back(defaultMaterial);
}

void SceneAsset::loadAnimations(const tg3_model &gltfModel)
{
	for (uint32_t animationIndex = 0; animationIndex < gltfModel.animations_count; ++animationIndex)
	{
		const tg3_animation &anim = gltfModel.animations[animationIndex];
		vulkr::gltf::Animation animation{};
		animation.name = toStdString(anim.name);
		if (animation.name.empty())
		{
			animation.name = std::to_string(animations.size());
		}

		// Samplers
		for (uint32_t samplerIndex = 0; samplerIndex < anim.samplers_count; ++samplerIndex)
		{
			const tg3_animation_sampler &samp = anim.samplers[samplerIndex];
			vulkr::gltf::AnimationSampler sampler{};

			if (tg3_str_equals_cstr(samp.interpolation, "STEP"))
			{
				sampler.interpolation = AnimationSampler::InterpolationType::STEP;
			}
			else if (tg3_str_equals_cstr(samp.interpolation, "CUBICSPLINE"))
			{
				sampler.interpolation = AnimationSampler::InterpolationType::CUBICSPLINE;
			}
			else
			{
				sampler.interpolation = AnimationSampler::InterpolationType::LINEAR;
			}

			// Read sampler input time values
			if (samp.input >= 0 && static_cast<uint32_t>(samp.input) < gltfModel.accessors_count)
			{
				const AccessorReader reader = makeAccessorReader(gltfModel, gltfModel.accessors[samp.input]);
				if (reader.valid)
				{
					for (uint64_t index = 0; index < reader.count; ++index)
					{
						sampler.inputs.push_back(reader.readFloat(index, 0));
					}
				}
			}

			for (float input : sampler.inputs)
			{
				animation.start = std::min(animation.start, input);
				animation.end = std::max(animation.end, input);
			}

			// Read sampler output T/R/S values
			if (samp.output >= 0 && static_cast<uint32_t>(samp.output) < gltfModel.accessors_count)
			{
				const AccessorReader reader = makeAccessorReader(gltfModel, gltfModel.accessors[samp.output]);
				if (reader.valid)
				{
					for (uint64_t index = 0; index < reader.count; ++index)
					{
						const glm::vec4 value = reader.readVec4(index);
						sampler.outputsVec4.push_back(value);
						for (int32_t component = 0; component < reader.componentCount; ++component)
						{
							sampler.outputs.push_back(value[component]);
						}
					}
				}
			}

			animation.samplers.push_back(sampler);
		}

		// Channels
		for (uint32_t channelIndex = 0; channelIndex < anim.channels_count; ++channelIndex)
		{
			const tg3_animation_channel &source = anim.channels[channelIndex];
			vulkr::gltf::AnimationChannel channel{};

			if (tg3_str_equals_cstr(source.target.path, "rotation"))
			{
				channel.path = AnimationChannel::PathType::ROTATION;
			}
			else if (tg3_str_equals_cstr(source.target.path, "translation"))
			{
				channel.path = AnimationChannel::PathType::TRANSLATION;
			}
			else if (tg3_str_equals_cstr(source.target.path, "scale"))
			{
				channel.path = AnimationChannel::PathType::SCALE;
			}
			else if (tg3_str_equals_cstr(source.target.path, "weights"))
			{
				channel.path = AnimationChannel::PathType::WEIGHTS;
			}
			else
			{
				continue;
			}

			channel.samplerIndex = static_cast<uint32_t>(source.sampler);
			channel.node = source.target.node >= 0 ? nodeFromIndex(static_cast<uint32_t>(source.target.node)) : nullptr;
			if (!channel.node)
			{
				continue;
			}
			if (channel.path == AnimationChannel::PathType::WEIGHTS)
			{
				channel.weightCount = channel.node->mesh ? channel.node->mesh->uniformBlock.morphTargetCount : 0;
				if (channel.weightCount == 0)
				{
					continue;
				}
			}

			animation.channels.push_back(channel);
		}

		animations.push_back(animation);
	}
}

void SceneAsset::loadFromFile(std::string filename, vulkr::Device *device, vulkr::CommandPool *commandPool, VkQueue transferQueue, float scale, uint32_t framesInFlight)
{
	(void)scale;
	this->device = device;
	this->framesInFlight = framesInFlight;

	const size_t separator = filename.find_last_of("/\\");
	filePath = separator == std::string::npos ? std::string(".") : filename.substr(0, separator);

	tg3_model gltfModel{};
	tg3_error_stack errors;
	tg3_error_stack_init(&errors);
	tg3_parse_options options;
	tg3_parse_options_init(&options);
	options.validate_indices = 1;
	options.validate_ranges = 1;

	const tg3_error_code parseError = tg3_parse_file(&gltfModel, &errors, filename.c_str(), static_cast<uint32_t>(filename.size()), &options);
	if (parseError != TG3_OK)
	{
		logGltfErrors(errors, filename);
		tg3_model_free(&gltfModel);
		tg3_error_stack_free(&errors);
		LOGEANDABORT("Could not load glTF file {}", filename);
	}

	LoaderInfo loaderInfo{};
	size_t vertexCount = 0;
	size_t indexCount = 0;

	extensions.reserve(gltfModel.extensions_used_count);
	for (uint32_t i = 0; i < gltfModel.extensions_used_count; ++i)
	{
		const std::string extension = toStdString(gltfModel.extensions_used[i]);
		extensions.push_back(extension);

		if (!isExtensionImplemented(extension))
		{
			LOGW("glTF file {} uses unimplemented extension {}; it will be ignored", filename, extension);
		}

		// If this model uses basis universal compressed textures, we need to transcode them
		// So we need to initialize that transcoder once
		if (extension == "KHR_texture_basisu")
		{
			std::cout << "Model uses KHR_texture_basisu, initializing basisu transcoder\n";
			basist::basisu_transcoder_init();
		}
	}

	loadTextureSamplers(gltfModel);
	loadTextures(gltfModel, device, commandPool, transferQueue);
	loadMaterials(gltfModel);

	const int32_t sceneIndex = gltfModel.default_scene > -1 ? gltfModel.default_scene : 0;
	if (gltfModel.scenes_count == 0 || static_cast<uint32_t>(sceneIndex) >= gltfModel.scenes_count)
	{
		tg3_model_free(&gltfModel);
		tg3_error_stack_free(&errors);
		LOGEANDABORT("glTF file {} does not define a scene", filename);
	}

	const tg3_scene &scene = gltfModel.scenes[sceneIndex];

	// Get vertex and index buffer sizes up-front
	for (uint32_t i = 0; i < scene.nodes_count; ++i)
	{
		getNodeProps(gltfModel.nodes[scene.nodes[i]], gltfModel, vertexCount, indexCount);
	}
	loaderInfo.vertexBuffer = new Vertex[vertexCount];
	loaderInfo.indexBuffer = new uint32_t[indexCount];

	for (uint32_t i = 0; i < scene.nodes_count; ++i)
	{
		const uint32_t nodeIndex = static_cast<uint32_t>(scene.nodes[i]);
		loadNode(nullptr, gltfModel.nodes[nodeIndex], nodeIndex, gltfModel, loaderInfo, 1.0f);
	}
	if (gltfModel.animations_count > 0)
	{
		loadAnimations(gltfModel);
	}
	loadSkins(gltfModel);

	uint32_t meshIndex = 0;
	for (auto node : linearNodes)
	{
		// Assign skins
		if (node->skinIndex > -1)
		{
			if (static_cast<uint32_t>(node->skinIndex) < skins.size())
			{
				node->skin = skins[node->skinIndex];
			}
			else
			{
				LOGW("glTF node {} references missing skin {}", node->index, node->skinIndex);
			}
		}
		// Initial pose
		if (node->mesh)
		{
			node->mesh->uniformBlock.index = meshIndex++;
			for (uint32_t frame = 0u; frame < framesInFlight; ++frame)
			{
				node->update(frame);
			}
		}
	}

	tg3_model_free(&gltfModel);
	tg3_error_stack_free(&errors);

	size_t vertexBufferSize = vertexCount * sizeof(Vertex);
	size_t indexBufferSize = indexCount * sizeof(uint32_t);

	assert(vertexBufferSize > 0);

	this->vertexCount = static_cast<uint32_t>(vertexCount);

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = vertexBufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	// Create staging buffers
	std::unique_ptr<vulkr::Buffer> vertexStagingBuffer;
	std::unique_ptr<vulkr::Buffer> indexStagingBuffer;

	{
		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = vertexBufferSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

		vertexStagingBuffer = std::make_unique<vulkr::Buffer>(*device, bufferInfo, memoryInfo);
		vertexStagingBuffer->update(loaderInfo.vertexBuffer, vertexBufferSize);


		// Index data
		if (indexBufferSize > 0)
		{
			bufferInfo.size = indexBufferSize;
			// all other bufferInfo variables are the same as the ones for the vertex buffer creation
			indexStagingBuffer = std::make_unique<vulkr::Buffer>(*device, bufferInfo, memoryInfo);
			indexStagingBuffer->update(loaderInfo.indexBuffer, indexBufferSize);
		}
	}

	// Create device local buffers
	{
		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = vertexBufferSize;
		// The ray tracing path builds BLASes from these buffers and fetches vertices in the closest-hit shader
		bufferInfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

		vertexBuffer = std::make_unique<vulkr::Buffer>(*device, bufferInfo, memoryInfo);

		// Index data
		if (indexBufferSize > 0)
		{
			bufferInfo.size = indexBufferSize;
			bufferInfo.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
			// all other bufferInfo variables are the same as the ones for the vertex buffer creation
			indexBuffer = std::make_unique<vulkr::Buffer>(*device, bufferInfo, memoryInfo);
		}
	}

	// Copy from staging buffers
	std::unique_ptr<CommandBuffer> copyCommandBuffer = std::make_unique<CommandBuffer>(*commandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
	copyCommandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	VkBufferCopy copyRegion = {};

	copyRegion.size = vertexBufferSize;
	vkCmdCopyBuffer(copyCommandBuffer->getHandle(), vertexStagingBuffer->getHandle(), vertexBuffer->getHandle(), 1, &copyRegion);

	if (indexBufferSize > 0)
	{
		copyRegion.size = indexBufferSize;
		vkCmdCopyBuffer(copyCommandBuffer->getHandle(), indexStagingBuffer->getHandle(), indexBuffer->getHandle(), 1, &copyRegion);
	}

	flushCommandBuffer(device, copyCommandBuffer.get(), transferQueue);
	copyCommandBuffer.reset();

	vertexStagingBuffer.reset();
	if (indexBufferSize > 0)
	{
		indexStagingBuffer.reset();
	}

	// Only keep a CPU copy when the ray tracer has to deform the mesh; retaining it for every model
	// would duplicate the multi-million-vertex static assets.
	if (!skins.empty() || !loaderInfo.morphTargetData.empty())
	{
		cpuVertices.assign(loaderInfo.vertexBuffer, loaderInfo.vertexBuffer + vertexCount);
		cpuMorphTargets = loaderInfo.morphTargetData;
	}

	delete[] loaderInfo.vertexBuffer;
	delete[] loaderInfo.indexBuffer;

	// Upload the per-primitive morph target deltas. A one-element zero buffer keeps the node descriptor
	// binding valid for models that have no morph targets.
	{
		morphTargetVertexCount = static_cast<uint32_t>(loaderInfo.morphTargetData.size());
		const VkDeviceSize morphBufferSize = std::max<size_t>(loaderInfo.morphTargetData.size(), 1u) * sizeof(MorphTargetVertex);

		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = morphBufferSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

		std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
		if (loaderInfo.morphTargetData.empty())
		{
			const MorphTargetVertex zero{};
			stagingBuffer->update(reinterpret_cast<const uint8_t *>(&zero), sizeof(zero));
		}
		else
		{
			stagingBuffer->update(reinterpret_cast<const uint8_t *>(loaderInfo.morphTargetData.data()), loaderInfo.morphTargetData.size() * sizeof(MorphTargetVertex));
		}

		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
		morphTargetBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

		std::unique_ptr<CommandBuffer> morphCopyCommandBuffer = std::make_unique<CommandBuffer>(*commandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		morphCopyCommandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
		VkBufferCopy copyRegion{};
		copyRegion.size = morphBufferSize;
		vkCmdCopyBuffer(morphCopyCommandBuffer->getHandle(), stagingBuffer->getHandle(), morphTargetBuffer->getHandle(), 1, &copyRegion);
		flushCommandBuffer(device, morphCopyCommandBuffer.get(), transferQueue);
	}

	getSceneDimensions();
}

void SceneAsset::drawNode(Node *node, VkCommandBuffer commandBuffer)
{
	if (node->mesh)
	{
		for (Primitive *primitive : node->mesh->primitives)
		{
			vkCmdDrawIndexed(commandBuffer, primitive->indexCount, 1, primitive->firstIndex, 0, 0);
		}
	}
	for (auto &child : node->children)
	{
		drawNode(child, commandBuffer);
	}
}

void SceneAsset::draw(VkCommandBuffer commandBuffer)
{
	const VkDeviceSize offsets[1] = { 0 };
	VkBuffer vertexBuffers[] = { vertexBuffer->getHandle() };
	vkCmdBindVertexBuffers(commandBuffer, 0, 1, vertexBuffers, offsets);
	vkCmdBindIndexBuffer(commandBuffer, indexBuffer->getHandle(), 0, VK_INDEX_TYPE_UINT32);
	for (auto &node : nodes)
	{
		drawNode(node, commandBuffer);
	}
}

void SceneAsset::calculateBoundingBox(Node *node, Node *parent)
{
	BoundingBox parentBvh = parent ? parent->bvh : BoundingBox(dimensions.min, dimensions.max);

	if (node->mesh)
	{
		if (node->mesh->bb.valid)
		{
			node->aabb = node->mesh->bb.getAABB(node->getMatrix());
			if (node->children.size() == 0)
			{
				node->bvh.min = node->aabb.min;
				node->bvh.max = node->aabb.max;
				node->bvh.valid = true;
			}
		}
	}

	parentBvh.min = glm::min(parentBvh.min, node->bvh.min);
	parentBvh.max = glm::min(parentBvh.max, node->bvh.max);

	for (auto &child : node->children)
	{
		calculateBoundingBox(child, node);
	}
}

void SceneAsset::getSceneDimensions()
{
	// Calculate binary volume hierarchy for all nodes in the scene
	for (auto node : linearNodes)
	{
		calculateBoundingBox(node, nullptr);
	}

	dimensions.min = glm::vec3(FLT_MAX);
	dimensions.max = glm::vec3(-FLT_MAX);

	for (auto node : linearNodes)
	{
		if (node->bvh.valid)
		{
			dimensions.min = glm::min(dimensions.min, node->bvh.min);
			dimensions.max = glm::max(dimensions.max, node->bvh.max);
		}
	}

	// Calculate scene aabb
	aabb = glm::scale(glm::mat4(1.0f), glm::vec3(dimensions.max[0] - dimensions.min[0], dimensions.max[1] - dimensions.min[1], dimensions.max[2] - dimensions.min[2]));
	aabb[3][0] = dimensions.min[0];
	aabb[3][1] = dimensions.min[1];
	aabb[3][2] = dimensions.min[2];
}

void SceneAsset::updateAnimation(uint32_t index, float time, uint32_t frameIndex)
{
	if (animations.empty())
	{
		std::cout << ".glTF does not contain animation." << std::endl;
		return;
	}
	if (index > static_cast<uint32_t>(animations.size()) - 1)
	{
		std::cout << "No animation with index " << index << std::endl;
		return;
	}
	Animation &animation = animations[index];

	bool updated = false;
	for (auto &channel : animation.channels)
	{
		AnimationSampler &sampler = animation.samplers[channel.samplerIndex];
		if (sampler.inputs.size() > sampler.outputsVec4.size())
		{
			continue;
		}

		for (size_t i = 0; i < sampler.inputs.size() - 1; i++)
		{
			if ((time >= sampler.inputs[i]) && (time <= sampler.inputs[i + 1]))
			{
				float u = std::max(0.0f, time - sampler.inputs[i]) / (sampler.inputs[i + 1] - sampler.inputs[i]);
				if (u <= 1.0f)
				{
					switch (channel.path)
					{
					case AnimationChannel::PathType::TRANSLATION:
						sampler.translate(i, time, channel.node);
						break;
					case AnimationChannel::PathType::SCALE:
						sampler.scale(i, time, channel.node);
						break;
					case AnimationChannel::PathType::ROTATION:
						sampler.rotate(i, time, channel.node);
						break;
					case AnimationChannel::PathType::WEIGHTS:
						sampler.weights(i, time, channel.node, channel.weightCount);
						break;
					}
					updated = true;
				}
			}
		}
	}
	if (updated)
	{
		for (auto &node : nodes)
		{
			node->update(frameIndex);
		}
	}
}

Node *SceneAsset::findNode(Node *parent, uint32_t index)
{
	Node *nodeFound = nullptr;
	if (parent->index == index)
	{
		return parent;
	}
	for (auto &child : parent->children)
	{
		nodeFound = findNode(child, index);
		if (nodeFound)
		{
			break;
		}
	}
	return nodeFound;
}

Node *SceneAsset::nodeFromIndex(uint32_t index)
{
	Node *nodeFound = nullptr;
	for (auto &node : nodes)
	{
		nodeFound = findNode(node, index);
		if (nodeFound)
		{
			break;
		}
	}
	return nodeFound;
}

}