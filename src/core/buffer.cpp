/* Copyright (c) 2020 Adithya Venkatarao
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include <algorithm>
#include <memory>

#include "buffer.h"
#include "device.h"
#include "command_buffer.h"
#include "command_pool.h"
#include "queue.h"

namespace vulkr
{

std::unique_ptr<Buffer> Buffer::createDeviceLocal(
	Device &device,
	Queue &queue,
	CommandPool &commandPool,
	const void *data,
	VkDeviceSize dataSize,
	VkBufferUsageFlags usage,
	VkDeviceSize minAlignment)
{
	const VkDeviceSize bufferSize = std::max<VkDeviceSize>(dataSize, 1ull);

	VkBufferCreateInfo stagingBufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	stagingBufferInfo.size = bufferSize;
	stagingBufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	stagingBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo stagingMemoryInfo{};
	stagingMemoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	Buffer stagingBuffer{ device, stagingBufferInfo, stagingMemoryInfo };
	if (dataSize > 0ull)
	{
		stagingBuffer.update(static_cast<const uint8_t *>(data), static_cast<size_t>(dataSize));
		stagingBuffer.flush();
	}

	VkBufferCreateInfo bufferInfo = stagingBufferInfo;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	std::unique_ptr<Buffer> buffer = std::make_unique<Buffer>(device, bufferInfo, memoryInfo, minAlignment);

	if (dataSize > 0ull)
	{
		CommandBuffer commandBuffer{ commandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY };
		commandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
		commandBuffer.copyBuffer(stagingBuffer, *buffer, bufferSize);
		commandBuffer.end();
		commandBuffer.submitAndWait(queue);
	}

	return buffer;
}

std::unique_ptr<Buffer> Buffer::createHostVisible(
	Device &device,
	VkDeviceSize size,
	VkBufferUsageFlags usage,
	VkDeviceSize minAlignment)
{
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = std::max<VkDeviceSize>(size, 1ull);
	bufferInfo.usage = usage;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
	memoryInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;

	return std::make_unique<Buffer>(device, bufferInfo, memoryInfo, minAlignment);
}

Buffer::Buffer(Device &device, VkBufferCreateInfo bufferInfo, VmaAllocationCreateInfo memoryInfo, VkDeviceSize minAlignment) :
	device{ device },
	size{ bufferInfo.size }
{
	// Raises the alignment VMA uses when placing the buffer inside a memory block. Needed for acceleration structure scratch
	// buffers, acceleration structure instance buffers and shader binding tables; VmaAllocationCreateInfo::minAlignment
	// replaces the deprecated vmaCreateBufferWithAlignment
	memoryInfo.minAlignment = std::max(memoryInfo.minAlignment, minAlignment);

	// Creates the buffer, allocates the appropriate memory to it and binds the buffer with the memory
	VK_CHECK(vmaCreateBuffer(device.getMemoryAllocator(), &bufferInfo, &memoryInfo, &handle, &allocation, &allocationInfo));

	persistent = (memoryInfo.flags & VMA_ALLOCATION_CREATE_MAPPED_BIT) != 0;
	if (persistent)
	{
		mappedData = static_cast<uint8_t *>(allocationInfo.pMappedData);
	}
}

Buffer::Buffer(Buffer &&other) :
	device{ other.device },
	handle{ other.handle },
	allocation{ other.allocation },
	allocationInfo{ other.allocationInfo },
	size{ other.size },
	persistent{ other.persistent },
	mappedData{ other.mappedData },
	mapped{ other.mapped }
{
	other.handle = VK_NULL_HANDLE;
	other.allocation = VK_NULL_HANDLE;
	other.allocationInfo = {};
	other.persistent = false;
	other.mappedData = nullptr;
	other.mapped = false;
}

Buffer::~Buffer()
{
	if (mapped)
	{
		LOGW("Mapped data has not be explicity unmapped, will be unmapped in destructor..");
		unmap();
	}

	if (handle != VK_NULL_HANDLE && allocation != VK_NULL_HANDLE)
	{
		vmaDestroyBuffer(device.getMemoryAllocator(), handle, allocation);
	}
	else
	{
		LOGW("The buffer or allocation is already null before it was destructed")
	}
}

const Device &Buffer::getDevice() const
{
	return device;
}

VkBuffer Buffer::getHandle() const
{
	return handle;
}

VmaAllocation Buffer::getAllocation() const
{
	return allocation;
}

VkDeviceMemory Buffer::getMemory() const
{
	return allocationInfo.deviceMemory;
}

VkDeviceSize Buffer::getSize() const
{
	return size;
}

void *Buffer::map()
{
	if (persistent)
	{
		return mappedData;
	}

	if (!mapped)
	{
		VK_CHECK(vmaMapMemory(device.getMemoryAllocator(), allocation, reinterpret_cast<void **>(&mappedData)));
		mapped = true;
	}
	return mappedData;
}

void Buffer::unmap()
{
	if (persistent)
	{
		// VMA owns the mapping for persistently mapped allocations
		return;
	}

	if (!mapped)
	{
		LOGEANDABORT("Trying to unmap memory on a buffer that's not mapped");
	}
	vmaUnmapMemory(device.getMemoryAllocator(), allocation);
	mappedData = nullptr;
	mapped = false;
}

void Buffer::flush() const
{
	vmaFlushAllocation(device.getMemoryAllocator(), allocation, 0, size);
}

void Buffer::update(const std::vector<uint8_t> &data, size_t offset)
{
	update(data.data(), data.size(), offset);
}

void Buffer::update(void *data, size_t dataSize, size_t offset)
{
	update(reinterpret_cast<const uint8_t *>(data), dataSize, offset);
}

void Buffer::update(const uint8_t *data, const size_t dataSize, const size_t offset)
{
	if (persistent)
	{
		std::copy(data, data + dataSize, mappedData + offset);
		flush();
	}
	else
	{
		map();
		std::copy(data, data + dataSize, mappedData + offset);
		flush();
		unmap();
	}
}

} // namespace vulkr