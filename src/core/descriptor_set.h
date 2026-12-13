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

#pragma once

#include <memory>
#include <vector>

#include "common/vulkan_common.h"

namespace vulkr
{

class Device;
class DescriptorSetLayout;
class DescriptorPool;

/* Builds a write that points a buffer binding at a buffer range */
VkWriteDescriptorSet writeDescriptorBuffer(
	VkDescriptorSet descriptorSet,
	uint32_t binding,
	VkDescriptorType descriptorType,
	const VkDescriptorBufferInfo &bufferInfo,
	uint32_t arrayElement = 0u,
	uint32_t descriptorCount = 1u);

/* Builds a write that points an image binding at an image view and sampler */
VkWriteDescriptorSet writeDescriptorImage(
	VkDescriptorSet descriptorSet,
	uint32_t binding,
	VkDescriptorType descriptorType,
	const VkDescriptorImageInfo &imageInfo,
	uint32_t arrayElement = 0u,
	uint32_t descriptorCount = 1u);

class DescriptorSet
{
public:
	DescriptorSet(Device &device, VkDescriptorSetAllocateInfo allocateInfo);
	DescriptorSet(Device &device, DescriptorPool &descriptorPool, DescriptorSetLayout &descriptorSetLayout);
	~DescriptorSet() = default;

	// The descriptor set handle will be destroyed when the pool is reset
	DescriptorSet(const DescriptorSet &) = delete;
	DescriptorSet(DescriptorSet &&) = delete;
	DescriptorSet &operator=(const DescriptorSet &) = delete;
	DescriptorSet &operator=(DescriptorSet &&) = delete;

	const VkDescriptorSet &getHandle() const;

	/* Applies a group of descriptor writes to this set */
	void update(const std::vector<VkWriteDescriptorSet> &writes) const;
private:
	Device &device;

	VkDescriptorSet handle;
};

} // namespace vulkr