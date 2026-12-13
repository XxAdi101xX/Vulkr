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

#include "descriptor_set.h"
#include "descriptor_set_layout.h"
#include "descriptor_pool.h"
#include "device.h"

#include "common/helpers.h"

namespace vulkr
{

VkWriteDescriptorSet writeDescriptorBuffer(
	VkDescriptorSet descriptorSet,
	uint32_t binding,
	VkDescriptorType descriptorType,
	const VkDescriptorBufferInfo &bufferInfo,
	uint32_t arrayElement,
	uint32_t descriptorCount)
{
	VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	write.dstSet = descriptorSet;
	write.dstBinding = binding;
	write.dstArrayElement = arrayElement;
	write.descriptorType = descriptorType;
	write.descriptorCount = descriptorCount;
	write.pBufferInfo = &bufferInfo;
	return write;
}

VkWriteDescriptorSet writeDescriptorImage(
	VkDescriptorSet descriptorSet,
	uint32_t binding,
	VkDescriptorType descriptorType,
	const VkDescriptorImageInfo &imageInfo,
	uint32_t arrayElement,
	uint32_t descriptorCount)
{
	VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	write.dstSet = descriptorSet;
	write.dstBinding = binding;
	write.dstArrayElement = arrayElement;
	write.descriptorType = descriptorType;
	write.descriptorCount = descriptorCount;
	write.pImageInfo = &imageInfo;
	return write;
}

DescriptorSet::DescriptorSet(Device &device, VkDescriptorSetAllocateInfo allocateInfo) :
	device{ device }
{
	VK_CHECK(vkAllocateDescriptorSets(device.getHandle(), &allocateInfo, &handle));
}

DescriptorSet::DescriptorSet(Device &device, DescriptorPool &descriptorPool, DescriptorSetLayout &descriptorSetLayout) :
	device{ device }
{
	VkDescriptorSetAllocateInfo allocateInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	allocateInfo.descriptorPool = descriptorPool.getHandle();
	allocateInfo.descriptorSetCount = 1u;
	allocateInfo.pSetLayouts = &descriptorSetLayout.getHandle();

	VK_CHECK(vkAllocateDescriptorSets(device.getHandle(), &allocateInfo, &handle));
}

const VkDescriptorSet &DescriptorSet::getHandle() const
{
	return handle;
}

void DescriptorSet::update(const std::vector<VkWriteDescriptorSet> &writes) const
{
	vkUpdateDescriptorSets(device.getHandle(), to_u32(writes.size()), writes.data(), 0u, nullptr);
}

} // namespace vulkr