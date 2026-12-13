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

#include "sampler.h"
#include "device.h"
#include "physical_device.h"

namespace vulkr
{

std::unique_ptr<Sampler> createSampler(
	Device &device,
	VkFilter magFilter,
	VkFilter minFilter,
	VkSamplerAddressMode addressMode,
	VkSamplerMipmapMode mipmapMode,
	bool anisotropy,
	VkBorderColor borderColor)
{
	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = magFilter;
	samplerInfo.minFilter = minFilter;
	samplerInfo.addressModeU = addressMode;
	samplerInfo.addressModeV = addressMode;
	samplerInfo.addressModeW = addressMode;
	samplerInfo.anisotropyEnable = anisotropy ? VK_TRUE : VK_FALSE;
	samplerInfo.maxAnisotropy = anisotropy ? device.getPhysicalDevice().getProperties().limits.maxSamplerAnisotropy : 1.0f;
	samplerInfo.borderColor = borderColor;
	samplerInfo.unnormalizedCoordinates = VK_FALSE;
	samplerInfo.compareEnable = VK_FALSE;
	samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
	samplerInfo.mipmapMode = mipmapMode;
	samplerInfo.mipLodBias = 0.0f;
	samplerInfo.minLod = 0.0f;
	samplerInfo.maxLod = 0.0f;

	return std::make_unique<Sampler>(device, samplerInfo);
}

Sampler::Sampler(Device &device, const VkSamplerCreateInfo &samplerInfo) : device{ device }
{
	VK_CHECK(vkCreateSampler(device.getHandle(), &samplerInfo, nullptr, &handle));
}

Sampler::~Sampler()
{
	vkDestroySampler(device.getHandle(), handle, nullptr);
}

VkSampler Sampler::getHandle() const
{
	return handle;
}

} // namespace vulkr